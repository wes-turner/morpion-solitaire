"""NRPA orchestrator: outer loop with progress reporting."""

import dataclasses
import json
import math
import time
from typing import Callable

import jax
import jax.numpy as jnp

import morpion
from morpion.rendering import RenderMode

from nrpa.adapt import (
    adapt_replay,
    batch_policy_gradient,
    generalized_gradient_replay,
    softmax_policy_gradient,
)
from nrpa.checkpoint import (
    Checkpointer,
    checkpoint_path_from_log,
    load_checkpoint,
    mark_completed,
    LevelState,
)
from nrpa.search import LevelSpec, build_search, largest_divisor
from nrpa.display import levels_list_to_display
from nrpa.trajectory import Trajectory

# Fraction of GPU memory to target when auto-chunking.
# Leaves headroom for XLA estimation error.
AUTO_CHUNK_SAFETY_FACTOR = 0.85


def _policy_stats(policy: jax.Array) -> dict:
    """Compute summary statistics for the policy weight vector."""
    return {
        "policy_mean": float(jnp.mean(policy)),
        "policy_std": float(jnp.std(policy)),
        "policy_max": float(jnp.max(policy)),
        "policy_min": float(jnp.min(policy)),
        "policy_l2": float(jnp.sqrt(jnp.sum(policy ** 2))),
    }


def auto_chunk_specs(
    sub_specs: list[LevelSpec],
    outer_width: int,
    env,
    alpha: float,
    max_moves: int,
    gpu_bytes: int,
    safety_factor: float = AUTO_CHUNK_SAFETY_FACTOR,
) -> tuple[list[LevelSpec], bool]:
    """Check compiled memory against GPU budget; chunk if over.

    Builds and compiles the inner search function, queries XLA's
    memory_analysis(), and if the total exceeds gpu_bytes * safety_factor,
    chunks the widest inner level and recompiles.

    Args:
        sub_specs: Inner level specs (everything below the root).
        outer_width: Root level width (for outer vmap).
        env: Morpion environment.
        alpha: Adaptation rate.
        max_moves: Trajectory buffer size.
        gpu_bytes: Total GPU memory in bytes.
        safety_factor: Fraction of gpu_bytes to target.

    Returns:
        (new_sub_specs, chunked): Updated specs and whether chunking was applied.
    """
    budget = int(gpu_bytes * safety_factor)
    if budget < 1:
        budget = 1

    inner_fn = build_search(env, list(sub_specs), alpha, max_moves)
    if outer_width > 1:
        inner_fn = jax.vmap(inner_fn, in_axes=(None, 0))

    num_lines = env.cache.num_lines
    policy = jnp.zeros(num_lines, dtype=jnp.float32)
    if outer_width > 1:
        key = jax.random.split(jax.random.PRNGKey(0), outer_width)
    else:
        key = jax.random.PRNGKey(0)

    compiled = jax.jit(inner_fn).lower(policy, key).compile()
    mem = compiled.memory_analysis()

    # memory_analysis() may return None for some fields on CPU backends
    temp = mem.temp_size_in_bytes or 0
    args = mem.argument_size_in_bytes or 0
    out = mem.output_size_in_bytes or 0
    total_bytes = temp + args + out

    if total_bytes <= budget:
        return list(sub_specs), False

    # Find the widest inner level to chunk
    if not sub_specs:
        # No inner levels to chunk — only root (handled externally)
        return list(sub_specs), False

    widest_idx = max(range(len(sub_specs)), key=lambda i: sub_specs[i].width)
    widest = sub_specs[widest_idx]

    if widest.width <= 1:
        # Nothing to chunk
        return list(sub_specs), False

    reduction = total_bytes / budget
    target = max(1, int(widest.width / reduction))
    cs = largest_divisor(widest.width, target)

    new_specs = list(sub_specs)
    new_specs[widest_idx] = dataclasses.replace(widest, chunk_size=cs)

    return new_specs, True


# ---------------------------------------------------------------------------
# run_level: one Python-loop level for intermediate (non-root) levels
# ---------------------------------------------------------------------------


def make_pmap_adapter(pmap_fn, width, num_gpus, per_gpu):
    """Wrap a pmap'd function to accept flat keys and return flat results.

    The adapter reshapes the input keys from (width, ...) to
    (num_gpus, per_gpu, ...) before calling pmap_fn, then flattens the
    output from (num_gpus, per_gpu, ...) back to (width, ...).

    Args:
        pmap_fn: A pmap'd function expecting keys shaped (num_gpus, per_gpu, ...).
        width: Total number of sub-searches (= num_gpus * per_gpu).
        num_gpus: Number of GPU devices.
        per_gpu: Number of sub-searches per GPU.

    Returns:
        A function with the same signature as the original vmap'd function.
    """
    def adapted(policy, keys):
        # keys: (width, ...) -> (num_gpus, per_gpu, ...)
        reshaped_keys = keys.reshape(num_gpus, per_gpu, *keys.shape[1:])
        results = pmap_fn(policy, reshaped_keys)
        # results: (num_gpus, per_gpu, ...) -> (width, ...)
        return jax.tree.map(
            lambda x: x.reshape(width, *x.shape[2:]), results
        )
    return adapted


def run_level(
    spec: LevelSpec,
    sub_search_fn: Callable,
    batched: bool,
    env,
    alpha: float,
    max_moves: int,
    policy: jax.Array,
    key: jax.Array,
    level: int,
    ckpt: Checkpointer | None = None,
    resume: LevelState | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run one Python-loop level of NRPA search.

    Handles an intermediate level between the fuse boundary and the root.
    Runs spec.iters iterations, each dispatching spec.width sub-searches,
    tracks the best trajectory, and adapts the policy.

    Every iteration boundary here is a checkpoint, recurring spec.iters times
    within each of the root's own.

    Args:
        spec: LevelSpec for this level.
        sub_search_fn: Function to call for sub-searches. Signature:
            - If batched: (policy, keys) -> (actions, lengths, scores, policies)
              where keys has shape (width, 2) and outputs are batched.
            - If not batched: (policy, key) -> (actions, length, score, policy)
        batched: Whether sub_search_fn handles a batch of keys (vmap'd).
        env: Morpion environment.
        alpha: Global adaptation rate.
        max_moves: Trajectory buffer size.
        policy: Initial policy weight vector (num_lines,).
        key: JAX PRNG key.
        level: This level's NRPA level number, counting up toward the root.
            Names the level's frame in the checkpoint stack.
        ckpt: Stack to report position to, or None to not checkpoint here.
        resume: Frame to restart from. Its policy, key and best supersede the
            `policy` and `key` arguments, which describe the start of the
            iteration this level was partway through when it stopped.

    Returns:
        (best_actions, best_length, best_score, evolved_policy)
    """
    if spec.adapt != "best":
        raise ValueError(
            f"run_level() only supports adapt='best', got adapt='{spec.adapt}'. "
            f"Non-best adaptation is only supported at the root level."
        )
    effective_alpha = spec.alpha if spec.alpha is not None else alpha
    iters = spec.iters
    width = spec.width

    best_actions = jnp.full(max_moves, -1, dtype=jnp.int16)
    best_length = jnp.int32(0)
    best_score = jnp.float32(-jnp.inf)
    start_iter = 0

    if resume is not None:
        start_iter = resume.iteration
        policy = resume.policy
        key = resume.key
        best_actions = resume.best_actions
        best_length = jnp.int32(resume.best_length)
        best_score = jnp.float32(resume.best_score)

    def _frame(iteration):
        return LevelState(
            level=level, iteration=iteration, sub_search=0,
            policy=policy, best_score=float(best_score),
            best_length=int(best_length), best_actions=best_actions, key=key,
        )

    for _i in range(start_iter, iters):
        if ckpt is not None:
            # Publish before the work. A save taken deeper in the tree then
            # resumes into this iteration rather than past it, and the key is
            # published before it is split, which is what makes the replay
            # reproduce the original stream.
            ckpt.enter_iteration(_frame(_i))

        key, sub_key = jax.random.split(key)

        if batched and width > 1:
            # Dispatch width sub-searches in one batched call
            sub_keys = jax.random.split(sub_key, width)
            all_actions, all_lengths, all_scores, _ = sub_search_fn(
                policy, sub_keys
            )
            best_idx = jnp.argmax(all_scores)
            cand_actions = all_actions[best_idx]
            cand_length = all_lengths[best_idx]
            cand_score = all_scores[best_idx]
        elif width > 1:
            # Sequential dispatch: call sub_search_fn width times
            cand_actions = jnp.full(max_moves, -1, dtype=jnp.int16)
            cand_length = jnp.int32(0)
            cand_score = jnp.float32(-jnp.inf)
            for _w in range(width):
                sub_key, w_key = jax.random.split(sub_key)
                w_actions, w_length, w_score, _ = sub_search_fn(
                    policy, w_key
                )
                improved_w = w_score > cand_score
                cand_actions = jnp.where(improved_w, w_actions, cand_actions)
                cand_length = jnp.where(improved_w, w_length, cand_length)
                cand_score = jnp.where(improved_w, w_score, cand_score)
        else:
            # Width == 1: single sub-search
            cand_actions, cand_length, cand_score, _ = sub_search_fn(
                policy, sub_key
            )

        # Update best
        improved = cand_score > best_score
        best_actions = jnp.where(improved, cand_actions, best_actions)
        best_length = jnp.where(improved, cand_length, best_length)
        best_score = jnp.where(improved, cand_score, best_score)

        # Adaptation (best mode only for intermediate levels)
        if spec.gamma == 1.0:
            policy = adapt_replay(
                policy, best_actions, best_length, env,
                effective_alpha, max_moves
            )
        else:
            best_grad = generalized_gradient_replay(
                policy, best_actions, best_length, env,
                effective_alpha, max_moves, spec.gamma
            )
            policy = policy + best_grad

        if ckpt is not None:
            ckpt.enter_iteration(_frame(_i + 1))
            ckpt.save()

    return best_actions, best_length, best_score, policy


def run_levels(
    level_specs: list[LevelSpec],
    seed: int,
    alpha: float = 1.0,
    board_size: int = 32,
    max_moves: int = 180,
    verbose: bool = False,
    progress_every: int = 1,
    env=None,
    log_file: str | None = None,
    meta: dict | None = None,
    timeout_s: float | None = None,
    checkpoint: bool = True,
    fuse_depth: int | None = None,
    gpu_ids: list[int] | None = None,
) -> Trajectory:
    """Run NRPA search with the given level specs.

    The root level is always a Python loop for progress reporting.
    Levels below the root are either JIT-compiled together (fused) or
    run as Python loops, controlled by fuse_depth.

    Args:
        level_specs: list of LevelSpec, leaf-to-root order.
            level_specs[0] is the rollout leaf, level_specs[-1] is the
            search root.
        seed: Random seed.
        alpha: Adaptation rate.
        board_size: Board size for environment creation.
        max_moves: Maximum trajectory length.
        verbose: Print progress to stdout.
        progress_every: Outer iterations per progress report.
        env: Morpion environment (created if None).
        log_file: Path to write JSONL log entries. None to disable.
        meta: Optional dict merged into every JSONL log entry's `meta` field.
        timeout_s: If set, early-kill the search when extrapolated total
            time exceeds timeout_s * 1.1. Iteration 0 is excluded from
            the steady-state time estimate (JIT warmup).
        checkpoint: Enable checkpoint save/restore. A checkpoint is written
            at every iteration of every level that runs as a Python loop,
            and resume restores each such level's policy, key and best, so
            the search continues rather than restarting the iteration it was
            in. Without fuse_depth that is the root alone, which bounds
            granularity at one root iteration; fusing fewer levels turns
            more of them into Python loops and multiplies the save rate by
            each one's iteration count.
        fuse_depth: Number of bottom levels to JIT-compile together.
            None or len(level_specs)-1: fuse all inner levels (default).
            Smaller values add Python loops above the fuse boundary.
        gpu_ids: GPU device IDs for pmap dispatch at the fuse boundary.
            When set, the fuse boundary level uses jax.pmap across the
            specified devices instead of jax.vmap. The boundary level's
            width (P) must be divisible by len(gpu_ids). Only applies
            when using the recursive path (fuse_depth < num_levels - 1).

    Returns:
        Trajectory with the best result found.
    """
    if env is None:
        env = morpion.make(board_size=board_size, render_mode=RenderMode.DISABLED)

    num_lines = env.cache.num_lines
    root_level = len(level_specs)

    # Filled in once the checkpoint has been loaded, below. The level chain is
    # built before that point and closes over these names rather than values.
    checkpointer: Checkpointer | None = None
    inner_checkpointer: Checkpointer | None = None
    pending_resume: dict[int, LevelState] = {}
    unresumable_widths: list[str] = []

    # Resolve fuse_depth default
    effective_fuse_depth = (
        fuse_depth if fuse_depth is not None else len(level_specs) - 1
    )

    # Fusing every inner level takes the single-kernel path below; anything
    # shallower needs Python loops between the fuse boundary and the root.
    use_recursive_path = effective_fuse_depth < len(level_specs) - 1

    if gpu_ids is not None and not use_recursive_path:
        raise ValueError(
            "gpu_ids requires fuse_depth < num_levels - 1 "
            "(the recursive path). Set --fuse explicitly."
        )

    root_spec = level_specs[-1]  # search root: runs as Python loop
    outer_iters, outer_width = root_spec.iters, root_spec.width
    outer_adapt = root_spec.adapt
    outer_gamma = root_spec.gamma
    outer_beta = root_spec.beta
    outer_alpha = root_spec.alpha if root_spec.alpha is not None else alpha

    if use_recursive_path:
        # --- Recursive path: split into fused + loop specs ---
        fused_specs = level_specs[:effective_fuse_depth]
        loop_specs = level_specs[effective_fuse_depth:-1]  # between fuse and root

        # Build the JIT kernel from fused specs
        inner_fn = build_search(env, fused_specs, alpha, max_moves)
        jit_inner_raw = jax.jit(inner_fn)

        # The fuse boundary level (loop_specs[0]) may use batched dispatch
        boundary_spec = loop_specs[0]
        if boundary_spec.width > 1:
            if gpu_ids is not None:
                num_gpus = len(gpu_ids)
                boundary_width = boundary_spec.width
                if boundary_width % num_gpus != 0:
                    raise ValueError(
                        f"Width (P={boundary_width}) at the fuse boundary "
                        f"must be divisible by the number of GPUs "
                        f"({num_gpus}), but {boundary_width} % {num_gpus} "
                        f"= {boundary_width % num_gpus}."
                    )
                per_gpu = boundary_width // num_gpus
                devices = [jax.devices()[i] for i in gpu_ids]
                pmap_fn = jax.pmap(
                    jax.vmap(jit_inner_raw, in_axes=(None, 0)),
                    in_axes=(None, 0),
                    devices=devices,
                )
                batched_inner = make_pmap_adapter(
                    pmap_fn, boundary_width, num_gpus, per_gpu
                )
            else:
                batched_inner = jax.vmap(jit_inner_raw, in_axes=(None, 0))
        else:
            batched_inner = jit_inner_raw

        # Build chain of run_level closures from bottom to top.
        # loop_specs[0] is closest to the fuse boundary (bottom);
        # loop_specs[-1] is closest to the root (top).
        # Each level wraps the one below, returning unbatched results,
        # so all levels above the fuse boundary dispatch sequentially.
        current_fn = batched_inner
        current_batched = boundary_spec.width > 1

        # A level that dispatches its width sequentially occupies a position
        # that (level, iteration) cannot express, so a save taken beneath it
        # would resume the wrong sub-search. Only the fuse boundary escapes
        # this, because it dispatches its width in one batched call. Such a
        # config still runs; it falls back to root-only checkpointing, which
        # is announced rather than silent.
        if root_spec.width > 1:
            unresumable_widths.append(
                f"root (level {root_level}, P={root_spec.width})"
            )
        for k, loop_spec in enumerate(loop_specs[1:], start=1):
            if loop_spec.width > 1:
                unresumable_widths.append(
                    f"level {effective_fuse_depth + k + 1} (P={loop_spec.width})"
                )

        def make_level_fn(fn, is_batched, spec, level_no):
            def level_fn(policy, key):
                # A resume frame belongs to the first call at this level and
                # to no later one: later calls are fresh sub-searches.
                return run_level(
                    spec=spec,
                    sub_search_fn=fn,
                    batched=is_batched,
                    env=env,
                    alpha=alpha,
                    max_moves=max_moves,
                    policy=policy,
                    key=key,
                    level=level_no,
                    ckpt=inner_checkpointer,
                    resume=pending_resume.pop(level_no, None),
                )
            return level_fn

        for k, loop_spec in enumerate(loop_specs):
            current_fn = make_level_fn(
                current_fn, current_batched, loop_spec,
                effective_fuse_depth + k + 1,
            )
            current_batched = False

        # sub_search_fn for the root level
        sub_search_fn = current_fn

        # Compute rollouts per outer iteration for the recursive path
        rollouts_per_sub = math.prod(
            s.iters * s.width for s in fused_specs
        ) if fused_specs else 1
        for ls in loop_specs:
            rollouts_per_sub *= ls.iters * ls.width
        rollouts_per_outer_iter = outer_width * rollouts_per_sub
        total_rollouts = rollouts_per_outer_iter * outer_iters

    else:
        # --- Fused path: all inner levels compiled into one JIT kernel ---
        sub_specs = level_specs[:-1]

        # Build, compile, and optionally auto-chunk if over GPU memory budget
        auto_chunked = False
        auto_chunk_info = None
        try:
            gpu_bytes = jax.local_devices()[0].memory_stats()['bytes_limit']
        except Exception:
            gpu_bytes = None

        if gpu_bytes is not None and sub_specs:
            new_sub_specs, auto_chunked = auto_chunk_specs(
                sub_specs, outer_width, env, alpha, max_moves, gpu_bytes,
            )
            if auto_chunked:
                # Find which spec was chunked
                for j, (old, new) in enumerate(zip(sub_specs, new_sub_specs)):
                    if new.chunk_size is not None and old.chunk_size is None:
                        auto_chunk_info = {
                            "level_idx": j,
                            "width": new.width,
                            "chunk_size": new.chunk_size,
                        }
                        break
                sub_specs = new_sub_specs
                # Rebuild level_specs with updated sub_specs
                level_specs = sub_specs + [root_spec]

        inner_fn = build_search(env, sub_specs, alpha, max_moves)
        if outer_width > 1:
            inner_fn = jax.vmap(inner_fn, in_axes=(None, 0))
        jit_inner = jax.jit(inner_fn)

        rollouts_per_outer_iter = outer_width * math.prod(
            s.iters * s.width for s in sub_specs
        ) if sub_specs else outer_width
        total_rollouts = rollouts_per_outer_iter * outer_iters

    rollouts_so_far = 0
    policy = jnp.zeros(num_lines, dtype=jnp.float32)
    key = jax.random.PRNGKey(seed)

    best_actions = jnp.full(max_moves, -1, dtype=jnp.int16)
    best_length = jnp.int32(0)
    best_score = jnp.float32(-jnp.inf)

    def _level_to_dict(s: LevelSpec) -> dict:
        d = {
            "n": s.iters,
            "p": s.width,
            "adapt": s.adapt,
            "alpha": s.alpha if s.alpha is not None else alpha,
            "gamma": s.gamma,
            "beta": s.beta,
        }
        if s.chunk_size is not None:
            d["chunk_size"] = s.chunk_size
        return d

    # Config dict for log entries (v2 structured format)
    config = {
        "num_levels": len(level_specs),
        "fuse_depth": effective_fuse_depth,
        "levels": [_level_to_dict(s) for s in level_specs],
        "seed": seed,
        "board_size": board_size,
        "max_moves": max_moves,
        # Recorded so a resume onto a different stack fails loudly. The saved
        # state restores exactly; the kernels reading it do not necessarily
        # behave the same way across a JAX upgrade or a different card.
        "jax_version": jax.__version__,
        # str() because this lands in JSON, and the config is only ever
        # compared for equality.
        "device_kind": str(jax.local_devices()[0].device_kind),
    }
    if not use_recursive_path:
        if auto_chunked and auto_chunk_info is not None:
            config["auto_chunked"] = True
            config["auto_chunk_info"] = auto_chunk_info

    # Checkpoint: load if exists, restore state
    start_iter = 0
    elapsed_s_before_checkpoint = 0.0
    restored_iter_0_elapsed = None
    ckpt_path = checkpoint_path_from_log(log_file) if checkpoint and log_file else None
    if ckpt_path is not None:
        ckpt = load_checkpoint(ckpt_path, config)
        if ckpt is not None:
            # stack[0] is the root whatever level number it recorded: older
            # checkpoints hold the root alone and number it 1.
            ls = ckpt.stack[0]
            start_iter = ls.iteration
            policy = ls.policy
            restored_key = ls.key
            if math.prod(restored_key.shape) != math.prod(key.shape):
                raise ValueError(
                    f"Checkpoint key length {math.prod(restored_key.shape)} "
                    f"doesn't match expected shape {key.shape}. JAX PRNG "
                    f"backend may have changed. Delete {ckpt_path} to start "
                    f"fresh."
                )
            key = restored_key.reshape(key.shape)
            best_score = jnp.float32(ls.best_score)
            best_length = jnp.int32(ls.best_length)
            best_actions = ls.best_actions
            elapsed_s_before_checkpoint = ckpt.elapsed_s
            restored_iter_0_elapsed = ckpt.iter_0_elapsed
            # Deeper frames put each level below the root back where it
            # stopped partway through root iteration `start_iter`.
            pending_resume.update({f.level: f for f in ckpt.stack[1:]})

    # Open log file if requested (append if resuming)
    log_fh = None
    if log_file is not None:
        log_fh = open(log_file, "a" if start_iter > 0 else "w")

    start_time = time.time() - elapsed_s_before_checkpoint
    iter_start_time = start_time

    if ckpt_path is not None:
        checkpointer = Checkpointer(ckpt_path, config, start_time)
        checkpointer.iter_0_elapsed = restored_iter_0_elapsed
        if unresumable_widths:
            print(
                "[checkpoint] saving at root iterations only: "
                + ", ".join(unresumable_widths)
                + " dispatch width sequentially, which cannot be resumed "
                  "mid-iteration. Use P=1 there, or move the width below the "
                  "fuse boundary, for finer checkpoints."
            )
        else:
            inner_checkpointer = checkpointer

    if verbose:
        display = levels_list_to_display(config["levels"])
        if start_iter > 0:
            print(
                f"NRPA {display}  seed={seed}  rollouts={total_rollouts:,}  "
                f"(resuming from iter {start_iter}/{outer_iters}, "
                f"best={float(best_score):.0f})"
            )
        else:
            print(f"NRPA {display}  seed={seed}  rollouts={total_rollouts:,}")

    iter_0_elapsed = restored_iter_0_elapsed
    early_killed = False
    estimated_total = None

    def _root_frame(iteration: int) -> LevelState:
        return LevelState(
            level=root_level, iteration=iteration, sub_search=0,
            policy=policy, best_score=float(best_score),
            best_length=int(best_length), best_actions=best_actions, key=key,
        )

    for i in range(start_iter, outer_iters):
        iter_start_time = time.time()

        if checkpointer is not None:
            # Publish before the work, and pre-split, for the same reasons as
            # in run_level(): a save from a level below lands inside iteration
            # i, and replaying it reproduces the original key stream.
            checkpointer.enter_iteration(_root_frame(i))

        key, sub_key = jax.random.split(key)

        if use_recursive_path:
            # --- Recursive path: root level dispatches sub_search_fn ---
            if outer_width > 1:
                # Sequential dispatch of outer_width sub-searches
                cand_actions = jnp.full(max_moves, -1, dtype=jnp.int16)
                cand_length = jnp.int32(0)
                cand_score = jnp.float32(-jnp.inf)
                all_w_actions_list = []
                all_w_lengths_list = []
                all_w_scores_list = []
                for _w in range(outer_width):
                    sub_key, w_key = jax.random.split(sub_key)
                    w_actions, w_length, w_score, _ = sub_search_fn(
                        policy, w_key
                    )
                    all_w_actions_list.append(w_actions)
                    all_w_lengths_list.append(w_length)
                    all_w_scores_list.append(w_score)
                    improved_w = w_score > cand_score
                    cand_actions = jnp.where(improved_w, w_actions, cand_actions)
                    cand_length = jnp.where(improved_w, w_length, cand_length)
                    cand_score = jnp.where(improved_w, w_score, cand_score)
                all_actions = jnp.stack(all_w_actions_list)
                all_lengths = jnp.stack(all_w_lengths_list)
                all_scores = jnp.stack(all_w_scores_list)
            else:
                cand_actions, cand_length, cand_score, _ = sub_search_fn(
                    policy, sub_key
                )
        else:
            # --- Fused path: one JIT call covers every level below the root ---
            if outer_width > 1:
                sub_keys = jax.random.split(sub_key, outer_width)
                all_actions, all_lengths, all_scores, _ = jit_inner(
                    policy, sub_keys
                )
                best_idx = jnp.argmax(all_scores)
                cand_actions = all_actions[best_idx]
                cand_length = all_lengths[best_idx]
                cand_score = all_scores[best_idx]
            else:
                cand_actions, cand_length, cand_score, _ = jit_inner(
                    policy, sub_key
                )

        # Snapshot old best before update (needed for advantage/softmax i>0)
        old_best_actions = best_actions
        old_best_length = best_length
        old_best_score = best_score

        improved = cand_score > best_score
        best_actions = jnp.where(improved, cand_actions, best_actions)
        best_length = jnp.where(improved, cand_length, best_length)
        best_score = jnp.where(improved, cand_score, best_score)

        # Adaptation
        if outer_adapt == "best":
            if outer_gamma == 1.0:
                policy = adapt_replay(policy, best_actions, best_length,
                                      env, outer_alpha, max_moves)
            else:
                best_grad = generalized_gradient_replay(
                    policy, best_actions, best_length, env,
                    outer_alpha, max_moves, outer_gamma
                )
                policy = policy + best_grad

        elif outer_adapt in ("advantage", "softmax"):
            if i == 0:
                # Iteration 0: no prior iteration's best exists yet, so we
                # can't form the P+1 gradient set (P current + 1 prior best).
                # Fall back to simple adapt toward the best of this iteration.
                if outer_gamma == 1.0:
                    policy = adapt_replay(policy, best_actions, best_length,
                                          env, outer_alpha, max_moves)
                else:
                    best_grad = generalized_gradient_replay(
                        policy, best_actions, best_length, env,
                        outer_alpha, max_moves, outer_gamma
                    )
                    policy = policy + best_grad
            else:
                # Iterations 1+: use OLD best (pre-update) in the P+1 slot
                # to avoid double-counting.
                # Compute P gradients from current trajectories
                if outer_width > 1:
                    current_grads = jax.vmap(
                        generalized_gradient_replay,
                        in_axes=(None, 0, 0, None, None, None, None),
                    )(policy, all_actions, all_lengths, env,
                      outer_alpha, max_moves, outer_gamma)
                    current_scores = all_scores
                else:
                    single_grad = generalized_gradient_replay(
                        policy, cand_actions, cand_length, env,
                        outer_alpha, max_moves, outer_gamma,
                    )
                    current_grads = single_grad[None, :]
                    current_scores = cand_score[None]

                # Compute 1 gradient from OLD best (pre-update)
                best_grad = generalized_gradient_replay(
                    policy, old_best_actions, old_best_length, env,
                    outer_alpha, max_moves, outer_gamma
                )

                # Concatenate to P+1 gradients and scores
                all_grads = jnp.concatenate(
                    [current_grads, best_grad[None, :]], axis=0
                )
                all_scores_combined = jnp.concatenate(
                    [current_scores, old_best_score[None]], axis=0
                )

                if outer_adapt == "advantage":
                    policy = batch_policy_gradient(
                        policy, all_grads, all_scores_combined
                    )
                else:  # softmax
                    policy = softmax_policy_gradient(
                        policy, all_grads, all_scores_combined, outer_beta
                    )

        # Force JAX to materialize values before timing/logging
        _ = float(best_score)

        iter_elapsed = time.time() - iter_start_time
        elapsed = time.time() - start_time
        rollouts_so_far = rollouts_per_outer_iter * (i + 1)
        rate = rollouts_so_far / max(elapsed, 1e-9)
        iter_rate = rollouts_per_outer_iter / max(iter_elapsed, 1e-9)

        if i == 0:
            # `elapsed`, not `iter_elapsed`: a run resumed from a checkpoint
            # taken inside iteration 0 only measures the part of it that ran
            # after the resume, while `start_time` is backdated by the part
            # that ran before. The early-kill estimator subtracts this from
            # `elapsed` to isolate steady-state iterations, so the two have to
            # be on the same clock or the first estimate absorbs the whole
            # pre-crash duration and kills the run.
            iter_0_elapsed = elapsed

        if verbose and (i + 1) % progress_every == 0:
            print(
                f"[outer iter {i+1}/{outer_iters}] "
                f"best={float(best_score):.0f}  "
                f"cand={float(cand_score):.0f}  "
                f"rollouts={rollouts_so_far:,}/{total_rollouts:,}  "
                f"{rate:,.0f} r/s  "
                f"elapsed={elapsed:.1f}s"
            )

        if log_fh is not None:
            entry = {
                "config": config,
                "meta": meta or {},
                "outer_iter": i + 1,
                "best_score": float(best_score),
                "cand_score": float(cand_score),
                **_policy_stats(policy),
                "elapsed_s": round(elapsed, 3),
                "rollouts_so_far": rollouts_so_far,
                "iter_elapsed_s": round(iter_elapsed, 3),
                "iter_rollouts": rollouts_per_outer_iter,
                "iter_rollouts_per_s": round(iter_rate, 1),
            }
            log_fh.write(json.dumps(entry) + "\n")
            log_fh.flush()

        # Save after each root iteration. The subtree below has finished too,
        # so enter_iteration drops its frames and a resume starts cleanly at
        # i + 1 rather than at the tail of work already done.
        if checkpointer is not None:
            checkpointer.iter_0_elapsed = iter_0_elapsed
            checkpointer.enter_iteration(_root_frame(i + 1))
            checkpointer.save(elapsed)

        # Early-kill check: extrapolate total time from steady-state iterations
        if timeout_s is not None and i >= 1 and iter_0_elapsed is not None:
            steady_elapsed = elapsed - iter_0_elapsed
            steady_count = i  # iterations 1..i
            avg_iter = steady_elapsed / steady_count
            remaining = outer_iters - (i + 1)
            estimated_total = elapsed + avg_iter * remaining
            if estimated_total > timeout_s * 1.1:
                early_killed = True
                if verbose:
                    print(
                        f"[early kill] Estimated total {estimated_total:.0f}s "
                        f"exceeds timeout {timeout_s:.0f}s * 1.1 = "
                        f"{timeout_s * 1.1:.0f}s at iter {i+1}/{outer_iters}"
                    )
                break

    elapsed = time.time() - start_time
    if verbose:
        actual_rollouts = rollouts_so_far if early_killed else total_rollouts
        rate = actual_rollouts / max(elapsed, 1e-9)
        print(
            f"\nDone. {actual_rollouts:,} rollouts in {elapsed:.1f}s "
            f"({rate:,.0f} r/s)"
        )

    # Write final log entry with action sequence
    if log_fh is not None:
        length_val = int(best_length)
        final_actions = [int(best_actions[j]) for j in range(length_val)]
        final_meta = dict(meta or {})
        if early_killed:
            final_meta["early_killed"] = True
            final_meta["estimated_total_elapsed_s"] = round(estimated_total, 3)
        final_entry = {
            "config": config,
            "meta": final_meta,
            "final": True,
            "best_score": float(best_score),
            "best_length": length_val,
            "actions": final_actions,
            "policy": [round(float(x), 6) for x in policy],
            **_policy_stats(policy),
            "total_elapsed_s": round(elapsed, 3),
            "total_rollouts": total_rollouts if not early_killed else rollouts_so_far,
            "total_rollouts_per_s": round(
                (rollouts_so_far if early_killed else total_rollouts)
                / max(elapsed, 1e-9), 1
            ),
        }
        log_fh.write(json.dumps(final_entry) + "\n")
        log_fh.close()
        if ckpt_path is not None and not early_killed:
            mark_completed(ckpt_path)

    dummy_masks = jnp.zeros((1, 1), dtype=jnp.bool_)
    return Trajectory(
        actions=best_actions,
        move_masks=dummy_masks,
        length=best_length,
        score=best_score,
    )
