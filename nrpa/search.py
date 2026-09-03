"""Recursive NRPA search builder.

Produces a JIT-compilable search function from a list of level specs
(iterations, width, adaptation policies) using nested fori_loop + vmap.
"""

import dataclasses

import jax
import jax.numpy as jnp

from morpion.env.morpion_env import MorpionEnv
from morpion.types import LINE_ID_DTYPE

from nrpa.adapt import (
    adapt_replay,
    batch_policy_gradient,
    generalized_gradient_replay,
    softmax_policy_gradient,
)
from nrpa.trajectory import rollout_scan_neutral, rollout_with_gradient


@dataclasses.dataclass(frozen=True)
class LevelSpec:
    """Configuration for one NRPA search level.

    Attributes:
        iters: Number of iterations (N).
        width: Parallel sub-searches per iteration (P).
        adapt: Adaptation strategy.
            "best" (default): adapt toward cumulative best trajectory (MLE).
            "advantage": advantage-weighted REINFORCE from P+1 trajectories
                (P current + cumulative best).
            "softmax": softmax-weighted gradient from P+1 trajectories.
        gamma: Interpolation between frozen (0.0) and sequential (1.0)
            gradient computation. Default 1.0 (fully sequential).
        beta: Softmax temperature (only used when adapt="softmax").
            Default 1.0.
        alpha: Per-level adaptation rate. None means use global alpha.
        chunk_size: If set, split the vmap of width P into chunks of this
            size, processed sequentially via lax.map. Reduces peak memory
            by factor width / chunk_size. Must divide width evenly.
            None (default) means full vmap. Internal only — set by
            auto-chunking, not by CLI or user code.
    """
    iters: int
    width: int = 1
    adapt: str = "best"
    gamma: float = 1.0
    beta: float = 1.0
    alpha: float | None = None
    chunk_size: int | None = None


def largest_divisor(n: int, target: int) -> int:
    """Return the largest divisor of n that is <= target.

    Args:
        n: Positive integer to find divisors of.
        target: Upper bound for the divisor.

    Returns:
        Largest divisor of n that is <= min(target, n).
    """
    target = min(target, n)
    if target <= 0:
        return 1
    if n % target == 0:
        return target
    # Search downward from target
    for d in range(target, 0, -1):
        if n % d == 0:
            return d
    return 1  # 1 always divides n


def validate_chunk_size(spec: LevelSpec) -> None:
    """Validate chunk_size on a LevelSpec.

    Raises ValueError if chunk_size is invalid.
    """
    if spec.chunk_size is None:
        return
    if spec.chunk_size < 1:
        raise ValueError(
            f"chunk_size must be >= 1, got {spec.chunk_size}"
        )
    if spec.chunk_size > spec.width:
        raise ValueError(
            f"chunk_size ({spec.chunk_size}) exceeds width ({spec.width})"
        )
    if spec.width % spec.chunk_size != 0:
        raise ValueError(
            f"width ({spec.width}) must be divisible by chunk_size "
            f"({spec.chunk_size}), remainder = {spec.width % spec.chunk_size}"
        )


def build_search(env: MorpionEnv, level_specs: list[LevelSpec],
                 alpha: float, max_moves: int):
    """Recursively build a JIT-compilable NRPA search function.

    Args:
        env: Morpion environment.
        level_specs: list of LevelSpec, leaf-to-root order.
            level_specs[0] is the rollout leaf, level_specs[-1] is the
            search root.
        alpha: adaptation rate.
        max_moves: trajectory buffer size.

    Returns:
        search_fn(policy, key) -> (best_actions, best_length, best_score,
                                   evolved_policy)
    """
    if not level_specs:
        # Base case: single rollout.
        def _rollout(policy, key):
            env_state = env.reset()
            traj = rollout_scan_neutral(env, key, env_state, policy, max_moves)
            return traj.actions, traj.length, traj.score, policy

        return _rollout

    return _build_level(env, level_specs, alpha, max_moves)


def _build_level(env, level_specs, alpha, max_moves):
    """Build one level of the search, handling all adaptation strategies.

    level_specs is leaf-to-root: level_specs[-1] is the current (root-most)
    level being built; level_specs[:-1] is the subtree below it.
    """
    num_lines = env.cache.num_lines
    spec = level_specs[-1]  # current level (root of remaining tree)
    iters, width = spec.iters, spec.width
    adapt_mode = spec.adapt
    gamma = spec.gamma
    beta = spec.beta
    effective_alpha = spec.alpha if spec.alpha is not None else alpha

    is_rollout_parent = len(level_specs) == 1  # leaf level: no subtree below

    # Fused rollout: at rollout parent with advantage/softmax, compute
    # gradient inline during rollout (no separate replay pass needed).
    use_fused = is_rollout_parent and adapt_mode in ("advantage", "softmax")

    # Build sub-search
    if use_fused:
        def _fused_rollout(policy, key):
            env_state = env.reset()
            actions, length, score, gradient = rollout_with_gradient(
                env, key, env_state, policy, max_moves,
                effective_alpha, gamma,
            )
            return actions, length, score, policy, gradient

        sub_search = _fused_rollout
        sub_returns_gradient = True
    elif is_rollout_parent:
        def _rollout(policy, key):
            env_state = env.reset()
            traj = rollout_scan_neutral(env, key, env_state, policy, max_moves)
            return traj.actions, traj.length, traj.score, policy

        sub_search = _rollout
        sub_returns_gradient = False
    else:
        sub_search = _build_level(env, level_specs[:-1], alpha,
                                  max_moves)  # recurse toward leaf
        sub_returns_gradient = False

    if width > 1:
        chunk_size = spec.chunk_size
        if chunk_size is not None and chunk_size < width:
            # Chunked vmap: process width keys in chunks via lax.map.
            # Each chunk is vmapped; chunks run sequentially so XLA can
            # reuse buffers, reducing peak memory by factor width/chunk_size.
            validate_chunk_size(spec)
            n_chunks = width // chunk_size
            chunk_vmap = jax.vmap(sub_search, in_axes=(None, 0))

            def batched_sub(policy, keys):
                # keys: (width, 2) -> (n_chunks, chunk_size, 2)
                chunked_keys = keys.reshape(n_chunks, chunk_size, *keys.shape[1:])

                def run_chunk(ck):
                    return chunk_vmap(policy, ck)

                results = jax.lax.map(run_chunk, chunked_keys)
                # results leaves have shape (n_chunks, chunk_size, ...)
                # Flatten to (width, ...)
                return jax.tree.map(
                    lambda x: x.reshape(width, *x.shape[2:]), results
                )
        else:
            batched_sub = jax.vmap(sub_search, in_axes=(None, 0))
    else:
        batched_sub = None

    # Helper: run one search iteration and extract the best candidate.
    def _run_one_search(pol, sub_key):
        if batched_sub is not None:
            sub_keys = jax.random.split(sub_key, width)
            if sub_returns_gradient:
                all_actions, all_lengths, all_scores, _, all_fused_grads = (
                    batched_sub(pol, sub_keys)
                )
            else:
                all_actions, all_lengths, all_scores, _ = batched_sub(
                    pol, sub_keys
                )
                all_fused_grads = None
            best_idx = jnp.argmax(all_scores)
            cand_actions = all_actions[best_idx]
            cand_length = all_lengths[best_idx]
            cand_score = all_scores[best_idx]
            return (cand_actions, cand_length, cand_score,
                    all_actions, all_lengths, all_scores, all_fused_grads)
        else:
            if sub_returns_gradient:
                cand_actions, cand_length, cand_score, _, cand_fused_grad = (
                    sub_search(pol, sub_key)
                )
            else:
                cand_actions, cand_length, cand_score, _ = sub_search(
                    pol, sub_key
                )
                cand_fused_grad = None
            return (cand_actions, cand_length, cand_score,
                    None, None, None, cand_fused_grad)

    if adapt_mode in ("advantage", "softmax"):
        # Peel-off approach: run iteration 0 outside the loop to
        # initialize best with real values, eliminating double-counting
        # of the best trajectory in the P+1 gradient set.
        def search_fn(policy, key):
            # --- Iteration 0 (peel-off) ---
            key, sub_key = jax.random.split(key)
            (cand_actions, cand_length, cand_score,
             _, _, _, _) = _run_one_search(policy, sub_key)

            # First iteration's candidate IS the best
            best_a = cand_actions
            best_l = cand_length
            best_s = cand_score

            # Simple adapt for iteration 0, toward best, honouring gamma
            if gamma == 1.0:
                pol = adapt_replay(
                    policy, best_a, best_l, env, effective_alpha, max_moves
                )
            else:
                best_grad = generalized_gradient_replay(
                    policy, best_a, best_l, env, effective_alpha, max_moves,
                    gamma
                )
                pol = policy + best_grad

            # --- Iterations 1..iters-1 (loop body) ---
            def body(i, carry):
                pol, k, best_a, best_l, best_s = carry
                k, sub_key = jax.random.split(k)

                (cand_actions, cand_length, cand_score,
                 all_actions, all_lengths, all_scores,
                 fused_grads) = _run_one_search(pol, sub_key)

                # Snapshot old best BEFORE updating
                old_best_a, old_best_l, old_best_s = best_a, best_l, best_s

                # Update best
                improved = cand_score > best_s
                best_a = jnp.where(improved, cand_actions, best_a)
                best_l = jnp.where(improved, cand_length, best_l)
                best_s = jnp.where(improved, cand_score, best_s)

                # Compute P gradients from current trajectories
                if sub_returns_gradient:
                    if batched_sub is not None:
                        current_grads = fused_grads
                        current_scores = all_scores
                    else:
                        current_grads = fused_grads[None, :]
                        current_scores = cand_score[None]
                elif batched_sub is not None:
                    current_grads = jax.vmap(
                        generalized_gradient_replay,
                        in_axes=(None, 0, 0, None, None, None, None),
                    )(pol, all_actions, all_lengths, env,
                      effective_alpha, max_moves, gamma)
                    current_scores = all_scores
                else:
                    single_grad = generalized_gradient_replay(
                        pol, cand_actions, cand_length, env,
                        effective_alpha, max_moves, gamma,
                    )
                    current_grads = single_grad[None, :]
                    current_scores = cand_score[None]

                # Compute 1 gradient from OLD best (pre-update)
                best_grad = generalized_gradient_replay(
                    pol, old_best_a, old_best_l, env,
                    effective_alpha, max_moves, gamma
                )

                # Concatenate: P current + 1 old-best
                all_grads = jnp.concatenate(
                    [current_grads, best_grad[None, :]], axis=0
                )
                all_scores_combined = jnp.concatenate(
                    [current_scores, old_best_s[None]], axis=0
                )

                if adapt_mode == "advantage":
                    pol = batch_policy_gradient(
                        pol, all_grads, all_scores_combined
                    )
                else:  # softmax
                    pol = softmax_policy_gradient(
                        pol, all_grads, all_scores_combined, beta
                    )

                return pol, k, best_a, best_l, best_s

            init = (pol, key, best_a, best_l, best_s)
            pol, _, best_actions, best_length, best_score = jax.lax.fori_loop(
                0, iters - 1, body, init,
            )
            return best_actions, best_length, best_score, pol

    else:
        # "best" adapt mode: no peel-off needed — the sentinel best is never
        # read as a gradient source, only compared against.
        def search_fn(policy, key):
            init_best_actions = jnp.full(max_moves, -1, dtype=LINE_ID_DTYPE)
            init_best_length = jnp.int32(0)
            init_best_score = jnp.float32(-jnp.inf)

            def body(i, carry):
                pol, k, best_a, best_l, best_s = carry
                k, sub_key = jax.random.split(k)

                (cand_actions, cand_length, cand_score,
                 _, _, _, _) = _run_one_search(pol, sub_key)

                improved = cand_score > best_s
                best_a = jnp.where(improved, cand_actions, best_a)
                best_l = jnp.where(improved, cand_length, best_l)
                best_s = jnp.where(improved, cand_score, best_s)

                # Adaptation
                if gamma == 1.0:
                    pol = adapt_replay(
                        pol, best_a, best_l, env, effective_alpha, max_moves
                    )
                else:
                    best_grad = generalized_gradient_replay(
                        pol, best_a, best_l, env, effective_alpha, max_moves,
                        gamma
                    )
                    pol = pol + best_grad

                return pol, k, best_a, best_l, best_s

            init = (policy, key, init_best_actions, init_best_length,
                    init_best_score)
            pol, _, best_actions, best_length, best_score = jax.lax.fori_loop(
                0, iters, body, init,
            )
            return best_actions, best_length, best_score, pol

    return search_fn
