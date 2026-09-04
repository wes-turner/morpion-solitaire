"""Checkpoint persistence for NRPA runs.

A search can run for days, and the work at risk is whatever is in flight when
it stops. Everything here exists to make that loss bounded and to make the
resumed run the same search rather than a comparable one — so state is stored
exactly, positions are recorded for every level that can be re-entered, and a
completed run is marked as such rather than by an absence.

Supports two formats:
  - v1: One level's state as a flat dict. Read-only; loaded as a one-entry
    stack so older checkpoints still resume.
  - v2: A stack of LevelState entries, one per recursion level. Read/write.

Both formats use JSON for portability and debuggability. Writes go to a
temporary file and are renamed into place, so a checkpoint on disk is always a
complete one: a run killed mid-write leaves the previous checkpoint intact
rather than a truncated file that fails to parse on resume.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class LevelState:
    """Snapshot of one level's progress in the recursive NRPA stack.

    Attributes:
        level: The level number (e.g. 1 for innermost Python loop, N for root).
        iteration: Current iteration index (0-based, points to next iteration
            to run on resume).
        sub_search: Reserved; always 0. Resuming partway through a level's
            width loop would need this plus that loop's partial best and key,
            which are not stored, so levels that dispatch width sequentially
            are excluded from checkpointing instead.
        policy: (num_lines,) float32 policy weight vector.
        best_score: Best score found so far at this level.
        best_length: Length (number of actions) of the best trajectory.
        best_actions: (max_moves,) int16 action buffer, padded with -1.
        key: JAX PRNG key for this level.
    """

    level: int
    iteration: int
    sub_search: int
    policy: jax.Array
    best_score: float
    best_length: int
    best_actions: jax.Array
    key: jax.Array


@dataclasses.dataclass(frozen=True)
class CheckpointV2:
    """Loaded checkpoint data.

    Attributes:
        version: Format version (1 or 2).
        stack: List of LevelState, outermost first (stack[0] is the highest
            level in the recursion).
        elapsed_s: Wall-clock seconds elapsed before this checkpoint.
        iter_0_elapsed: Seconds for iteration 0 (JIT warmup), if known.
    """

    version: int
    stack: list[LevelState]
    elapsed_s: float
    iter_0_elapsed: float | None = None


class Checkpointer:
    """The live checkpoint stack: one frame per Python-driven level.

    A run's recoverable state is one LevelState per level that runs as a Python
    loop — the root, plus every level above the fuse boundary. Each level
    reports its position here at its own iteration boundaries, and every such
    boundary is saved.

    Levels below the root are what stop granularity from being dictated by the
    root's iteration count. Saving only at the root bounds recovery at a single
    root iteration, however large a fraction of the search that is; each level
    below divides that interval by its own iteration count.

    Nothing throttles the rate, and nothing needs to: the configurations with
    many Python levels to save at are the same ones whose levels iterate few
    times. See the README for why that holds.
    """

    def __init__(self, path: str, config: dict, start_time: float) -> None:
        self.path = path
        self.config = config
        self.start_time = start_time
        self.iter_0_elapsed: float | None = None
        self._frames: dict[int, LevelState] = {}

    def elapsed(self) -> float:
        """Seconds of run time, counting time served before a resume."""
        return time.time() - self.start_time

    def enter_iteration(self, state: LevelState) -> None:
        """Record a level's position, discarding frames from deeper levels.

        Deeper levels have not begun the iteration being entered, so whatever
        they last reported describes work that is finished and about to be
        redone from the start. Dropping them keeps the stack a consistent
        root-to-here path. Left in place, such a frame would resume its level
        at the end of a loop it never re-ran, and that level would return its
        sentinel best instead of searching.
        """
        self._frames = {
            lvl: st for lvl, st in self._frames.items() if lvl > state.level
        }
        self._frames[state.level] = state

    def stack(self) -> list[LevelState]:
        """Frames outermost first, matching the on-disk stack order."""
        return [self._frames[lvl] for lvl in sorted(self._frames, reverse=True)]

    def save(self, elapsed_s: float | None = None) -> None:
        """Write the current stack."""
        save_checkpoint_v2(
            self.path, self.stack(), self.config,
            elapsed_s=self.elapsed() if elapsed_s is None else elapsed_s,
            iter_0_elapsed=self.iter_0_elapsed,
        )


def checkpoint_path_from_log(log_file: str) -> str:
    """Derive checkpoint path from a log file path.

    >>> checkpoint_path_from_log("run.jsonl")
    'run.ckpt.json'
    >>> checkpoint_path_from_log("run.log")
    'run.log.ckpt.json'
    """
    if log_file.endswith(".jsonl"):
        return log_file[:-6] + ".ckpt.json"
    return log_file + ".ckpt.json"


def mark_completed(path: str) -> None:
    """Overwrite the checkpoint with a sentinel marking the run finished.

    Completion is recorded, not signalled by absence. Deleting the file would
    make a finished run indistinguishable from one that never checkpointed, so
    the next invocation would restart the search from zero; and deletion is not
    reliably durable — a networked filesystem can serve the removed file again
    from a server-side cache, which would instead resume a run that is already
    over. A sentinel is unambiguous under both.
    """
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump({"completed": True}, f)
    os.rename(tmp_path, path)


def save_checkpoint_v2(
    path: str,
    stack: list[LevelState],
    config: dict,
    elapsed_s: float,
    iter_0_elapsed: float | None = None,
) -> None:
    """Atomically save a v2 checkpoint to disk.

    Args:
        path: File path for the checkpoint.
        stack: List of LevelState snapshots (outermost first).
        config: Run configuration dict (stored for validation on reload).
        elapsed_s: Wall-clock seconds elapsed so far.
        iter_0_elapsed: Seconds for iteration 0 (JIT warmup), if known.
    """
    stack_data = []
    for ls in stack:
        length = int(ls.best_length)
        entry = {
            "level": ls.level,
            "iteration": ls.iteration,
            "sub_search": ls.sub_search,
            # Full precision, deliberately. float() widens float32 to float64
            # exactly and JSON round-trips float64 exactly, so the reloaded
            # policy is bit-identical and a resumed run follows the same
            # trajectory as an uninterrupted one. Abbreviating these weights
            # perturbs the Gibbs logits they become, and a perturbation only
            # has to flip one sampled move to send the resumed run down an
            # unrelated trajectory.
            "policy": [float(x) for x in ls.policy],
            # null, not -inf, for a level that has not scored yet. Every save
            # taken inside the first root iteration carries such a frame, and
            # Python would write it as the bare token -Infinity, which every
            # strict JSON reader rejects — including jq, which is the reason
            # these files are JSON at all.
            "best_score": (float(ls.best_score)
                           if math.isfinite(ls.best_score) else None),
            "best_length": length,
            "best_actions": [int(ls.best_actions[j]) for j in range(length)],
            "key": [int(x) for x in jnp.ravel(ls.key)],
        }
        stack_data.append(entry)

    data = {
        "checkpoint_version": 2,
        "stack": stack_data,
        "elapsed_s": round(elapsed_s, 3),
        "config": config,
    }
    if iter_0_elapsed is not None:
        data["iter_0_elapsed"] = round(iter_0_elapsed, 3)

    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(data, f)
    os.rename(tmp_path, path)


def load_checkpoint(path: str, config: dict) -> CheckpointV2 | None:
    """Load a checkpoint if it exists and config matches.

    Handles both v1 (flat) and v2 (stack) formats. Returns None if the file
    does not exist or contains a completed sentinel.

    Args:
        path: Checkpoint file path.
        config: Current run configuration dict. Validated against the
            checkpoint's stored config.

    Returns:
        CheckpointV2 or None.

    Raises:
        ValueError: If the checkpoint's config doesn't match the current
            config (seed, num_levels, fuse_depth, etc.).
    """
    if not os.path.exists(path):
        return None

    with open(path) as f:
        data = json.load(f)

    # Skip completed sentinel
    if data.get("completed"):
        return None

    version = data.get("checkpoint_version", 1)

    if version == 1:
        return _load_v1(data, config)
    elif version == 2:
        return _load_v2(data, config)
    else:
        raise ValueError(
            f"Unknown checkpoint version {version}. "
            f"Delete {path} to start fresh."
        )


def _best_score(value: float | None) -> float:
    """Read a stored best score, mapping null back to the not-yet-scored sentinel."""
    return float("-inf") if value is None else float(value)


def _validate_config(ckpt_config: dict, config: dict) -> None:
    """Validate that checkpoint config matches the current config.

    Only checks fields present in both configs (v1 checkpoints don't have
    fuse_depth, for example).

    Raises:
        ValueError: On mismatch.
    """
    # jax_version and device_kind are not part of the experiment definition,
    # but resuming across either of them silently produces a different search:
    # the restored state is exact, and the kernels that consume it are not.
    for field in ("num_levels", "seed", "board_size", "max_moves", "fuse_depth",
                  "jax_version", "device_kind"):
        ckpt_val = ckpt_config.get(field)
        cur_val = config.get(field)
        # Skip fields not present in either config
        if ckpt_val is None and cur_val is None:
            continue
        # If present in both, they must match
        if ckpt_val is not None and cur_val is not None:
            if ckpt_val != cur_val:
                raise ValueError(
                    f"Checkpoint config mismatch on '{field}': "
                    f"checkpoint={ckpt_val}, current={cur_val}. "
                    f"Delete the checkpoint to start fresh."
                )

    ckpt_levels = ckpt_config.get("levels")
    cur_levels = config.get("levels")
    if ckpt_levels is not None and cur_levels is not None:
        # chunk_size is excluded: it is a runtime memory adaptation, not part
        # of the experiment definition, and can legitimately differ between the
        # saving and resuming machines.
        def _shape(levels):
            return [{k: v for k, v in lv.items() if k != "chunk_size"}
                    for lv in levels]

        if _shape(ckpt_levels) != _shape(cur_levels):
            raise ValueError(
                "Checkpoint config mismatch on 'levels'. "
                "Delete the checkpoint to start fresh."
            )


def _load_v1(data: dict, config: dict) -> CheckpointV2:
    """Load a v1 (flat format) checkpoint as a single-entry stack.

    A v1 file holds one level's state at the top level of the JSON object;
    it becomes a CheckpointV2 whose stack has that one LevelState.
    """
    ckpt_config = data.get("config", {})
    _validate_config(ckpt_config, config)

    max_moves = config.get("max_moves", 180)

    # Reconstruct JAX arrays
    policy = jnp.array(data["policy"], dtype=jnp.float32)
    key = jnp.array(data["key"], dtype=jnp.uint32)

    # Pad actions to max_moves
    ckpt_actions = data["best_actions"]
    padded = ckpt_actions + [-1] * (max_moves - len(ckpt_actions))
    best_actions = jnp.array(padded[:max_moves], dtype=jnp.int16)

    level_state = LevelState(
        level=ckpt_config.get("num_levels", 2) - 1,
        iteration=data["outer_iter"],
        sub_search=0,
        policy=policy,
        best_score=_best_score(data["best_score"]),
        best_length=int(data["best_length"]),
        best_actions=best_actions,
        key=key,
    )

    elapsed_s = data.get("elapsed_s_before_checkpoint", 0.0)
    iter_0_elapsed = data.get("iter_0_elapsed")

    return CheckpointV2(
        version=1,
        stack=[level_state],
        elapsed_s=elapsed_s,
        iter_0_elapsed=iter_0_elapsed,
    )


def _load_v2(data: dict, config: dict) -> CheckpointV2:
    """Load a v2 (stack format) checkpoint."""
    ckpt_config = data.get("config", {})
    _validate_config(ckpt_config, config)

    max_moves = config.get("max_moves", 180)

    stack = []
    for entry in data["stack"]:
        policy = jnp.array(entry["policy"], dtype=jnp.float32)
        key = jnp.array(entry["key"], dtype=jnp.uint32)

        # Pad actions to max_moves
        ckpt_actions = entry["best_actions"]
        padded = ckpt_actions + [-1] * (max_moves - len(ckpt_actions))
        best_actions = jnp.array(padded[:max_moves], dtype=jnp.int16)

        level_state = LevelState(
            level=entry["level"],
            iteration=entry["iteration"],
            sub_search=entry["sub_search"],
            policy=policy,
            best_score=_best_score(entry["best_score"]),
            best_length=int(entry["best_length"]),
            best_actions=best_actions,
            key=key,
        )
        stack.append(level_state)

    elapsed_s = data.get("elapsed_s", 0.0)
    iter_0_elapsed = data.get("iter_0_elapsed")

    return CheckpointV2(
        version=2,
        stack=stack,
        elapsed_s=elapsed_s,
        iter_0_elapsed=iter_0_elapsed,
    )
