"""CLI entry point for running NRPA searches."""

import argparse
import json
import math
import time

from nrpa.orchestrator import run_levels
from nrpa.search import LevelSpec
from runner.tools.log_utils import levels_list_to_display

VALID_ADAPT = ("best", "advantage", "softmax")


def _parse_levels(value: str) -> list[LevelSpec]:
    """Parse level specs into a list of LevelSpec.

    Syntax: N[xP][:adapt][:gGAMMA][:bBETA][:aALPHA]
    Examples:
        '20x64,20x8,20'               -> defaults (adapt=best, gamma=1.0)
        '20x100:advantage,20x10,5'    -> advantage at rollout leaf
        '20x8:softmax:g0.5:b2.0,20,5' -> softmax with gamma and beta
        '20:g0.5,20,5'                -> best with gamma=0.5
        '20x10:a2.0,5'                -> per-level alpha=2.0 at rollout leaf

    Specs are leaf-to-root order, comma-separated.  Every left-prefix is
    a complete search tree — each comma appends a new root wrapping
    everything to its left:

        "20x100:advantage,20x10,5" builds:

          search root:  5 greedy iterations
            └─ mid:     20 iters × 10 sub-searches
                └─ rollout parent:  20 iters × 100 vmapped rollouts (advantage)
                    └─ rollouts (leaf)

        level_specs[0]  = rollout leaf (leftmost)
        level_specs[-1] = search root  (rightmost)

    Raises:
        argparse.ArgumentTypeError: On invalid format.
    """
    specs = []
    for part in value.split(","):
        part = part.strip()
        adapt_mode = "best"
        gamma = 1.0
        beta = 1.0
        alpha = None

        # Split on 'x' to separate iters from width+modifiers
        if "x" in part:
            left, right = part.split("x", 1)
        else:
            left = part
            right = None

        # Parse left side: N[:modifier...]
        left_pieces = left.split(":")
        try:
            iters = int(left_pieces[0])
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid iterations in '{part}': '{left_pieces[0]}'"
            )
        # Process left-side modifiers (after N)
        for modifier in left_pieces[1:]:
            adapt_mode, gamma, beta, alpha = _parse_modifier(
                modifier, adapt_mode, gamma, beta, alpha, part
            )

        # Parse right side: P[:modifier...]
        if right is not None:
            right_pieces = right.split(":")
            try:
                width = int(right_pieces[0])
            except ValueError:
                raise argparse.ArgumentTypeError(
                    f"Invalid width in '{part}': '{right_pieces[0]}'"
                )
            # Process right-side modifiers (after P)
            for modifier in right_pieces[1:]:
                adapt_mode, gamma, beta, alpha = _parse_modifier(
                    modifier, adapt_mode, gamma, beta, alpha, part
                )
        else:
            width = 1

        if iters < 1:
            raise argparse.ArgumentTypeError(
                f"Iterations must be >= 1, got {iters} in '{part}'"
            )
        if width < 1:
            raise argparse.ArgumentTypeError(
                f"Width must be >= 1, got {width} in '{part}'"
            )
        if not (0.0 <= gamma <= 1.0):
            raise argparse.ArgumentTypeError(
                f"gamma must be in [0,1], got {gamma} in '{part}'"
            )

        specs.append(LevelSpec(
            iters=iters, width=width, adapt=adapt_mode,
            gamma=gamma, beta=beta, alpha=alpha,
        ))
    if not specs:
        raise argparse.ArgumentTypeError("--levels requires at least one spec")

    return specs


def _parse_modifier(modifier, adapt_mode, gamma, beta, alpha, part):
    """Parse a single modifier token (adapt name, gGAMMA, bBETA, or aALPHA)."""
    modifier_lower = modifier.lower()
    if modifier_lower in VALID_ADAPT:
        adapt_mode = modifier_lower
    elif modifier_lower.startswith("g"):
        try:
            gamma = float(modifier_lower[1:])
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid gamma value in '{part}': '{modifier}'"
            )
    elif modifier_lower.startswith("b"):
        try:
            beta = float(modifier_lower[1:])
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid beta value in '{part}': '{modifier}'"
            )
    elif modifier_lower.startswith("a"):
        try:
            alpha = float(modifier_lower[1:])
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid alpha value in '{part}': '{modifier}'"
            )
    else:
        raise argparse.ArgumentTypeError(
            f"Unknown modifier '{modifier}' in '{part}'. "
            f"Valid adapt modes: {VALID_ADAPT}. "
            f"Use :gVALUE for gamma, :bVALUE for beta, :aVALUE for alpha."
        )
    return adapt_mode, gamma, beta, alpha


def _parse_duration(s: str) -> float:
    """Parse a duration string like '20m', '1h', '30s' to seconds."""
    s = s.strip().lower()
    if s.endswith("h"):
        return float(s[:-1]) * 3600
    elif s.endswith("m"):
        return float(s[:-1]) * 60
    elif s.endswith("s"):
        return float(s[:-1])
    else:
        return float(s)


def main():
    parser = argparse.ArgumentParser(
        description="Run NRPA (Nested Rollout Policy Adaptation) search for Morpion Solitaire."
    )
    parser.add_argument(
        "--levels", type=_parse_levels, required=True,
        help="Per-level search spec as N[xP][:adapt][:gGAMMA][:bBETA][:aALPHA],... "
             "(leaf-to-root order: rollout leaf first, search root last). "
             "adapt: best|advantage|softmax. "
             "E.g. '20x64,20x8,20' or '20x100:advantage,20x10,5' or "
             "'20x8:softmax:g0.5:b2.0,20,5' or '20x10:a2.0,5'.",
    )
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Adaptation rate (default: 1.0)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--board-size", type=int, default=32,
                        help="Board size (default: 32)")
    parser.add_argument("--max-moves", type=int, default=180,
                        help="Max trajectory length (default: 180)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print progress")
    parser.add_argument("--chunk-size", type=int, default=1,
                        help="Outer iterations per progress report (default: 1)")
    parser.add_argument("--log-file", type=str, default=None,
                        help="Path to write JSONL log entries")
    parser.add_argument("--experiment-name", type=str, default=None,
                        help="Tag for log entries (e.g. 'alpha_sweep')")
    parser.add_argument("--meta-json", type=str, default=None,
                        help="Opaque JSON blob passed through to every JSONL log entry")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Early-kill timeout in seconds. Terminates search when "
                             "extrapolated total time exceeds timeout * 1.1.")
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="Disable checkpoint saving/loading. By default, "
                             "checkpoints are enabled when --log-file is set.")
    parser.add_argument(
        "--fuse", type=int, default=None,
        help="Fuse the bottom N levels into one JIT kernel. "
             "Levels above the fuse boundary become Python loops with "
             "sequential sub-searches and checkpointing. "
             "Default: all inner levels (today's behavior).",
    )
    parser.add_argument(
        "--gpus", type=str, default=None,
        help="Comma-separated GPU IDs for pmap distribution. "
             "Requires --fuse. E.g. '0,1,2,3,4,5,6,7'.",
    )
    parser.add_argument(
        "--checkpoint-every", type=str, default=None,
        help="Wall-clock checkpoint interval. E.g. '20m', '1h', '30s'. "
             "Default: checkpoint every root iteration.",
    )

    args = parser.parse_args()

    level_specs = args.levels
    total_rollouts = math.prod(s.iters * s.width for s in level_specs)

    # Parse --fuse
    fuse_depth = args.fuse
    num_levels = len(level_specs)
    if fuse_depth is not None:
        if fuse_depth < 0:
            parser.error("--fuse must be >= 0")
        if fuse_depth >= num_levels:
            parser.error(
                f"--fuse must be < total levels ({num_levels}). "
                f"Use {num_levels - 1} to fuse all inner levels (the default)."
            )

    # Parse --gpus
    gpu_ids = None
    if args.gpus is not None:
        if fuse_depth is None:
            parser.error("--gpus requires --fuse")
        gpu_ids = [int(g) for g in args.gpus.split(",")]
        if len(gpu_ids) < 2:
            parser.error("--gpus requires at least 2 GPU IDs")

    # Parse --checkpoint-every
    checkpoint_interval_s = None
    if args.checkpoint_every is not None:
        checkpoint_interval_s = _parse_duration(args.checkpoint_every)

    # Parse meta JSON if provided
    meta = None
    if args.meta_json:
        meta = json.loads(args.meta_json)

    start = time.time()
    traj = run_levels(
        level_specs=level_specs,
        seed=args.seed,
        alpha=args.alpha,
        board_size=args.board_size,
        max_moves=args.max_moves,
        verbose=args.verbose,
        chunk_size=args.chunk_size,
        log_file=args.log_file,
        experiment_name=args.experiment_name,
        meta=meta,
        timeout_s=args.timeout,
        checkpoint=not args.no_checkpoint,
        fuse_depth=fuse_depth,
        gpu_ids=gpu_ids,
        checkpoint_interval_s=checkpoint_interval_s,
    )
    elapsed = time.time() - start

    length = int(traj.length)
    actions = [int(traj.actions[i]) for i in range(length)]
    rate = total_rollouts / max(elapsed, 1e-9)

    levels_display = levels_list_to_display([
        {
            "n": s.iters, "p": s.width, "adapt": s.adapt,
            "alpha": s.alpha if s.alpha is not None else args.alpha,
            "gamma": s.gamma,
        }
        for s in level_specs
    ])

    print(f"\n=== NRPA Result ===")
    print(f"Score: {float(traj.score):.0f}")
    print(f"Moves: {length}")
    print(f"Levels: {levels_display}")
    print(f"Rollouts: {total_rollouts:,}")
    print(f"Time: {elapsed:.1f}s ({rate:,.0f} rollouts/s)")
    print(f"Actions (LineIds): {actions}")


if __name__ == "__main__":
    main()
