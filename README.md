# Morpion Solitaire

A GPU-accelerated [Morpion Solitaire](https://en.wikipedia.org/wiki/Join_Five) environment built on [JAX](https://github.com/jax-ml/jax), with an NRPA solver.

## What is Morpion Solitaire?

Morpion Solitaire (also known as Join Five) is a single-player paper-and-pencil game. Starting from a cross-shaped grid of dots, the player draws line segments of exactly 5 collinear points, placing one new dot per move at the gap that completes the line. The goal is to maximize the number of moves before no legal moves remain.

The game is a benchmark for combinatorial search — the optimal solution is unknown even for modest board sizes.

## Installation

```bash
git clone <repo-url> morpion-solitaire
cd morpion-solitaire
pip install -e ".[dev]"
```

## Quick start

```python
import jax
import morpion
from morpion import action_utils, RenderMode

# Create an environment (rendering disabled for headless use)
env = morpion.make(board_size=23, render_mode=RenderMode.DISABLED)

# Reset to initial state
state = env.reset()

# Run a random rollout
key = jax.random.PRNGKey(0)
state, move_count, key = action_utils.random_rollout(env, key, state=state)
print(f"Game finished after {move_count} moves")
```

### Manual step loop

```python
import jax
import jax.numpy as jnp
import morpion
from morpion import RenderMode

env = morpion.make(board_size=23, render_mode=RenderMode.DISABLED)
state = env.reset()
key = jax.random.PRNGKey(0)

while not state.done:
    # Sample a random legal move
    legal_moves = jnp.where(state.move_mask)[0]
    key, subkey = jax.random.split(key)
    line_id = jax.random.choice(subkey, legal_moves)

    state, reward, done = env.step(state, line_id)

print(f"Final score: {state.move_count}")
```

## Render modes

The environment supports several render modes, set at creation time:

| Mode | Description |
|---|---|
| `RenderMode.INTERACTIVE` | Opens a matplotlib window with live updates (default) |
| `RenderMode.RGB` | Returns an RGBA numpy array (for programmatic use) |
| `RenderMode.DISABLED` | No rendering (headless / training workloads) |

```python
import jax.numpy as jnp

env = morpion.make(board_size=23, render_mode=morpion.RenderMode.INTERACTIVE)
state = env.reset()

# render() needs the LineIds played so far, in order -- empty at reset.
actions = jnp.array([], dtype=jnp.int16)
env.render(state, actions)  # Opens interactive window
```

## NRPA solver

`nrpa/` implements Nested Rollout Policy Adaptation ([Rosin 2011](http://www.chrisrosin.com/rosin-ijcai11.pdf)). A level-0 playout samples each move from a Gibbs distribution over per-line weights. A level-N search runs many level-(N-1) searches, keeps the best sequence it saw, and adapts the weights toward that sequence before its next iteration. The `advantage` and `softmax` adaptation modes are generalized variants in the spirit of [Generalized NRPA](https://arxiv.org/abs/2003.10024) (Cazenave 2020).

### Running a search

Levels are given leaf-to-root as `N[xP][:adapt][:gGAMMA][:bBETA][:aALPHA]`, comma-separated, where `N` is iterations and `P` is the number of sub-searches run in parallel at that level. Each comma adds a new root wrapping everything to its left.

```bash
PYTHONPATH=$PWD python -m nrpa.run_nrpa --levels '10x10,10x10' --seed 42
```

That is a two-level search — an inner level of 10 iterations × 10 vmapped rollouts, wrapped in a root of 10 iterations × 10 sub-searches, so 10,000 rollouts in a few seconds on one GPU. It prints:

```
=== NRPA Result ===
Score: 94
Moves: 94
Levels: 10×10b 10×10b | [1.00,1.00] [1.00,1.00]
Rollouts: 10,000
Time: 7.3s (1,377 rollouts/s)
```

The search is deterministic given a seed, so that score is reproducible rather than typical.

Other flags: `--fuse N` sets how many bottom levels are JIT-compiled into a single kernel, `--gpus` distributes that kernel with `pmap`, and `--log-file` writes one JSONL record per root iteration. `--help` lists them all.

### Checkpointing and resume

Setting `--log-file` also enables checkpointing, to a sibling `.ckpt.json`; `--no-checkpoint` turns it off. Re-running the same command resumes. The checkpoint records the config, JAX version and device kind, and refuses to load if any it recorded disagrees with the current run — a checkpoint written before a field existed is accepted, since there is nothing to compare. A finished run leaves a `{"completed": true}` sentinel, so re-running it is a no-op rather than a restart.

A checkpoint is written at every iteration of every level that runs as a Python loop. Without `--fuse` that means the root only, which is as coarse as the root's iteration count: a search whose root is `20x100` checkpoints twenty times however long it runs. `--fuse` turns the levels above the boundary into Python loops as well, and each of them multiplies the checkpoint rate by its own iteration count — so `'18x100,18x75,18x10,18x8,18' --fuse 3` saves 19 times per root iteration instead of once.

Resume is exact: it restores each level's policy, PRNG key and best sequence, and continues the same search rather than an equivalent one. One case is not resumable that way — a level that dispatches width `P > 1` *sequentially* (any Python level except the fuse boundary, which dispatches batched) stops partway through a position the checkpoint does not record. Such a run falls back to root-only checkpoints and says so on stdout.

### Correctness reference

`e2e_tests/nrpa/serial_oracle.py` is a direct Python implementation of Rosin's Algorithm 3, kept as an oracle against the JIT state machine. It imports only `adapt`/`adapt_replay`, so it covers `adapt="best"` at `gamma=1` and nothing else; the other adaptation modes are covered by unit tests rather than by the oracle.

`e2e_tests/test_5t_validator.py` is a second independent check: it reimplements the 5T rules in plain Python, sharing no code with `morpion/`, and replays generated games through them to confirm each move was legal and each game ended genuinely stuck.

## Running tests

Run from the repo root with the root on `sys.path` — `e2e_tests/nrpa/test_nrpa_e2e.py` imports `e2e_tests.nrpa.serial_oracle`, which resolves only that way unless the package is installed.

Unit tests:

```bash
PYTHONPATH=$PWD pytest tests/ -v
```

End-to-end tests:

```bash
PYTHONPATH=$PWD pytest e2e_tests/ -v
```

**Note:** `e2e_tests/test_rollout.py` pins a sequence of PRNG-derived move counts. It is a change-detector for the sampling stream, not a check on rollout quality: any correct uniform sampler over legal moves is free to consume randomness differently, and doing so shifts every pinned value at once. If it fails, establish whether the sampler changed intentionally, then regenerate the values — do not assume the environment is broken.

## License

This project is licensed under the [Mozilla Public License 2.0](LICENSE).
