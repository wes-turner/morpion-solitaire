# Morpion Solitaire

A GPU-accelerated [Morpion Solitaire](https://en.wikipedia.org/wiki/Join_Five) environment built on [JAX](https://github.com/jax-ml/jax), with an NRPA solver. Sustains **2.3M rollouts/s on 8× MI300X** — see [Performance](#performance) for the configuration and single-GPU figures.

## What is Morpion Solitaire?

Morpion Solitaire (also known as Join Five) is a single-player paper-and-pencil game. Starting from a cross-shaped grid of dots, the player draws line segments of exactly 5 collinear points, placing one new dot per move at the gap that completes the line. The goal is to maximize the number of moves before no legal moves remain.

The game is a benchmark for combinatorial search — the optimal solution is unknown even for modest board sizes.

## Installation

Requires Python 3.12+.

```bash
pip install -e ".[dev]"
```

This installs the CPU build of JAX. For GPU, install a matching JAX backend first — [CUDA or ROCm](https://docs.jax.dev/en/latest/installation.html) — since the wheel is platform-specific and not pinned here.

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

The loop above is plain Python, for illustration. `step()` is pure and `State` is a flat pytree of fixed-shape arrays, so the same rollout compiles — `action_utils.random_rollout` is this loop written as a `lax.while_loop`. `jax.vmap` over a batch of PRNG keys is the technique the solver uses to run tens of thousands of games at once.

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

`nrpa/` implements Nested Rollout Policy Adaptation ([Rosin 2011](http://www.chrisrosin.com/rosin-ijcai11.pdf)), which adds a learned playout policy to the nested search structure of Nested Monte-Carlo Search ([Cazenave 2009](https://ijcai.org/papers09/Abstracts/083.html)). A level-0 playout samples each move from a Gibbs distribution over per-line weights. A level-N search runs many level-(N-1) searches, keeps the best sequence it saw, and adapts the weights toward that sequence before its next iteration.

### Running a search

Levels are given leaf-to-root as `N[xP][:adapt][:gGAMMA][:bBETA][:aALPHA]`, comma-separated, where `N` is iterations and `P` is the number of sub-searches run in parallel at that level. Each comma adds a new root wrapping everything to its left, so the leftmost spec is the rollout leaf and the rightmost is the search root.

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
```

The search is deterministic given a seed, so that score is reproducible rather than typical.

A deeper example, with a per-level modifier, and the tree it builds:

```
'20x100:advantage,20x10,5'

  5                search root, 5 iterations
  └─ 20x10         20 iterations × 10 sub-searches
     └─ 20x100     20 iterations × 100 vmapped rollouts, advantage adapt
        └─ (rollouts)
```

The per-level modifiers are:

| | |
|---|---|
| `:best` (default), `:advantage`, `:softmax` | how the level adapts its policy. `best` is Rosin's rule — adapt toward the best sequence seen so far. The other two are generalized variants in the spirit of [GNRPA](https://arxiv.org/abs/2003.10024) (Cazenave 2020). |
| `:gGAMMA` | at `g1.0` (default) the adaptation is Rosin's, updating the policy after each move of the replayed sequence. Lower values interpolate toward evaluating every move at the weights the level started with. |
| `:bBETA` | softmax temperature; applies only to `:softmax`. |
| `:aALPHA` | overrides the global `--alpha` for this level. |

Other flags: `--fuse N` sets how many bottom levels are JIT-compiled into a single kernel, `--gpus` distributes that kernel with `pmap`, and `--log-file` writes one JSONL record per root iteration — the checkpoint, described below, is written far more often. `--help` lists them all.

### Algorithm

With `P = 1` at every level this is Rosin's NRPA. `P > 1` is an extension this implementation adds for GPU occupancy, and it changes the algorithm.

NRPA's recursion is sequential: a level's iterations must run in order, because each one adapts the policy the next one uses. A GPU needs tens of thousands of concurrent games to be busy, and the only place that concurrency can come from is running sub-searches side by side. So a level of width `P` evaluates `P` independent sub-searches from the same policy each iteration and keeps the best of them. Widths nest and multiply — a level of width 10 wrapping a level of width 75 has 750 games in flight — so **the number of concurrent games is the product of `P` over all levels**.

The two axes are not interchangeable. The policy update compounds across a level's `N` iterations, each one adapting the weights the next will use. The `P` sub-searches within a single iteration share one policy and do not learn from each other, so `P` only improves the candidate that iteration produces. At the leaf this resembles [Stabilized NRPA](http://arxiv.org/abs/2101.03563) (Cazenave et al. 2021), which likewise evaluates the lowest level several times; above the leaf it has no direct published counterpart.

Parallel NRPA has been approached two ways in the literature. Nagórko's *Parallel Nested Rollout Policy Adaptation* parallelizes the sequential algorithm directly — "deterministic and computes the same result that the sequential version does" — so the parallelism buys wall-clock speed rather than changing the search; he reports a level-6 search with 80 iterations per level on 768 cores. Négrevergne and Cazenave's *Distributed Nested Rollout Policy for SameGame*, which Nagórko describes as using parallelism "to widen the search", is the family this implementation falls in: `P` supplies the concurrent games a GPU needs to stay busy.

### Fusing

`--fuse N` compiles the bottom `N` levels into a single JIT kernel. Levels above it run as Python loops, dispatching one sub-search at a time. That boundary decides two things at once.

**Concurrency.** The fused kernel runs the product of `P` over the levels it contains, and that product is how many games are in flight — what fills the GPU. Levels above the boundary add nothing to it, since their `P` is a Python loop.

**Checkpoint granularity.** A checkpoint is written at every iteration of every Python level. Fusing all inner levels leaves only the root, so the finest recovery point is one root iteration; each level left outside the kernel multiplies the save rate by its own `N`.

### Multiple GPUs

```bash
python -m nrpa.run_nrpa --levels '10x100,10x75,10x10,10x8,12' \
  --fuse 3 --gpus 0,1,2,3,4,5,6,7
```

`--gpus` distributes the level at the fuse boundary with `pmap`, so it requires `--fuse`, and that level's `P` must be divisible by the device count.

Here the kernel holds `10x100,10x75,10x10` and runs 100 × 75 × 10 = 75,000 concurrent games per device; the boundary level `10x8` spreads across the 8 GPUs; and the root has `P = 1`, so its 12 iterations dispatch in sequence. The two Python levels — root and boundary — give 12 × 10 = 120 checkpoints across the run instead of 12.

### Checkpointing and resume

Setting `--log-file` also enables checkpointing, to a sibling `.ckpt.json`; `--no-checkpoint` turns it off. Re-running the same command resumes. The checkpoint records the config, JAX version and device kind, and refuses to load if any it recorded disagrees with the current run — a checkpoint written before a field existed is accepted, since there is nothing to compare. A finished run leaves a `{"completed": true}` sentinel, so re-running it is a no-op rather than a restart.

A checkpoint is written at every iteration of every level that runs as a Python loop. Without `--fuse` that means the root only, which is as coarse as the root's iteration count: a search whose root is `20x100` checkpoints twenty times however long it runs. `--fuse` turns the levels above the boundary into Python loops as well, and each of them multiplies the checkpoint rate by its own iteration count — so `'18x100,18x75,18x10,18x8,18' --fuse 3` saves 19 times per root iteration instead of once.

The checkpoint and the log do different jobs. The checkpoint is state: overwritten on every save, and replaced by the sentinel when the run finishes, so nothing of it survives a completed run. The log is the record — append-only, one entry per root iteration, plus a final entry carrying the action sequence and the whole policy vector. It also holds figures the checkpoint never had: `cand_score`, the score of the candidate that iteration produced as distinct from the running best, per-iteration timing and throughput, and summary statistics of the policy.

Resume is exact: it restores each level's policy, PRNG key and best sequence, and continues the same search rather than an equivalent one. One case is not resumable that way — a level that dispatches width `P > 1` *sequentially* (any Python level except the fuse boundary, which dispatches batched) stops partway through a position the checkpoint does not record. Such a run falls back to root-only checkpoints and says so on stdout.

### Correctness reference

`e2e_tests/nrpa/serial_oracle.py` is a direct Python implementation of Rosin's Algorithm 3, kept as an oracle against the JIT state machine. It imports only `adapt`/`adapt_replay`, so it covers `adapt="best"` at `gamma=1` and nothing else; the other adaptation modes are covered by unit tests rather than by the oracle.

`e2e_tests/test_5t_validator.py` is a second independent check: it reimplements the 5T rules in plain Python, sharing no code with `morpion/`, and replays generated games through them to confirm each move was legal and each game ended genuinely stuck.

## Performance

Measured on 8× AMD Instinct MI300X, JAX 0.6.0 ROCm, `board_size=32` (3,360 lines), `max_moves=180`:

| | concurrent games | rollouts/s |
|---|---|---|
| 1 GPU | 75,000 | 300,000 |
| 8 GPUs (`--gpus`) | 600,000 | 2,320,000 |

7.7× on 8 devices. The 8-GPU figure is a sustained rate: 72 billion rollouts in 8.6 hours.

Throughput rises sublinearly with P-product and eventually saturates, since past some width the device is already full. Where that knee falls is a property of the card; on these MI300X it is around 60,000–90,000 games per GPU, and it will be elsewhere on other hardware.

Cost is also linear in `--max-moves`, and that part is not hardware-dependent: the rollout kernel runs a fixed number of steps regardless of when a game ends, so doubling the cap doubles the work.

To find the knee on your own hardware, run short searches with the same level shape and increasing `P`, and watch `iter_rollouts_per_s` in the `--log-file` output — discarding the first root iteration, which includes JIT compilation.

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
