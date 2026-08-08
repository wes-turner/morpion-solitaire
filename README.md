# Morpion Solitaire

A GPU-accelerated [Morpion Solitaire](https://en.wikipedia.org/wiki/Join_Five) environment built on [JAX](https://github.com/jax-ml/jax).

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

## Running tests

Unit tests:

```bash
pytest tests/ -v
```

End-to-end tests:

```bash
pytest e2e_tests/ -v
```

**Note:** The e2e test (`test_rollout.py`) asserts hardcoded PRNG-derived move counts. These values are specific to the JAX sampling path and may break across JAX versions. If the e2e test fails after a JAX upgrade, verify the rollout logic is correct and update the expected values.

## License

This project is licensed under the [Mozilla Public License 2.0](LICENSE).
