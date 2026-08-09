"""The advantage/softmax peel-off must respect the configured gamma."""

import jax
import jax.numpy as jnp
import pytest

import morpion
from morpion.rendering import RenderMode

from nrpa.adapt import adapt_replay, generalized_gradient_replay
from nrpa.search import LevelSpec, build_search

MAX_MOVES = 180
ALPHA = 1.0


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=RenderMode.DISABLED)


@pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
@pytest.mark.parametrize("gamma", [0.0, 0.5])
def test_peeloff_uses_configured_gamma(env, adapt_mode, gamma):
    """With iters=1 the loop body never runs, so the evolved policy is exactly
    the peel-off update. It must equal the gamma-interpolated gradient, not the
    gamma=1.0 adapt_replay."""
    specs = [LevelSpec(iters=1, width=4, adapt=adapt_mode, gamma=gamma)]
    fn = jax.jit(build_search(env, specs, ALPHA, MAX_MOVES))

    policy = jnp.zeros(env.cache.num_lines, dtype=jnp.float32)
    actions, length, _score, evolved = fn(policy, jax.random.PRNGKey(0))

    expected = policy + generalized_gradient_replay(
        policy, actions, length, env, ALPHA, MAX_MOVES, gamma
    )
    wrong = adapt_replay(policy, actions, length, env, ALPHA, MAX_MOVES)

    assert not jnp.allclose(expected, wrong), (
        "test is vacuous — gamma made no difference for this trajectory"
    )
    assert jnp.allclose(evolved, expected, atol=1e-5)


@pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
def test_peeloff_at_gamma_one_is_adapt_replay(env, adapt_mode):
    """Regression guard: gamma=1.0 behaviour must not change."""
    specs = [LevelSpec(iters=1, width=4, adapt=adapt_mode, gamma=1.0)]
    fn = jax.jit(build_search(env, specs, ALPHA, MAX_MOVES))

    policy = jnp.zeros(env.cache.num_lines, dtype=jnp.float32)
    actions, length, _score, evolved = fn(policy, jax.random.PRNGKey(0))

    expected = adapt_replay(policy, actions, length, env, ALPHA, MAX_MOVES)
    assert jnp.allclose(evolved, expected, atol=1e-5)
