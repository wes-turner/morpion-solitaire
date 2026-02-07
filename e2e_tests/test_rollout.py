"""E2E tests for action_utils rollouts."""

import jax
import pytest

import morpion
from morpion import action_utils


@pytest.mark.timeout(30)
def test_random_rollout_distribution():
    env = morpion.make(board_size=23, render_mode=morpion.RenderMode.DISABLED)
    key = jax.random.PRNGKey(42)

    # Precomputed from the JAX sampling path after the jittable action_utils refactor
    expected = [63, 66, 68, 61, 64, 60, 63, 60, 66, 62]
    lengths = []
    for _ in range(len(expected)):
        state = env.reset()
        key, subkey = jax.random.split(key)
        _, move_count, new_key = action_utils.random_rollout(env, subkey, state=state)
        key = new_key
        lengths.append(int(move_count))

    assert lengths == expected
