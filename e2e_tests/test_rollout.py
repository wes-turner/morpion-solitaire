"""E2E tests for action_utils rollouts."""

import jax
import pytest

import morpion
from morpion import action_utils


@pytest.mark.timeout(30)
def test_random_rollout_lengths_are_reproducible():
    env = morpion.make(board_size=23, render_mode=morpion.RenderMode.DISABLED)
    key = jax.random.PRNGKey(42)

    # Pinned PRNG draws from the sampler in action_utils. Regenerate whenever the
    # sampling stream changes intentionally: any correct uniform sampler over legal
    # moves is free to consume randomness differently and shift every value here.
    # Not a distribution check -- real rollout lengths are bimodal, and roughly a
    # fifth of random games end at 20 moves, the minimum possible 5T game.
    expected = [60, 59, 60, 64, 27, 58, 60, 68, 21, 60]
    lengths = []
    for _ in range(len(expected)):
        state = env.reset()
        key, subkey = jax.random.split(key)
        _, move_count, new_key = action_utils.random_rollout(env, subkey, state=state)
        key = new_key
        lengths.append(int(move_count))

    assert lengths == expected
