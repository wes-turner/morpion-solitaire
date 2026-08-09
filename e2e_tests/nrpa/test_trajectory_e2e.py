"""E2E tests for trajectory recording through the real Morpion environment.

These tests exercise the full dependency chain: real MorpionEnv (with
StructuredCache), real weighted_sample_action, and real jax.lax.while_loop
compilation. Unit tests live in tests/nrpa/test_trajectory.py.
"""

import jax
import jax.numpy as jnp
import pytest

import morpion
from nrpa.trajectory import rollout_with_trajectory, rollout_without_masks


MAX_MOVES = 180


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=morpion.RenderMode.DISABLED)


@pytest.fixture(scope="module")
def num_lines(env):
    return env.cache.num_lines


class TestTrajectoryE2E:

    def test_actions_replay_with_matching_masks(self, env, num_lines):
        """Recorded actions replay through real env to terminal state,
        and recorded move masks match real env state at each step."""
        state = env.reset()
        key = jax.random.PRNGKey(42)
        weights = jnp.zeros(num_lines, dtype=jnp.float32)

        traj = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)
        length = int(traj.length)

        # Replay each action through the real env.
        replay_state = env.reset()
        for i in range(length):
            action = int(traj.actions[i])
            assert jnp.array_equal(
                replay_state.move_mask, traj.move_masks[i]
            ), f"Move mask mismatch at step {i}"
            assert traj.move_masks[i, action], f"Action {action} at step {i} was not legal"
            replay_state, _, _ = env.step(
                replay_state, jnp.array(action, dtype=jnp.int32)
            )

        assert bool(replay_state.done), "Terminal state should be done"

    def test_both_variants_match(self, env, num_lines):
        """rollout_with_trajectory and rollout_without_masks produce
        identical actions/length/score through the real env."""
        state = env.reset()
        key = jax.random.PRNGKey(42)
        weights = jnp.zeros(num_lines, dtype=jnp.float32)

        traj_with = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)
        traj_without = rollout_without_masks(env, key, state, weights, MAX_MOVES)

        assert int(traj_with.length) == int(traj_without.length)
        assert float(traj_with.score) == float(traj_without.score)
        length = int(traj_with.length)
        assert jnp.array_equal(
            traj_with.actions[:length], traj_without.actions[:length]
        )
