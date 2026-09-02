"""E2E tests for trajectory recording through the real Morpion environment.

These tests exercise the full dependency chain: real MorpionEnv (with
StructuredCache), real weighted_sample_action, and real jax.lax.while_loop
compilation. Unit tests live in tests/nrpa/test_trajectory.py.
"""

import jax
import jax.numpy as jnp
import pytest

import morpion
from nrpa.trajectory import (
    rollout_scan_neutral,
    rollout_with_trajectory,
    rollout_without_masks,
)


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

    @pytest.mark.parametrize("seed", [0, 1, 42, 1234])
    def test_scan_rollout_is_bit_identical_to_while_loop(self, env, num_lines,
                                                         seed):
        """`rollout_scan_neutral` reproduces `rollout_without_masks` exactly.

        Compares the whole action buffer, not just the played prefix: the
        neutralised steps past termination must write back the padding they
        found, so the two kernels agree on every slot.
        """
        state = env.reset()
        key = jax.random.PRNGKey(seed)
        weights = jnp.zeros(num_lines, dtype=jnp.float32)

        expected = rollout_without_masks(env, key, state, weights, MAX_MOVES)
        actual = rollout_scan_neutral(env, key, state, weights, MAX_MOVES)

        assert int(actual.length) == int(expected.length)
        assert float(actual.score) == float(expected.score)
        assert jnp.array_equal(actual.actions, expected.actions)

    def test_scan_rollout_is_bit_identical_under_vmap(self, env, num_lines):
        """Identity survives batching, which is the case that motivates SCAN.

        The scalar test above cannot fail for the reason SCAN exists: the
        `while_loop` batching rule only inserts its per-lane selects under
        `vmap`. A batch with staggered termination is what exercises the
        neutralised gating on lanes that finish early while others continue.
        """
        state = env.reset()
        keys = jax.random.split(jax.random.PRNGKey(7), 8)
        weights = jnp.zeros(num_lines, dtype=jnp.float32)

        def run(fn):
            return jax.vmap(lambda k: fn(env, k, state, weights, MAX_MOVES))(keys)

        expected = run(rollout_without_masks)
        actual = run(rollout_scan_neutral)

        # Staggered termination is what makes this test meaningful; a batch
        # that finishes in lockstep would not exercise the gating.
        assert len(set(expected.length.tolist())) > 1, "lengths did not vary"
        assert jnp.array_equal(actual.length, expected.length)
        assert jnp.array_equal(actual.score, expected.score)
        assert jnp.array_equal(actual.actions, expected.actions)

    def test_scan_rollout_matches_while_loop_at_the_buffer_cap(self, env,
                                                               num_lines):
        """Both kernels cap length at `max_moves` the same way.

        This is the one place the two loop structures genuinely differ: the
        while_loop stops on its `step < max_moves` guard, while the scan
        simply runs out of iterations with the lane still active. Games at
        the settings above never reach the cap, so nothing else here covers
        it; a deliberately short buffer does.
        """
        short_buffer = 10
        state = env.reset()
        key = jax.random.PRNGKey(42)
        weights = jnp.zeros(num_lines, dtype=jnp.float32)

        expected = rollout_without_masks(env, key, state, weights, short_buffer)
        actual = rollout_scan_neutral(env, key, state, weights, short_buffer)

        assert int(expected.length) == short_buffer, "buffer was not reached"
        assert int(actual.length) == int(expected.length)
        assert jnp.array_equal(actual.actions, expected.actions)
