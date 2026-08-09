"""Unit tests for nrpa.trajectory.

Uses a FakeEnv and deterministic sampler to isolate trajectory module logic
from the real Morpion environment. The real env is exercised in
e2e_tests/nrpa/test_trajectory_e2e.py.
"""

import jax
import jax.numpy as jnp
import pytest

from morpion.types import LINE_ID_DTYPE, MOVE_COUNTER_DTYPE, State
from nrpa.trajectory import Trajectory, rollout_with_trajectory, rollout_without_masks

# ---------- FakeEnv constants ----------

NUM_LINES = 8
GAME_LENGTH = 5
MAX_MOVES = 10


# ---------- FakeEnv ----------

class FakeEnv:
    """Minimal env that terminates after a fixed number of steps.

    - All NUM_LINES actions are initially legal.
    - The move_mask rotates by 1 each step so each step has a distinct mask.
    - The game ends after GAME_LENGTH steps.
    """

    def reset(self) -> State:
        return State(
            points=jnp.zeros(1, dtype=jnp.uint8),
            occupancy=jnp.zeros(1, dtype=jnp.uint8),
            blocked=jnp.zeros(1, dtype=jnp.bool_),
            move_mask=jnp.ones(NUM_LINES, dtype=jnp.bool_),
            move_count=jnp.array(0, dtype=MOVE_COUNTER_DTYPE),
            done=jnp.array(False),
        )

    def step(self, state: State, action: jax.Array):
        new_count = state.move_count + 1
        done = new_count >= GAME_LENGTH
        move_mask = jnp.roll(state.move_mask, 1)
        new_state = state.replace(move_count=new_count, done=done, move_mask=move_mask)
        return new_state, jnp.float32(1.0), {}


# ---------- Deterministic sampler ----------

def deterministic_sampler(weights, state, key):
    """Always pick the first legal action (lowest index with mask=True)."""
    return jnp.argmax(state.move_mask.astype(jnp.int32)).astype(jnp.int32)


# ---------- Fixtures ----------

@pytest.fixture
def env():
    return FakeEnv()


@pytest.fixture
def state(env):
    return env.reset()


@pytest.fixture
def weights():
    return jnp.zeros(NUM_LINES, dtype=jnp.float32)


# ---------- TestRolloutWithTrajectory ----------

class TestRolloutWithTrajectory:

    def test_actions_recorded_correctly(self, env, state, weights, monkeypatch):
        """Buffer contains the deterministic sampler's choices at correct indices."""
        monkeypatch.setattr(
            "nrpa.trajectory.weighted_sample_action",
            deterministic_sampler,
        )
        key = jax.random.PRNGKey(0)
        traj = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)
        length = int(traj.length)

        # With all-True initial mask and rotation, argmax always returns 0
        # (the mask rotates but all bits are True in FakeEnv so argmax = 0).
        assert length == GAME_LENGTH
        for i in range(length):
            assert int(traj.actions[i]) == 0

    def test_move_masks_recorded_correctly(self, env, state, weights, monkeypatch):
        """Buffer contains FakeEnv's mask at each step."""
        monkeypatch.setattr(
            "nrpa.trajectory.weighted_sample_action",
            deterministic_sampler,
        )
        key = jax.random.PRNGKey(0)
        traj = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)
        length = int(traj.length)

        # Replay FakeEnv to get expected masks at each step.
        expected_state = env.reset()
        for i in range(length):
            expected_mask = expected_state.move_mask
            assert jnp.array_equal(traj.move_masks[i], expected_mask), (
                f"Mask mismatch at step {i}"
            )
            expected_state, _, _ = env.step(expected_state, jnp.array(0, dtype=jnp.int32))

    def test_score_equals_length(self, env, state, weights, monkeypatch):
        monkeypatch.setattr(
            "nrpa.trajectory.weighted_sample_action",
            deterministic_sampler,
        )
        key = jax.random.PRNGKey(0)
        traj = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)
        assert float(traj.score) == float(traj.length)
        assert int(traj.length) == GAME_LENGTH

    def test_padding_is_sentinel(self, env, state, weights, monkeypatch):
        """actions[length:] == -1 AND move_masks[length:] == False."""
        monkeypatch.setattr(
            "nrpa.trajectory.weighted_sample_action",
            deterministic_sampler,
        )
        key = jax.random.PRNGKey(0)
        traj = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)
        length = int(traj.length)

        assert jnp.all(traj.actions[length:] == -1), "Action padding should be -1"
        assert jnp.all(~traj.move_masks[length:]), "Mask padding should be all False"

    def test_all_actions_were_legal(self, env, state, weights, monkeypatch):
        monkeypatch.setattr(
            "nrpa.trajectory.weighted_sample_action",
            deterministic_sampler,
        )
        key = jax.random.PRNGKey(0)
        traj = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)
        length = int(traj.length)

        for i in range(length):
            action = int(traj.actions[i])
            assert traj.move_masks[i, action], f"Action {action} at step {i} was not legal"

    def test_deterministic_same_seed(self, env, state, weights):
        """Same key produces identical trajectory (uses real weighted_sample_action)."""
        key = jax.random.PRNGKey(99)
        traj1 = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)
        traj2 = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)

        assert int(traj1.length) == int(traj2.length)
        length = int(traj1.length)
        assert jnp.array_equal(traj1.actions[:length], traj2.actions[:length])

    def test_different_seeds_differ(self, env, state, weights):
        """Different keys produce different trajectories (uses real weighted_sample_action)."""
        traj1 = rollout_with_trajectory(env, jax.random.PRNGKey(0), state, weights, MAX_MOVES)
        traj2 = rollout_with_trajectory(env, jax.random.PRNGKey(1), state, weights, MAX_MOVES)

        differ = (int(traj1.length) != int(traj2.length)) or not jnp.array_equal(
            traj1.actions[: int(traj1.length)], traj2.actions[: int(traj2.length)]
        )
        assert differ, "Different seeds should produce different trajectories"


# ---------- TestRolloutWithoutMasks ----------

class TestRolloutWithoutMasks:

    def test_actions_match_with_masks_version(self, env, state, weights, monkeypatch):
        """Both variants produce identical actions/length/score."""
        monkeypatch.setattr(
            "nrpa.trajectory.weighted_sample_action",
            deterministic_sampler,
        )
        key = jax.random.PRNGKey(42)
        traj_with = rollout_with_trajectory(env, key, state, weights, MAX_MOVES)
        traj_without = rollout_without_masks(env, key, state, weights, MAX_MOVES)

        assert int(traj_with.length) == int(traj_without.length)
        assert float(traj_with.score) == float(traj_without.score)
        length = int(traj_with.length)
        assert jnp.array_equal(
            traj_with.actions[:length], traj_without.actions[:length]
        )

    def test_move_masks_is_dummy(self, env, state, weights, monkeypatch):
        """rollout_without_masks returns a minimal (1, 1) dummy move_masks."""
        monkeypatch.setattr(
            "nrpa.trajectory.weighted_sample_action",
            deterministic_sampler,
        )
        key = jax.random.PRNGKey(42)
        traj = rollout_without_masks(env, key, state, weights, MAX_MOVES)
        assert traj.move_masks.shape == (1, 1)

    def test_padding_is_sentinel(self, env, state, weights, monkeypatch):
        """Actions after length should be -1 sentinel."""
        monkeypatch.setattr(
            "nrpa.trajectory.weighted_sample_action",
            deterministic_sampler,
        )
        key = jax.random.PRNGKey(1)
        traj = rollout_without_masks(env, key, state, weights, MAX_MOVES)
        length = int(traj.length)

        assert jnp.all(traj.actions[length:] == -1), "Padding should be -1 sentinel"
