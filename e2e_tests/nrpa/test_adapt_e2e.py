"""E2E test for adapt: convergence property across adapt, sample, and env."""

import jax
import jax.numpy as jnp
import pytest

import morpion
from nrpa.adapt import adapt, adapt_replay
from nrpa.policy import weighted_sample_action
from nrpa.trajectory import rollout_with_trajectory

MAX_MOVES = 180


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=morpion.RenderMode.DISABLED)


@pytest.fixture(scope="module")
def num_lines(env):
    return env.cache.num_lines


@pytest.fixture(scope="module")
def sample_trajectory(env, num_lines):
    """Generate a single trajectory with uniform weights for testing."""
    state = env.reset()
    weights = jnp.zeros(num_lines, dtype=jnp.float32)
    return rollout_with_trajectory(
        env, jax.random.PRNGKey(42), state, weights, MAX_MOVES
    )


class TestAdaptConvergence:

    def test_convergence_property(self, env, num_lines, sample_trajectory):
        """Repeated adaptation should make the policy reproduce the trajectory."""
        weights = jnp.zeros(num_lines, dtype=jnp.float32)

        # Adapt 200 times toward the same trajectory
        for _ in range(200):
            weights = adapt(weights, sample_trajectory, alpha=1.0)

        # Now run 100 rollouts and check first 3 actions match
        state = env.reset()
        length = int(sample_trajectory.length)
        check_depth = min(3, length)
        match_count = 0

        for trial in range(100):
            key = jax.random.PRNGKey(trial)
            s = state
            matches = True
            for step in range(check_depth):
                key, action_key = jax.random.split(key)
                action = weighted_sample_action(weights, s, action_key)
                expected = sample_trajectory.actions[step]
                if int(action) != int(expected):
                    matches = False
                    break
                s, _, _ = env.step(s, action)
            if matches:
                match_count += 1

        assert match_count >= 80, (
            f"After 200 adaptations, >=80% of rollouts should match first "
            f"{check_depth} actions, but only {match_count}% did"
        )


class TestAdaptReplayConvergence:

    def test_convergence_property_replay(self, env, num_lines, sample_trajectory):
        """adapt_replay should converge the same way as adapt."""
        weights = jnp.zeros(num_lines, dtype=jnp.float32)

        # Adapt 200 times using adapt_replay
        for _ in range(200):
            weights = adapt_replay(
                weights, sample_trajectory.actions, sample_trajectory.length,
                env, alpha=1.0, max_moves=MAX_MOVES,
            )

        # Now run 100 rollouts and check first 3 actions match
        state = env.reset()
        length = int(sample_trajectory.length)
        check_depth = min(3, length)
        match_count = 0

        for trial in range(100):
            key = jax.random.PRNGKey(trial)
            s = state
            matches = True
            for step in range(check_depth):
                key, action_key = jax.random.split(key)
                action = weighted_sample_action(weights, s, action_key)
                expected = sample_trajectory.actions[step]
                if int(action) != int(expected):
                    matches = False
                    break
                s, _, _ = env.step(s, action)
            if matches:
                match_count += 1

        assert match_count >= 80, (
            f"After 200 adapt_replay adaptations, >=80% of rollouts should match first "
            f"{check_depth} actions, but only {match_count}% did"
        )
