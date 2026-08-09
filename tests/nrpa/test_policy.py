"""Tests for nrpa.policy."""

import jax
import jax.numpy as jnp
import pytest
from scipy import stats

import morpion
from morpion.action_utils import sample_random_action
from nrpa.policy import weighted_sample_action


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=morpion.RenderMode.DISABLED)


@pytest.fixture(scope="module")
def initial_state(env):
    return env.reset()


@pytest.fixture(scope="module")
def num_lines(env):
    return env.cache.num_lines


class TestWeightedSampleAction:

    def test_uniform_weights_samples_all_legal(self, env, initial_state, num_lines):
        """Zero weights should produce approximately uniform sampling over legal actions."""
        weights = jnp.zeros(num_lines, dtype=jnp.float32)
        legal_indices = jnp.where(initial_state.move_mask)[0]
        n_legal = len(legal_indices)

        n_samples = 10_000
        keys = jax.random.split(jax.random.PRNGKey(42), n_samples)
        sample_fn = jax.jit(lambda k: weighted_sample_action(weights, initial_state, k))
        actions = jax.vmap(sample_fn)(keys)

        # Every legal action should be sampled at least once
        unique_sampled = jnp.unique(actions)
        assert len(unique_sampled) == n_legal

        # Chi-squared test for uniformity
        counts = jnp.bincount(actions, length=num_lines)
        legal_counts = counts[legal_indices]
        expected = n_samples / n_legal
        chi2, p_value = stats.chisquare(legal_counts)
        assert p_value > 0.001, f"Uniformity test failed: chi2={chi2}, p={p_value}"

    def test_uniform_weights_matches_random_baseline(self, env, initial_state, num_lines):
        """Zero-weight policy should match sample_random_action with the same key."""
        weights = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(123)

        # Both should sample uniformly, but the implementation differs
        # (categorical vs cumsum). Instead verify statistical equivalence.
        n_samples = 5_000
        keys = jax.random.split(key, n_samples)

        weighted_fn = jax.jit(lambda k: weighted_sample_action(weights, initial_state, k))
        random_fn = jax.jit(lambda k: sample_random_action(initial_state, k))

        weighted_actions = jax.vmap(weighted_fn)(keys)
        random_actions = jax.vmap(random_fn)(keys)

        # Compare distributions via KS test
        _, p_value = stats.ks_2samp(
            jnp.asarray(weighted_actions, dtype=jnp.float32),
            jnp.asarray(random_actions, dtype=jnp.float32),
        )
        assert p_value > 0.01, f"Distributions differ: p={p_value}"

    def test_large_weight_deterministic(self, env, initial_state, num_lines):
        """A very large weight on one action should make it always selected."""
        weights = jnp.zeros(num_lines, dtype=jnp.float32)
        legal_indices = jnp.where(initial_state.move_mask)[0]
        target = int(legal_indices[5])  # pick an arbitrary legal action
        weights = weights.at[target].set(100.0)

        n_samples = 1_000
        keys = jax.random.split(jax.random.PRNGKey(0), n_samples)
        sample_fn = jax.jit(lambda k: weighted_sample_action(weights, initial_state, k))
        actions = jax.vmap(sample_fn)(keys)

        assert jnp.all(actions == target)

    def test_never_samples_illegal(self, env, initial_state, num_lines):
        """Illegal actions should never be sampled regardless of weights."""
        # Set high weights on illegal actions
        weights = jnp.where(initial_state.move_mask, 0.0, 100.0)

        n_samples = 10_000
        keys = jax.random.split(jax.random.PRNGKey(7), n_samples)
        sample_fn = jax.jit(lambda k: weighted_sample_action(weights, initial_state, k))
        actions = jax.vmap(sample_fn)(keys)

        # All sampled actions should be legal
        assert jnp.all(initial_state.move_mask[actions])

    def test_single_legal_action(self, env, initial_state, num_lines):
        """With only one legal action, it must always be selected."""
        legal_indices = jnp.where(initial_state.move_mask)[0]
        target = int(legal_indices[0])

        # Create mask with only one legal action
        mask = jnp.zeros_like(initial_state.move_mask, dtype=jnp.bool_)
        mask = mask.at[target].set(True)
        constrained_state = initial_state.replace(move_mask=mask)

        weights = jnp.ones(num_lines, dtype=jnp.float32) * 5.0  # arbitrary weights

        n_samples = 100
        keys = jax.random.split(jax.random.PRNGKey(0), n_samples)
        sample_fn = jax.jit(lambda k: weighted_sample_action(weights, constrained_state, k))
        actions = jax.vmap(sample_fn)(keys)

        assert jnp.all(actions == target)

    def test_relative_weights(self, env, initial_state, num_lines):
        """Action with weight 2.0 should be sampled ~e^2 ≈ 7.4x more than weight 0.0."""
        legal_indices = jnp.where(initial_state.move_mask)[0]
        # Use exactly 2 legal actions to make the ratio clean
        idx_a = int(legal_indices[0])
        idx_b = int(legal_indices[1])
        mask = jnp.zeros_like(initial_state.move_mask, dtype=jnp.bool_)
        mask = mask.at[idx_a].set(True)
        mask = mask.at[idx_b].set(True)
        constrained_state = initial_state.replace(move_mask=mask)

        weights = jnp.zeros(num_lines, dtype=jnp.float32)
        weights = weights.at[idx_a].set(2.0)  # idx_b stays at 0.0

        n_samples = 50_000
        keys = jax.random.split(jax.random.PRNGKey(99), n_samples)
        sample_fn = jax.jit(lambda k: weighted_sample_action(weights, constrained_state, k))
        actions = jax.vmap(sample_fn)(keys)

        count_a = jnp.sum(actions == idx_a)
        count_b = jnp.sum(actions == idx_b)
        ratio = float(count_a) / float(count_b)
        expected_ratio = float(jnp.exp(jnp.array(2.0)))  # e^2 ≈ 7.389
        assert abs(ratio - expected_ratio) / expected_ratio < 0.1, (
            f"Ratio {ratio:.2f} too far from expected {expected_ratio:.2f}"
        )

    def test_negative_weights(self, env, initial_state, num_lines):
        """Negative weights should reduce but not eliminate sampling probability."""
        legal_indices = jnp.where(initial_state.move_mask)[0]
        idx_a = int(legal_indices[0])
        idx_b = int(legal_indices[1])
        mask = jnp.zeros_like(initial_state.move_mask, dtype=jnp.bool_)
        mask = mask.at[idx_a].set(True)
        mask = mask.at[idx_b].set(True)
        constrained_state = initial_state.replace(move_mask=mask)

        weights = jnp.zeros(num_lines, dtype=jnp.float32)
        weights = weights.at[idx_a].set(-2.0)  # idx_b stays at 0.0

        n_samples = 10_000
        keys = jax.random.split(jax.random.PRNGKey(42), n_samples)
        sample_fn = jax.jit(lambda k: weighted_sample_action(weights, constrained_state, k))
        actions = jax.vmap(sample_fn)(keys)

        count_a = jnp.sum(actions == idx_a)
        count_b = jnp.sum(actions == idx_b)
        # idx_a should be sampled much less, but not zero
        assert count_a > 0, "Negative weight action should still be sampled sometimes"
        assert count_b > count_a, "Zero-weight action should be sampled more than negative-weight"
