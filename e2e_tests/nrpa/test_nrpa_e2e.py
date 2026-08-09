"""E2E tests for NRPA search: statistical comparisons across multiple full runs.

Uses the serial oracle implementation preserved for testing, and
the new build_search recursive builder.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import morpion
from e2e_tests.nrpa.serial_oracle import SerialNRPAConfig, NRPAPolicy, nrpa_serial
from nrpa.search import build_search


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=morpion.RenderMode.DISABLED)


@pytest.fixture(scope="module")
def num_lines(env):
    return env.cache.num_lines


class TestNRPAStatistical:

    def test_level_one_beats_random(self, env, num_lines):
        """Level 1 with N=20 should beat the mean of 20 random rollouts."""
        config = SerialNRPAConfig(level=1, n_iterations=20, board_size=23)
        n_runs = 10

        nrpa_scores = []
        random_scores = []

        for seed in range(n_runs):
            # NRPA L=1, N=20
            policy = NRPAPolicy.uniform(num_lines)
            key = jax.random.PRNGKey(seed * 1000)
            result = nrpa_serial(1, policy, config, env, key)
            nrpa_scores.append(result.score)

            # 20 random rollouts, take best
            best_random = 0
            key = jax.random.PRNGKey(seed * 1000 + 500)
            for _ in range(20):
                key, subkey = jax.random.split(key)
                random_policy = NRPAPolicy.uniform(num_lines)
                random_result = nrpa_serial(0, random_policy, config, env, subkey)
                best_random = max(best_random, random_result.score)
            random_scores.append(best_random)

        nrpa_mean = np.mean(nrpa_scores)
        random_mean = np.mean(random_scores)
        assert nrpa_mean > random_mean, (
            f"NRPA L=1 mean ({nrpa_mean:.1f}) should beat random mean ({random_mean:.1f})"
        )

    def test_level_two_beats_level_one(self, env, num_lines):
        """Level 2 should find better scores than level 1 on average."""
        n_runs = 10

        l1_scores = []
        l2_scores = []

        for seed in range(n_runs):
            key = jax.random.PRNGKey(seed * 100)

            # Level 1, N=5
            config1 = SerialNRPAConfig(level=1, n_iterations=5, board_size=23)
            policy = NRPAPolicy.uniform(num_lines)
            key, subkey = jax.random.split(key)
            r1 = nrpa_serial(1, policy, config1, env, subkey)
            l1_scores.append(r1.score)

            # Level 2, N=5
            config2 = SerialNRPAConfig(level=2, n_iterations=5, board_size=23)
            policy = NRPAPolicy.uniform(num_lines)
            key, subkey = jax.random.split(key)
            r2 = nrpa_serial(2, policy, config2, env, subkey)
            l2_scores.append(r2.score)

        l1_mean = np.mean(l1_scores)
        l2_mean = np.mean(l2_scores)
        assert l2_mean > l1_mean, (
            f"Level 2 mean ({l2_mean:.1f}) should beat level 1 mean ({l1_mean:.1f})"
        )

    def test_higher_n_improves_score(self, env, num_lines):
        """Level 1 with N=50 should beat N=5 on average."""
        n_runs = 10

        low_n_scores = []
        high_n_scores = []

        for seed in range(n_runs):
            key = jax.random.PRNGKey(seed * 200)

            config_low = SerialNRPAConfig(level=1, n_iterations=5, board_size=23)
            policy = NRPAPolicy.uniform(num_lines)
            key, subkey = jax.random.split(key)
            r_low = nrpa_serial(1, policy, config_low, env, subkey)
            low_n_scores.append(r_low.score)

            config_high = SerialNRPAConfig(level=1, n_iterations=50, board_size=23)
            policy = NRPAPolicy.uniform(num_lines)
            key, subkey = jax.random.split(key)
            r_high = nrpa_serial(1, policy, config_high, env, subkey)
            high_n_scores.append(r_high.score)

        low_mean = np.mean(low_n_scores)
        high_mean = np.mean(high_n_scores)
        assert high_mean > low_mean, (
            f"N=50 mean ({high_mean:.1f}) should beat N=5 mean ({low_mean:.1f})"
        )


class TestCarryMoveMasksE2E:
    """Verify carry_move_masks=True produces equivalent results."""

    def test_carry_masks_level_one(self, env, num_lines):
        """carry_move_masks=True and False should produce same score for same seed."""
        seed = 42
        n_iterations = 10

        config_default = SerialNRPAConfig(
            level=1, n_iterations=n_iterations, board_size=23,
            carry_move_masks=False,
        )
        policy = NRPAPolicy.uniform(num_lines)
        result_default = nrpa_serial(
            1, policy, config_default, env, jax.random.PRNGKey(seed)
        )

        config_carry = SerialNRPAConfig(
            level=1, n_iterations=n_iterations, board_size=23,
            carry_move_masks=True,
        )
        policy = NRPAPolicy.uniform(num_lines)
        result_carry = nrpa_serial(
            1, policy, config_carry, env, jax.random.PRNGKey(seed)
        )

        assert result_default.score == result_carry.score, (
            f"Default score {result_default.score} != carry score {result_carry.score}"
        )
