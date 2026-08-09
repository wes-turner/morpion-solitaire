"""Tests for rollout_with_gradient — fused rollout+gradient function."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import morpion
from morpion.rendering import RenderMode

from nrpa.adapt import generalized_gradient_replay
from nrpa.trajectory import rollout_with_gradient, rollout_without_masks


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=RenderMode.DISABLED)


@pytest.fixture(scope="module")
def num_lines(env):
    return env.cache.num_lines


MAX_MOVES = 180
ALPHA = 1.0


class TestRolloutWithGradient:

    def test_actions_match_unfused(self, env, num_lines):
        """Same seed produces same actions as rollout_without_masks."""
        weights = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        state = env.reset()

        traj = rollout_without_masks(env, key, state, weights, MAX_MOVES)
        actions_f, length_f, score_f, _ = rollout_with_gradient(
            env, key, state, weights, MAX_MOVES, ALPHA, gamma=0.0,
        )

        assert int(length_f) == int(traj.length)
        assert float(score_f) == float(traj.score)
        np.testing.assert_array_equal(
            np.array(actions_f[:int(length_f)]),
            np.array(traj.actions[:int(traj.length)]),
        )

    def test_gradient_matches_replay(self, env, num_lines):
        """Fused gradient matches generalized_gradient_replay."""
        weights = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        state = env.reset()

        for gamma in [0.0, 0.5, 1.0]:
            actions_f, length_f, _, grad_f = rollout_with_gradient(
                env, key, state, weights, MAX_MOVES, ALPHA, gamma=gamma,
            )

            grad_replay = generalized_gradient_replay(
                weights, actions_f, length_f, env,
                alpha=ALPHA, max_moves=MAX_MOVES, gamma=gamma,
            )

            np.testing.assert_allclose(
                np.array(grad_f), np.array(grad_replay),
                rtol=1e-5, atol=1e-6,
                err_msg=f"Gradient mismatch at gamma={gamma}",
            )

    def test_jit_compatible(self, env, num_lines):
        """JIT compiles without error."""
        weights = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        state = env.reset()

        jit_fn = jax.jit(
            lambda k, s, w: rollout_with_gradient(
                env, k, s, w, MAX_MOVES, ALPHA, 0.5
            )
        )
        actions, length, score, grad = jit_fn(key, state, weights)
        assert int(length) > 0
        assert grad.shape == (num_lines,)

    def test_vmap_compatible(self, env, num_lines):
        """Works under jax.vmap."""
        weights = jnp.zeros(num_lines, dtype=jnp.float32)
        keys = jax.random.split(jax.random.PRNGKey(42), 4)

        def single_rollout(key):
            state = env.reset()
            return rollout_with_gradient(
                env, key, state, weights, MAX_MOVES, ALPHA, 0.5
            )

        batched = jax.vmap(single_rollout)
        all_actions, all_lengths, all_scores, all_grads = batched(keys)

        assert all_actions.shape == (4, MAX_MOVES)
        assert all_lengths.shape == (4,)
        assert all_grads.shape == (4, num_lines)
