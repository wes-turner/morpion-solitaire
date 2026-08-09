"""Tests for nrpa.adapt — pure unit tests with synthetic trajectories."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from morpion.types import State
from nrpa.adapt import (
    adapt, adapt_replay,
    batch_policy_gradient,
    generalized_gradient, generalized_gradient_replay,
    softmax_policy_gradient,
    trajectory_gradient, trajectory_gradient_replay,
)
from nrpa.trajectory import Trajectory

NUM_LINES = 10


def make_trajectory(
    actions: list[int],
    legal_sets: list[set[int]],
    num_lines: int = NUM_LINES,
    max_moves: int | None = None,
) -> Trajectory:
    """Build a synthetic Trajectory from action indices and legal action sets.

    If max_moves > len(actions), the trajectory is padded (simulates games
    ending before the buffer is full).
    """
    length = len(actions)
    if max_moves is None:
        max_moves = length
    action_arr = jnp.full((max_moves,), -1, dtype=jnp.int16)
    mask_arr = jnp.zeros((max_moves, num_lines), dtype=jnp.bool_)
    for i, (a, legal) in enumerate(zip(actions, legal_sets)):
        action_arr = action_arr.at[i].set(a)
        for l in legal:
            mask_arr = mask_arr.at[i, l].set(True)
    return Trajectory(
        actions=action_arr,
        move_masks=mask_arr,
        length=jnp.array(length, dtype=jnp.int32),
        score=jnp.array(float(length), dtype=jnp.float32),
    )


class TestAdapt:

    def test_per_step_delta_positive_for_selected(self):
        """Selected action's weight should increase after adapting a 1-step trajectory."""
        action = 3
        legal = {1, 2, 3, 4, 5}
        traj = make_trajectory([action], [legal])

        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        updated = adapt(weights, traj, alpha=1.0)

        assert float(updated[action]) > 0.0, (
            "Selected action's weight should increase"
        )

    def test_other_legal_weights_decrease(self):
        """Legal-but-unselected actions should have decreased weights."""
        traj = make_trajectory(
            actions=[2, 5, 1],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}],
        )
        selected = {2, 5, 1}

        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        updated = adapt(weights, traj, alpha=1.0)

        # Actions that were legal at some step but never selected
        ever_legal = np.zeros(NUM_LINES, dtype=bool)
        for legal in [{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}]:
            for a in legal:
                ever_legal[a] = True

        for a in range(NUM_LINES):
            if ever_legal[a] and a not in selected:
                assert float(updated[a]) < float(weights[a]), (
                    f"Weight for legal-but-unselected action {a} should decrease"
                )

    def test_illegal_action_weights_unchanged(self):
        """Actions that are never legal at any step should have unchanged weights."""
        traj = make_trajectory(
            actions=[0, 1],
            legal_sets=[{0, 1, 2}, {1, 3}],
        )

        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        updated = adapt(weights, traj, alpha=1.0)

        # Actions 4-9 are never legal
        never_legal = [4, 5, 6, 7, 8, 9]
        assert jnp.allclose(
            updated[jnp.array(never_legal)], weights[jnp.array(never_legal)]
        ), "Weights of never-legal actions should be unchanged"

    def test_alpha_zero_no_change(self):
        """alpha=0 should produce no weight changes."""
        traj = make_trajectory(
            actions=[2, 5],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}],
        )
        weights = jnp.ones(NUM_LINES, dtype=jnp.float32) * 0.5
        updated = adapt(weights, traj, alpha=0.0)
        assert jnp.allclose(updated, weights), "alpha=0 should produce no change"

    def test_weight_delta_conservation(self):
        """Starting from zeros, sum of adapted weights should be ~0.

        Each step's delta sums to ~0 (selected gets +alpha, legal actions
        lose sum(probs)*alpha = alpha). Starting from zeros, the total
        sum should remain ~0.
        """
        traj = make_trajectory(
            actions=[2, 5, 1],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}],
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        updated = adapt(weights, traj, alpha=1.0)
        assert abs(float(jnp.sum(updated))) < 1e-4, (
            f"Sum of weights should be ~0, got {float(jnp.sum(updated))}"
        )

    def test_adapt_different_alpha(self):
        """alpha=2.0 should produce larger weight changes than alpha=1.0."""
        traj = make_trajectory(
            actions=[2, 5, 1],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}],
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        updated_a1 = adapt(weights, traj, alpha=1.0)
        updated_a2 = adapt(weights, traj, alpha=2.0)

        delta_a1 = jnp.sum(jnp.abs(updated_a1 - weights))
        delta_a2 = jnp.sum(jnp.abs(updated_a2 - weights))
        assert float(delta_a2) > float(delta_a1), (
            "alpha=2.0 should produce larger weight changes than alpha=1.0"
        )

    def test_single_step_trajectory(self):
        """Adapt on a 1-move trajectory should increase the selected action's weight."""
        action = 0
        legal = {0, 1, 2, 3, 4}
        traj = make_trajectory([action], [legal])

        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        updated = adapt(weights, traj, alpha=1.0)

        assert float(updated[action]) > 0.0

    def test_adapt_is_jit_compilable(self):
        """JIT-compiled adapt should match eager execution."""
        traj = make_trajectory(
            actions=[2, 5, 1],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}],
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        adapted_eager = adapt(weights, traj, alpha=1.0)
        adapted_jit = jax.jit(lambda w, t: adapt(w, t, alpha=1.0))(weights, traj)

        assert jnp.allclose(adapted_eager, adapted_jit, atol=1e-5), (
            "JIT-compiled adapt should match eager execution"
        )

    def test_padding_ignored(self):
        """Padding slots beyond trajectory.length should not affect the result."""
        actions = [2, 5, 1]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}]

        traj_no_pad = make_trajectory(actions, legal_sets, max_moves=3)
        traj_padded = make_trajectory(actions, legal_sets, max_moves=6)

        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        result_no_pad = adapt(weights, traj_no_pad, alpha=1.0)
        result_padded = adapt(weights, traj_padded, alpha=1.0)

        assert jnp.allclose(result_no_pad, result_padded, atol=1e-6), (
            "Padded trajectory should produce identical results"
        )
        assert not jnp.any(jnp.isnan(result_padded)), (
            "Padded trajectory should not produce NaN"
        )

    def test_empty_trajectory(self):
        """A length-0 trajectory should leave weights unchanged."""
        traj = make_trajectory([], [], max_moves=3)
        weights = jnp.ones(NUM_LINES, dtype=jnp.float32) * 0.5
        updated = adapt(weights, traj, alpha=1.0)
        assert jnp.allclose(updated, weights), (
            "Empty trajectory should leave weights unchanged"
        )

    def test_forced_move_no_weight_change(self):
        """When every step has exactly one legal action, weights should not change.

        With only one legal action, softmax gives prob=1.0, so delta =
        -alpha*1.0 + alpha*1.0 = 0 for the sole legal action.
        """
        traj = make_trajectory(
            actions=[3, 7, 1],
            legal_sets=[{3}, {7}, {1}],
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        updated = adapt(weights, traj, alpha=1.0)
        assert jnp.allclose(updated, weights, atol=1e-6), (
            "Forced moves should produce no weight change"
        )

    def test_nonzero_initial_weights(self):
        """Adapting from non-zero weights should still increase selected actions."""
        traj = make_trajectory(
            actions=[2, 5],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}],
        )

        # First adaptation from zeros
        w0 = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        w1 = adapt(w0, traj, alpha=1.0)

        # Second adaptation from w1
        w2 = adapt(w1, traj, alpha=1.0)

        # Selected actions should increase relative to w1
        for action in [2, 5]:
            assert float(w2[action]) > float(w1[action]), (
                f"Selected action {action} should increase from w1 to w2"
            )


def _make_state(move_mask: jax.Array) -> State:
    """Create a minimal State with the given move_mask, dummy values elsewhere."""
    return State(
        points=jnp.zeros(1, dtype=jnp.uint8),
        occupancy=jnp.zeros(1, dtype=jnp.uint8),
        blocked=jnp.zeros(1, dtype=jnp.bool_),
        move_mask=move_mask,
        move_count=jnp.zeros((), dtype=jnp.uint8),
        done=jnp.bool_(False),
    )


class _MockEnv:
    """Mock Morpion env that serves pre-recorded move masks from a trajectory.

    reset() returns a state with the initial move_mask.
    step(state, action) advances an internal counter and returns the next mask.

    Since adapt_replay uses jax.lax.scan (not while_loop), all max_moves steps
    are iterated. Steps beyond the trajectory length are guarded by is_valid,
    so the returned state just needs valid shapes.
    """

    def __init__(self, trajectory: Trajectory):
        self._masks = trajectory.move_masks  # (max_moves, num_lines)
        self._num_lines = self._masks.shape[1]

    def reset(self) -> State:
        return _make_state(self._masks[0])

    def step(self, state: State, action: jax.Array):
        # Advance: next mask is at move_count + 1
        next_idx = state.move_count + 1
        # Clamp to avoid OOB (padding steps will be guarded by is_valid)
        safe_idx = jnp.minimum(next_idx, self._masks.shape[0] - 1)
        next_mask = self._masks[safe_idx]
        next_state = State(
            points=state.points,
            occupancy=state.occupancy,
            blocked=state.blocked,
            move_mask=next_mask,
            move_count=next_idx.astype(jnp.uint8),
            done=jnp.bool_(False),
        )
        reward = jnp.array(1.0, dtype=jnp.float32)
        done = jnp.bool_(False)
        return next_state, reward, done


class TestAdaptReplay:

    def test_adapt_replay_matches_adapt(self):
        """adapt_replay should produce identical weights to adapt
        when the mock env replays the same masks."""
        actions = [2, 5, 1]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}]
        traj = make_trajectory(actions, legal_sets, max_moves=6)

        mock_env = _MockEnv(traj)
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        expected = adapt(weights, traj, alpha=1.0)
        actual = adapt_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=6,
        )

        assert jnp.allclose(expected, actual, atol=1e-5), (
            f"adapt_replay should match adapt. "
            f"Max diff: {float(jnp.max(jnp.abs(expected - actual)))}"
        )

    def test_adapt_replay_is_jit_compilable(self):
        """adapt_replay should produce same results under jax.jit."""
        actions = [2, 5, 1]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}]
        traj = make_trajectory(actions, legal_sets, max_moves=6)

        mock_env = _MockEnv(traj)
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        eager = adapt_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=6,
        )
        jitted = jax.jit(
            lambda w, a, l: adapt_replay(w, a, l, mock_env, alpha=1.0, max_moves=6)
        )(weights, traj.actions, traj.length)

        assert jnp.allclose(eager, jitted, atol=1e-5), (
            "JIT-compiled adapt_replay should match eager execution"
        )

    def test_adapt_replay_empty_trajectory(self):
        """Length-0 trajectory should leave weights unchanged."""
        traj = make_trajectory([], [], max_moves=3)
        mock_env = _MockEnv(traj)

        weights = jnp.ones(NUM_LINES, dtype=jnp.float32) * 0.5
        updated = adapt_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=3,
        )
        assert jnp.allclose(updated, weights), (
            "Empty trajectory should leave weights unchanged"
        )

    def test_adapt_replay_padding_ignored(self):
        """Result should be the same regardless of max_moves padding."""
        actions = [2, 5, 1]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}]
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        traj_no_pad = make_trajectory(actions, legal_sets, max_moves=3)
        mock_env_no_pad = _MockEnv(traj_no_pad)
        result_no_pad = adapt_replay(
            weights, traj_no_pad.actions, traj_no_pad.length,
            mock_env_no_pad, alpha=1.0, max_moves=3,
        )

        traj_padded = make_trajectory(actions, legal_sets, max_moves=6)
        mock_env_padded = _MockEnv(traj_padded)
        result_padded = adapt_replay(
            weights, traj_padded.actions, traj_padded.length,
            mock_env_padded, alpha=1.0, max_moves=6,
        )

        assert jnp.allclose(result_no_pad, result_padded, atol=1e-5), (
            "Padded trajectory should produce identical results"
        )


class TestGeneralizedGradient:

    def test_gamma1_matches_adapt(self):
        """gamma=1.0 should produce same result as adapt() minus initial weights."""
        traj = make_trajectory(
            actions=[2, 5, 1],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}],
            max_moves=4,
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        adapted = adapt(weights, traj, alpha=1.0)
        grad = generalized_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4, gamma=1.0,
        )
        assert jnp.allclose(adapted, weights + grad, atol=1e-5), (
            f"gamma=1 gradient should match adapt() delta. "
            f"Max diff: {float(jnp.max(jnp.abs(adapted - (weights + grad))))}"
        )

    def test_gamma0_matches_trajectory_gradient(self):
        """gamma=0.0 should produce same result as trajectory_gradient()."""
        traj = make_trajectory(
            actions=[2, 5, 1],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}],
            max_moves=4,
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        expected = trajectory_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4,
        )
        actual = generalized_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4, gamma=0.0,
        )
        assert jnp.allclose(expected, actual, atol=1e-5), (
            f"gamma=0 should match trajectory_gradient(). "
            f"Max diff: {float(jnp.max(jnp.abs(expected - actual)))}"
        )

    def test_gamma_interpolates(self):
        """gamma=0.5 should produce results between gamma=0 and gamma=1."""
        traj = make_trajectory(
            actions=[2, 5, 1],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}],
            max_moves=4,
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        g0 = generalized_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4, gamma=0.0,
        )
        g05 = generalized_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4, gamma=0.5,
        )
        g1 = generalized_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4, gamma=1.0,
        )
        # g0 != g1 for multi-step
        assert not jnp.allclose(g0, g1, atol=1e-5)
        # g0.5 should differ from both
        assert not jnp.allclose(g05, g0, atol=1e-5)
        assert not jnp.allclose(g05, g1, atol=1e-5)

    def test_empty_trajectory_zero_gradient(self):
        """Empty trajectory -> zero gradient."""
        traj = make_trajectory([], [], max_moves=3)
        weights = jnp.ones(NUM_LINES, dtype=jnp.float32) * 0.5
        grad = generalized_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=3, gamma=1.0,
        )
        assert jnp.allclose(grad, jnp.zeros_like(grad))

    def test_jit_compatible(self):
        """generalized_gradient works under jax.jit."""
        traj = make_trajectory(
            actions=[2, 5], legal_sets=[{0, 1, 2, 3}, {4, 5, 6}], max_moves=4,
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        eager = generalized_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4, gamma=0.5,
        )
        jitted = jax.jit(
            lambda w, a, m, l: generalized_gradient(
                w, a, m, l, alpha=1.0, max_moves=4, gamma=0.5
            )
        )(weights, traj.actions, traj.move_masks, traj.length)
        assert jnp.allclose(eager, jitted, atol=1e-5)


class TestGeneralizedGradientReplay:

    def test_matches_stored_mask_variant(self):
        """Replay variant should match stored-mask variant."""
        actions = [2, 5, 1]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}]
        traj = make_trajectory(actions, legal_sets, max_moves=6)
        mock_env = _MockEnv(traj)
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        expected = generalized_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=6, gamma=0.7,
        )
        actual = generalized_gradient_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=6, gamma=0.7,
        )
        assert jnp.allclose(expected, actual, atol=1e-5), (
            f"Replay should match stored-mask variant. "
            f"Max diff: {float(jnp.max(jnp.abs(expected - actual)))}"
        )

    def test_gamma1_matches_adapt_replay(self):
        """gamma=1 replay should match adapt_replay() minus initial weights."""
        actions = [2, 5, 1]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}]
        traj = make_trajectory(actions, legal_sets, max_moves=6)
        mock_env = _MockEnv(traj)
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        adapted = adapt_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=6,
        )
        grad = generalized_gradient_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=6, gamma=1.0,
        )
        assert jnp.allclose(adapted, weights + grad, atol=1e-5), (
            f"gamma=1 replay should match adapt_replay(). "
            f"Max diff: {float(jnp.max(jnp.abs(adapted - (weights + grad))))}"
        )

    def test_gamma0_matches_trajectory_gradient_replay(self):
        """gamma=0 replay should match trajectory_gradient_replay()."""
        actions = [2, 5, 1]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}]
        traj = make_trajectory(actions, legal_sets, max_moves=6)
        mock_env = _MockEnv(traj)
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        expected = trajectory_gradient_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=6,
        )
        actual = generalized_gradient_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=6, gamma=0.0,
        )
        assert jnp.allclose(expected, actual, atol=1e-5), (
            f"gamma=0 replay should match trajectory_gradient_replay(). "
            f"Max diff: {float(jnp.max(jnp.abs(expected - actual)))}"
        )

    def test_jit_compatible(self):
        """generalized_gradient_replay works under jax.jit."""
        actions = [2, 5]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}]
        traj = make_trajectory(actions, legal_sets, max_moves=4)
        mock_env = _MockEnv(traj)
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        eager = generalized_gradient_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=4, gamma=0.5,
        )
        jitted = jax.jit(
            lambda w, a, l: generalized_gradient_replay(
                w, a, l, mock_env, alpha=1.0, max_moves=4, gamma=0.5
            )
        )(weights, traj.actions, traj.length)
        assert jnp.allclose(eager, jitted, atol=1e-5)


class TestSoftmaxPolicyGradient:

    def test_uniform_scores_equal_weighting(self):
        """Equal scores → uniform softmax weights → simple average of gradients."""
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        grad_a = jnp.ones(NUM_LINES, dtype=jnp.float32)
        grad_b = -jnp.ones(NUM_LINES, dtype=jnp.float32)
        all_grads = jnp.stack([grad_a, grad_b])
        all_scores = jnp.array([5.0, 5.0])

        result = softmax_policy_gradient(weights, all_grads, all_scores, beta=1.0)
        # Uniform weights → average gradient = 0
        assert jnp.allclose(result, weights, atol=1e-5)

    def test_dominant_score(self):
        """Very high score on one trajectory → result near that gradient."""
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        grad_a = jnp.ones(NUM_LINES, dtype=jnp.float32) * 2.0
        grad_b = -jnp.ones(NUM_LINES, dtype=jnp.float32) * 2.0
        all_grads = jnp.stack([grad_a, grad_b])
        all_scores = jnp.array([100.0, 1.0])

        result = softmax_policy_gradient(weights, all_grads, all_scores, beta=1.0)
        # Should be close to weights + grad_a (= 2.0)
        assert float(jnp.mean(result)) > 1.5

    def test_beta_sensitivity(self):
        """Higher beta makes selection sharper."""
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        grad_a = jnp.ones(NUM_LINES, dtype=jnp.float32) * 2.0
        grad_b = -jnp.ones(NUM_LINES, dtype=jnp.float32) * 2.0
        all_grads = jnp.stack([grad_a, grad_b])
        all_scores = jnp.array([2.0, 1.0])

        result_low = softmax_policy_gradient(
            weights, all_grads, all_scores, beta=0.1
        )
        result_high = softmax_policy_gradient(
            weights, all_grads, all_scores, beta=10.0
        )
        # Higher beta → closer to grad_a (score=2)
        assert float(jnp.mean(result_high)) > float(jnp.mean(result_low))

    def test_all_positive_weights(self):
        """Works with non-zero initial weights."""
        weights = jnp.ones(NUM_LINES, dtype=jnp.float32) * 3.0
        all_grads = jnp.ones((2, NUM_LINES), dtype=jnp.float32)
        all_scores = jnp.array([1.0, 1.0])

        result = softmax_policy_gradient(weights, all_grads, all_scores, beta=1.0)
        # weights + average of identical grads = 3 + 1 = 4
        assert jnp.allclose(result, jnp.ones(NUM_LINES) * 4.0, atol=1e-5)

    def test_single_trajectory(self):
        """Single trajectory → result = weights + that gradient."""
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        all_grads = jnp.ones((1, NUM_LINES), dtype=jnp.float32) * 5.0
        all_scores = jnp.array([10.0])

        result = softmax_policy_gradient(weights, all_grads, all_scores, beta=1.0)
        assert jnp.allclose(result, jnp.ones(NUM_LINES) * 5.0, atol=1e-5)

    def test_jit_compatible(self):
        """softmax_policy_gradient works under jax.jit."""
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        all_grads = jnp.ones((3, NUM_LINES), dtype=jnp.float32)
        all_scores = jnp.array([1.0, 2.0, 3.0])

        eager = softmax_policy_gradient(weights, all_grads, all_scores, beta=1.0)
        jitted = jax.jit(
            lambda w, g, s: softmax_policy_gradient(w, g, s, beta=1.0)
        )(weights, all_grads, all_scores)
        assert jnp.allclose(eager, jitted, atol=1e-5)


class TestTrajectoryGradient:

    def test_correct_shape(self):
        """Output has same shape as weights."""
        traj = make_trajectory(
            actions=[2, 5], legal_sets=[{0, 1, 2, 3}, {4, 5, 6}], max_moves=4,
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        grad = trajectory_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4,
        )
        assert grad.shape == weights.shape

    def test_matches_adapt_single_step(self):
        """For a 1-step trajectory, trajectory_gradient matches adapt output.

        With only one step, there's no sequential update, so the gradient at
        initial weights exactly equals adapt's delta.
        """
        traj = make_trajectory(
            actions=[2],
            legal_sets=[{0, 1, 2, 3}],
            max_moves=2,
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        adapted = adapt(weights, traj, alpha=1.0)
        grad = trajectory_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=2,
        )

        assert jnp.allclose(adapted, weights + grad, atol=1e-5)

    def test_differs_from_adapt_multi_step(self):
        """For multi-step trajectories, trajectory_gradient differs from adapt.

        adapt() sequentially updates weights between steps, so softmax changes.
        trajectory_gradient() evaluates all steps at initial weights.
        """
        traj = make_trajectory(
            actions=[2, 5, 1],
            legal_sets=[{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}],
            max_moves=4,
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        adapted = adapt(weights, traj, alpha=1.0)
        grad = trajectory_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4,
        )

        # They should be similar but not identical for multi-step
        # (step 0 is identical; subsequent steps diverge)
        assert not jnp.allclose(adapted, weights + grad, atol=1e-5)

    def test_empty_trajectory_zero_gradient(self):
        """Empty trajectory → zero gradient."""
        traj = make_trajectory([], [], max_moves=3)
        weights = jnp.ones(NUM_LINES, dtype=jnp.float32) * 0.5
        grad = trajectory_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=3,
        )
        assert jnp.allclose(grad, jnp.zeros_like(grad))

    def test_jit_compatible(self):
        """trajectory_gradient works under jax.jit."""
        traj = make_trajectory(
            actions=[2, 5], legal_sets=[{0, 1, 2, 3}, {4, 5, 6}], max_moves=4,
        )
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        eager = trajectory_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=4,
        )
        jitted = jax.jit(
            lambda w, a, m, l: trajectory_gradient(w, a, m, l, alpha=1.0, max_moves=4)
        )(weights, traj.actions, traj.move_masks, traj.length)
        assert jnp.allclose(eager, jitted, atol=1e-5)


class TestTrajectoryGradientReplay:

    def test_matches_trajectory_gradient(self):
        """trajectory_gradient_replay should match trajectory_gradient."""
        actions = [2, 5, 1]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}, {0, 1, 7}]
        traj = make_trajectory(actions, legal_sets, max_moves=6)
        mock_env = _MockEnv(traj)
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        expected = trajectory_gradient(
            weights, traj.actions, traj.move_masks, traj.length,
            alpha=1.0, max_moves=6,
        )
        actual = trajectory_gradient_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=6,
        )
        assert jnp.allclose(expected, actual, atol=1e-5), (
            f"Max diff: {float(jnp.max(jnp.abs(expected - actual)))}"
        )

    def test_jit_compatible(self):
        """trajectory_gradient_replay works under jax.jit."""
        actions = [2, 5]
        legal_sets = [{0, 1, 2, 3}, {4, 5, 6}]
        traj = make_trajectory(actions, legal_sets, max_moves=4)
        mock_env = _MockEnv(traj)
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)

        eager = trajectory_gradient_replay(
            weights, traj.actions, traj.length,
            mock_env, alpha=1.0, max_moves=4,
        )
        jitted = jax.jit(
            lambda w, a, l: trajectory_gradient_replay(
                w, a, l, mock_env, alpha=1.0, max_moves=4
            )
        )(weights, traj.actions, traj.length)
        assert jnp.allclose(eager, jitted, atol=1e-5)


class TestBatchPolicyGradient:

    def test_equal_scores_no_change(self):
        """Equal scores → zero advantages → no weight change."""
        weights = jnp.ones(NUM_LINES, dtype=jnp.float32)
        all_grads = jnp.ones((3, NUM_LINES), dtype=jnp.float32) * 0.5
        all_scores = jnp.array([10.0, 10.0, 10.0])

        result = batch_policy_gradient(weights, all_grads, all_scores)
        assert jnp.allclose(result, weights, atol=1e-6)

    def test_advantage_weighting_direction(self):
        """Higher-scoring trajectories should push weights toward their gradient."""
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        # Gradient pointing in +x direction for traj 0, -x for traj 1
        grad_a = jnp.ones(NUM_LINES, dtype=jnp.float32)
        grad_b = -jnp.ones(NUM_LINES, dtype=jnp.float32)
        all_grads = jnp.stack([grad_a, grad_b])
        all_scores = jnp.array([10.0, 5.0])

        result = batch_policy_gradient(weights, all_grads, all_scores)
        # traj 0 has positive advantage, traj 1 negative
        # So result should be positive (in direction of grad_a)
        assert float(jnp.mean(result)) > 0

    def test_jit_compatible(self):
        """batch_policy_gradient works under jax.jit."""
        weights = jnp.zeros(NUM_LINES, dtype=jnp.float32)
        all_grads = jnp.ones((3, NUM_LINES), dtype=jnp.float32)
        all_scores = jnp.array([1.0, 2.0, 3.0])

        eager = batch_policy_gradient(weights, all_grads, all_scores)
        jitted = jax.jit(batch_policy_gradient)(weights, all_grads, all_scores)
        assert jnp.allclose(eager, jitted, atol=1e-5)
