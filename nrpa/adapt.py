"""NRPA policy adaptation (gradient update toward best trajectory)."""

import jax
import jax.numpy as jnp

from morpion.env.morpion_env import MorpionEnv
from nrpa.trajectory import Trajectory


def adapt(weights: jax.Array, trajectory: Trajectory, alpha: float = 1.0) -> jax.Array:
    """Adapt policy weights toward the given trajectory.

    For each step i in the trajectory:
        probs = softmax(weights[legal_actions_at_i])
        weights[a] -= alpha * probs[a]   for all legal a at step i
        weights[best_action_i] += alpha

    This is the REINFORCE-style gradient from Rosin 2011.

    Args:
        weights: (num_lines,) float32 policy weight vector.
        trajectory: The trajectory to adapt toward.
        alpha: Learning rate (default 1.0).

    Returns:
        Updated (num_lines,) float32 weight vector.
    """

    def step_fn(w: jax.Array, i: jax.Array) -> tuple[jax.Array, None]:
        action = trajectory.actions[i]
        mask = trajectory.move_masks[i]

        # Only update if this step is within the actual trajectory length
        is_valid = i < trajectory.length

        # Compute softmax probabilities over legal actions
        logits = jnp.where(mask, w, -jnp.inf)
        probs = jax.nn.softmax(logits)
        # For illegal actions, softmax gives 0 (due to -inf), so the
        # subtraction below naturally leaves their weights unchanged.

        # Gradient update: decrease all legal by their probability,
        # increase the selected action by 1
        delta = jnp.zeros_like(w)
        delta = delta - alpha * probs
        delta = delta.at[action].add(alpha)

        # Only apply if this step is valid (within trajectory length)
        w = jnp.where(is_valid, w + delta, w)
        return w, None

    max_moves = trajectory.actions.shape[0]
    indices = jnp.arange(max_moves)
    updated_weights, _ = jax.lax.scan(step_fn, weights, indices)
    return updated_weights


def adapt_replay(
    weights: jax.Array,
    actions: jax.Array,
    length: jax.Array,
    env: MorpionEnv,
    alpha: float = 1.0,
    max_moves: int = 180,
) -> jax.Array:
    """Adapt policy weights by replaying actions through the environment.

    Like adapt(), but recomputes move masks on the fly instead of requiring
    pre-recorded masks. This avoids storing the (max_moves, num_lines) mask
    array in memory.

    Args:
        weights: (num_lines,) float32 policy weight vector.
        actions: (max_moves,) int16 action sequence, padded with -1.
        length: scalar int32, number of actual moves.
        env: Morpion environment instance (for reset/step).
        alpha: Learning rate (default 1.0).
        max_moves: Trajectory buffer size (must match actions array length).

    Returns:
        Updated (num_lines,) float32 weight vector.
    """
    from morpion.types import State

    init_state = env.reset()

    def step_fn(carry, i):
        w, state = carry
        action = actions[i]
        mask = state.move_mask

        is_valid = i < length

        # Compute softmax probabilities over legal actions
        logits = jnp.where(mask, w, -jnp.inf)
        probs = jax.nn.softmax(logits)

        # Gradient update: decrease all legal by their probability,
        # increase the selected action by 1
        delta = jnp.zeros_like(w)
        delta = delta - alpha * probs
        delta = delta.at[action].add(alpha)

        # Only apply if this step is valid (within trajectory length)
        w = jnp.where(is_valid, w + delta, w)

        # Step environment forward (only if valid, else keep state)
        next_state, _, _ = env.step(state, action)
        state = jax.tree.map(
            lambda n, o: jnp.where(is_valid, n, o), next_state, state
        )

        return (w, state), None

    indices = jnp.arange(max_moves)
    (updated_weights, _), _ = jax.lax.scan(step_fn, (weights, init_state), indices)
    return updated_weights


# ---------------------------------------------------------------------------
# Collaborative adaptation functions
# ---------------------------------------------------------------------------


def trajectory_gradient(
    weights: jax.Array,
    actions: jax.Array,
    masks: jax.Array,
    length: jax.Array,
    alpha: float = 1.0,
    max_moves: int = 180,
) -> jax.Array:
    """Compute REINFORCE gradient from a trajectory with stored masks.

    Unlike adapt(), this evaluates softmax at the *initial* weights throughout
    (not sequentially updated weights) and accumulates the gradient instead of
    applying it.

    Args:
        weights: (num_lines,) float32 policy weight vector (not modified).
        actions: (max_moves,) int16 action sequence, padded with -1.
        masks: (max_moves, num_lines) bool move masks at each step.
        length: scalar int32, number of actual moves.
        alpha: Learning rate scale.
        max_moves: Trajectory buffer size.

    Returns:
        (num_lines,) float32 gradient vector.
    """
    def step_fn(grad: jax.Array, i: jax.Array) -> tuple[jax.Array, None]:
        action = actions[i]
        mask = masks[i]
        is_valid = i < length

        logits = jnp.where(mask, weights, -jnp.inf)
        probs = jax.nn.softmax(logits)

        delta = jnp.zeros_like(weights)
        delta = delta - alpha * probs
        delta = delta.at[action].add(alpha)

        grad = jnp.where(is_valid, grad + delta, grad)
        return grad, None

    indices = jnp.arange(max_moves)
    init_grad = jnp.zeros_like(weights)
    gradient, _ = jax.lax.scan(step_fn, init_grad, indices)
    return gradient


def trajectory_gradient_replay(
    weights: jax.Array,
    actions: jax.Array,
    length: jax.Array,
    env: MorpionEnv,
    alpha: float = 1.0,
    max_moves: int = 180,
) -> jax.Array:
    """Compute REINFORCE gradient by replaying a trajectory through the env.

    Like trajectory_gradient(), but recomputes move masks on the fly.
    Evaluates softmax at the *initial* weights throughout.

    Args:
        weights: (num_lines,) float32 policy weight vector (not modified).
        actions: (max_moves,) int16 action sequence, padded with -1.
        length: scalar int32, number of actual moves.
        env: Morpion environment instance (for reset/step).
        alpha: Learning rate scale.
        max_moves: Trajectory buffer size.

    Returns:
        (num_lines,) float32 gradient vector.
    """
    init_state = env.reset()

    def step_fn(carry, i):
        grad, state = carry
        action = actions[i]
        mask = state.move_mask
        is_valid = i < length

        logits = jnp.where(mask, weights, -jnp.inf)
        probs = jax.nn.softmax(logits)

        delta = jnp.zeros_like(weights)
        delta = delta - alpha * probs
        delta = delta.at[action].add(alpha)

        grad = jnp.where(is_valid, grad + delta, grad)

        # Step environment forward (only if valid, else keep state)
        next_state, _, _ = env.step(state, action)
        state = jax.tree.map(
            lambda n, o: jnp.where(is_valid, n, o), next_state, state
        )

        return (grad, state), None

    indices = jnp.arange(max_moves)
    init_grad = jnp.zeros_like(weights)
    (gradient, _), _ = jax.lax.scan(step_fn, (init_grad, init_state), indices)
    return gradient


def batch_policy_gradient(
    weights: jax.Array,
    all_grads: jax.Array,
    all_scores: jax.Array,
) -> jax.Array:
    """Apply advantage-weighted REINFORCE gradient from multiple trajectories.

    Args:
        weights: (num_lines,) float32 current policy weights.
        all_grads: (width, num_lines) float32 per-trajectory gradients.
        all_scores: (width,) float32 trajectory scores.

    Returns:
        (num_lines,) float32 updated policy weights.
    """
    advantages = all_scores - jnp.mean(all_scores)
    weighted_grad = jnp.mean(advantages[:, None] * all_grads, axis=0)
    return weights + weighted_grad


# ---------------------------------------------------------------------------
# Generalized gradient functions (gamma-interpolated)
# ---------------------------------------------------------------------------


def generalized_gradient(
    weights: jax.Array,
    actions: jax.Array,
    masks: jax.Array,
    length: jax.Array,
    alpha: float = 1.0,
    max_moves: int = 180,
    gamma: float = 1.0,
) -> jax.Array:
    """Compute gamma-interpolated gradient from a trajectory with stored masks.

    gamma=0: frozen — evaluate softmax at initial weights throughout (same as
             trajectory_gradient).
    gamma=1: sequential — update display weights after each step (same as
             adapt() minus initial weights, i.e. weights + result == adapt()).
    gamma in (0,1): partial update for interpolation.

    Args:
        weights: (num_lines,) float32 policy weight vector (not modified).
        actions: (max_moves,) int16 action sequence, padded with -1.
        masks: (max_moves, num_lines) bool move masks at each step.
        length: scalar int32, number of actual moves.
        alpha: Learning rate scale.
        max_moves: Trajectory buffer size.
        gamma: Interpolation between frozen (0) and sequential (1).

    Returns:
        (num_lines,) float32 gradient vector (total delta to add to weights).
    """
    def step_fn(carry, i):
        w_display, total_delta = carry
        action = actions[i]
        mask = masks[i]
        is_valid = i < length

        logits = jnp.where(mask, w_display, -jnp.inf)
        probs = jax.nn.softmax(logits)

        delta = jnp.zeros_like(weights)
        delta = delta - alpha * probs
        delta = delta.at[action].add(alpha)

        total_delta = jnp.where(is_valid, total_delta + delta, total_delta)
        w_display = jnp.where(is_valid, w_display + gamma * delta, w_display)

        return (w_display, total_delta), None

    indices = jnp.arange(max_moves)
    init_carry = (weights, jnp.zeros_like(weights))
    (_, total_delta), _ = jax.lax.scan(step_fn, init_carry, indices)
    return total_delta


def generalized_gradient_replay(
    weights: jax.Array,
    actions: jax.Array,
    length: jax.Array,
    env: MorpionEnv,
    alpha: float = 1.0,
    max_moves: int = 180,
    gamma: float = 1.0,
) -> jax.Array:
    """Compute gamma-interpolated gradient by replaying through the env.

    Same logic as generalized_gradient but reconstructs masks on the fly.

    Args:
        weights: (num_lines,) float32 policy weight vector (not modified).
        actions: (max_moves,) int16 action sequence, padded with -1.
        length: scalar int32, number of actual moves.
        env: Morpion environment instance (for reset/step).
        alpha: Learning rate scale.
        max_moves: Trajectory buffer size.
        gamma: Interpolation between frozen (0) and sequential (1).

    Returns:
        (num_lines,) float32 gradient vector (total delta to add to weights).
    """
    init_state = env.reset()

    def step_fn(carry, i):
        w_display, total_delta, state = carry
        action = actions[i]
        mask = state.move_mask
        is_valid = i < length

        logits = jnp.where(mask, w_display, -jnp.inf)
        probs = jax.nn.softmax(logits)

        delta = jnp.zeros_like(weights)
        delta = delta - alpha * probs
        delta = delta.at[action].add(alpha)

        total_delta = jnp.where(is_valid, total_delta + delta, total_delta)
        w_display = jnp.where(is_valid, w_display + gamma * delta, w_display)

        # Step environment forward (only if valid, else keep state)
        next_state, _, _ = env.step(state, action)
        state = jax.tree.map(
            lambda n, o: jnp.where(is_valid, n, o), next_state, state
        )

        return (w_display, total_delta, state), None

    indices = jnp.arange(max_moves)
    init_carry = (weights, jnp.zeros_like(weights), init_state)
    (_, total_delta, _), _ = jax.lax.scan(step_fn, init_carry, indices)
    return total_delta


def softmax_policy_gradient(
    weights: jax.Array,
    all_grads: jax.Array,
    all_scores: jax.Array,
    beta: float = 1.0,
) -> jax.Array:
    """Apply softmax-weighted gradient from multiple trajectories.

    Args:
        weights: (num_lines,) float32 current policy weights.
        all_grads: (width, num_lines) float32 per-trajectory gradients.
        all_scores: (width,) float32 trajectory scores.
        beta: Temperature for softmax weighting. Higher → sharper.

    Returns:
        (num_lines,) float32 updated policy weights.
    """
    score_weights = jax.nn.softmax(all_scores * beta)
    weighted_grad = jnp.einsum("w,wl->l", score_weights, all_grads)
    return weights + weighted_grad
