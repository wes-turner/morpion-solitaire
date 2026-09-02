"""Trajectory recording for NRPA rollouts."""

import dataclasses
from typing import Tuple

import jax
import jax.numpy as jnp

from morpion.env.morpion_env import MorpionEnv
from morpion.types import LINE_ID_DTYPE, MOVE_COUNTER_DTYPE, State

from nrpa.policy import weighted_sample_action


@dataclasses.dataclass(frozen=True)
class Trajectory:
    """A recorded game trajectory for NRPA adaptation.

    Stores the sequence of actions taken and the legal move masks at each step,
    which are needed by the adapt() function.

    Registered as a JAX pytree so it can be passed through jax.jit.
    """

    actions: jax.Array  # (max_moves,) int16, padded with -1
    move_masks: jax.Array  # (max_moves, num_lines) bool
    length: jax.Array  # scalar int32 (number of actual moves)
    score: jax.Array  # scalar float32 (= length for Morpion)


jax.tree_util.register_dataclass(
    Trajectory,
    data_fields=["actions", "move_masks", "length", "score"],
    meta_fields=[],
)


def rollout_with_trajectory(
    env: MorpionEnv,
    key: jax.Array,
    state: State,
    weights: jax.Array,
    max_moves: int,
) -> Trajectory:
    """Play one game recording actions and move masks at each step.

    Uses jax.lax.while_loop for JIT compatibility. The trajectory buffers
    are pre-allocated to max_moves and padded with sentinels.

    Args:
        env: Morpion environment instance.
        key: PRNG key for action sampling.
        state: Starting state (typically from env.reset()).
        weights: (num_lines,) float32 policy weight vector.
        max_moves: Maximum trajectory length (buffer size).

    Returns:
        A Trajectory with recorded actions, move masks, length, and score.
    """
    num_lines = weights.shape[0]

    # Pre-allocate buffers
    actions_buf = jnp.full((max_moves,), -1, dtype=LINE_ID_DTYPE)
    masks_buf = jnp.zeros((max_moves, num_lines), dtype=jnp.bool_)

    # Carry: (state, key, step_index, actions_buf, masks_buf)
    Carry = Tuple[State, jax.Array, jax.Array, jax.Array, jax.Array]

    def cond_fun(carry: Carry) -> jax.Array:
        s, _, step, _, _ = carry
        not_done = jnp.logical_not(s.done)
        within_budget = step < max_moves
        return jnp.logical_and(not_done, within_budget)

    def body_fun(carry: Carry) -> Carry:
        s, k, step, acts, masks = carry
        # Record the move mask at this step
        masks = masks.at[step].set(s.move_mask)
        # Sample action
        k, action_key = jax.random.split(k)
        action = weighted_sample_action(weights, s, action_key)
        # Record action
        acts = acts.at[step].set(action.astype(LINE_ID_DTYPE))
        # Step environment
        next_state, _, _ = env.step(s, action)
        return next_state, k, step + 1, acts, masks

    step_init = jnp.array(0, dtype=jnp.int32)
    init_carry: Carry = (state, key, step_init, actions_buf, masks_buf)
    _, _, length, actions, move_masks = jax.lax.while_loop(
        cond_fun, body_fun, init_carry
    )

    score = length.astype(jnp.float32)

    return Trajectory(
        actions=actions,
        move_masks=move_masks,
        length=length,
        score=score,
    )


# Decision: scan-only fused rollout.
#
# Both fused modes (scan and while) beat the unfused baseline by 34-56%.
# scan (lax.scan) is constant-time regardless of game length (~14ms);
# while (lax.while_loop) scales with max(batch_lengths) (7-17ms).
# Crossover is at ~60-72% of max_moves. At production game lengths
# (typically >60% of max_moves), scan wins. We keep scan only.
def rollout_with_gradient(
    env: MorpionEnv,
    key: jax.Array,
    state: State,
    weights: jax.Array,
    max_moves: int,
    alpha: float = 1.0,
    gamma: float = 1.0,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Play one game with lax.scan, computing gradient inline.

    Computes the gamma-interpolated gradient during the rollout, eliminating
    the separate gradient replay pass. Uses lax.scan over arange(max_moves)
    with a done flag for fixed iteration count.

    Args:
        env: Morpion environment instance.
        key: PRNG key for action sampling.
        state: Starting state (typically from env.reset()).
        weights: (num_lines,) float32 frozen policy weight vector.
        max_moves: Maximum trajectory length (buffer size).
        alpha: Learning rate scale for gradient computation.
        gamma: Interpolation between frozen (0) and sequential (1).

    Returns:
        Tuple of (actions, length, score, gradient):
            actions: (max_moves,) int16 action buffer.
            length: scalar int32.
            score: scalar float32.
            gradient: (num_lines,) float32 total delta.
    """
    init_delta = jnp.zeros_like(weights)
    length_init = jnp.array(0, dtype=jnp.int32)
    done_init = state.done  # scalar bool

    # Carry: (state, key, length, done_flag, total_delta)
    def step_fn(carry, _i):
        s, k, length_counter, done_flag, total_delta = carry

        is_valid = jnp.logical_not(done_flag)

        # Display weights for gradient computation
        w_display = weights + gamma * total_delta

        # Sample action from frozen weights
        logits_sample = jnp.where(s.move_mask, weights, -jnp.inf)
        k, action_key = jax.random.split(k)
        action = jax.random.categorical(action_key, logits_sample).astype(
            jnp.int32
        )

        # Compute gradient delta from display weights
        logits_grad = jnp.where(s.move_mask, w_display, -jnp.inf)
        probs = jax.nn.softmax(logits_grad)
        delta = -alpha * probs
        delta = delta.at[action].add(alpha)

        # Gate all updates by is_valid
        total_delta = jnp.where(is_valid, total_delta + delta, total_delta)
        length_counter = jnp.where(is_valid, length_counter + 1, length_counter)

        # Record action (gated)
        recorded_action = jnp.where(
            is_valid, action.astype(LINE_ID_DTYPE), jnp.int16(-1)
        )

        # Step environment (always step, but gate state update)
        next_state, _, _ = env.step(s, action)
        s = jax.tree.map(
            lambda n, o: jnp.where(is_valid, n, o), next_state, s
        )

        # Update done flag
        done_flag = jnp.logical_or(done_flag, s.done)

        return (s, k, length_counter, done_flag, total_delta), recorded_action

    indices = jnp.arange(max_moves)
    init_carry = (state, key, length_init, done_init, init_delta)
    (_, _, length, _, gradient), actions = jax.lax.scan(
        step_fn, init_carry, indices
    )

    score = length.astype(jnp.float32)
    return actions, length, score, gradient


def rollout_without_masks(
    env: MorpionEnv,
    key: jax.Array,
    state: State,
    weights: jax.Array,
    max_moves: int,
) -> Trajectory:
    """Play one game recording only actions (no move masks).

    Same as rollout_with_trajectory but skips mask recording. The returned
    Trajectory has a dummy (1, 1) move_masks array. Use adapt_replay()
    instead of adapt() when masks are not recorded.

    Args:
        env: Morpion environment instance.
        key: PRNG key for action sampling.
        state: Starting state (typically from env.reset()).
        weights: (num_lines,) float32 policy weight vector.
        max_moves: Maximum trajectory length (buffer size).

    Returns:
        A Trajectory with recorded actions, dummy move_masks, length, and score.
    """
    # Pre-allocate action buffer only
    actions_buf = jnp.full((max_moves,), -1, dtype=LINE_ID_DTYPE)

    # Carry: (state, key, step_index, actions_buf)
    Carry = Tuple[State, jax.Array, jax.Array, jax.Array]

    def cond_fun(carry: Carry) -> jax.Array:
        s, _, step, _ = carry
        not_done = jnp.logical_not(s.done)
        within_budget = step < max_moves
        return jnp.logical_and(not_done, within_budget)

    def body_fun(carry: Carry) -> Carry:
        s, k, step, acts = carry
        # Sample action
        k, action_key = jax.random.split(k)
        action = weighted_sample_action(weights, s, action_key)
        # Record action
        acts = acts.at[step].set(action.astype(LINE_ID_DTYPE))
        # Step environment
        next_state, _, _ = env.step(s, action)
        return next_state, k, step + 1, acts

    step_init = jnp.array(0, dtype=jnp.int32)
    init_carry: Carry = (state, key, step_init, actions_buf)
    _, _, length, actions = jax.lax.while_loop(
        cond_fun, body_fun, init_carry
    )

    score = length.astype(jnp.float32)

    # Dummy move_masks — minimal shape for pytree consistency
    dummy_masks = jnp.zeros((1, 1), dtype=jnp.bool_)

    return Trajectory(
        actions=actions,
        move_masks=dummy_masks,
        length=length,
        score=score,
    )


def rollout_scan_neutral(
    env: MorpionEnv,
    key: jax.Array,
    state: State,
    weights: jax.Array,
    max_moves: int,
) -> Trajectory:
    """`rollout_without_masks` as a fixed-step scan with neutralised updates.

    Bit-identical to `rollout_without_masks`; only the loop structure differs.

    Why it exists. Under `vmap`, `lax.while_loop`'s batching rule masks every
    carry output through a per-lane select, which keeps each scatter's
    pre-update value live and forces XLA to copy the operand every step. On
    an MI300X (gfx942) under JAX 0.6.0 that cost 14.3% of kernel time in
    device-to-device copies plus 6.6% in the selects themselves; the split is
    stack-specific but the mechanism is not. The select is generated from the
    predicate being batched, so it cannot be removed while the loop is a
    `while_loop` — hence a `scan`, whose gating we write ourselves as
    neutralised scatter updates (`env.step(..., active=)`).

    The trade is that a fixed-step scan always runs `max_moves` steps, where
    the while_loop stopped at the batch maximum. At the record config that is
    180 against 169, about +6.5% of body executions.

    **`max_moves` is a performance parameter here, not just a buffer size.**
    Under `rollout_without_masks` it was a pure safety cap and setting it
    generously cost nothing, because the loop exited at the batch max. Here the
    step count *is* `max_moves`, so cost is linear in it: 400 for 169-move games
    costs 2.2x. Size it to the games. It can never truncate, though — the
    while_loop capped length at `max_moves` too, which is why the two are
    bit-identical.

    Consequently the speedup depends on the game-length distribution, which is
    a property of the policy: it is the ratio of the batch-maximum length to
    `max_moves`, scaled by the per-step saving. A sharpened policy plays longer
    games and gains more; a configuration whose games stay short relative to
    `max_moves` can regress. Benchmarking this against a zero policy measures
    the regime where the effect is smallest.

    PRNG discipline: the key is split on **every** step and the action sampled
    unconditionally, exactly as the while_loop does. An inactive lane's extra
    draws are invisible because its state is frozen.
    """
    actions_buf = jnp.full((max_moves,), -1, dtype=LINE_ID_DTYPE)
    Carry = Tuple[State, jax.Array, jax.Array, jax.Array]

    def step_fn(carry: Carry, _) -> Tuple[Carry, None]:
        s, k, step, acts = carry
        active = jnp.logical_not(s.done)

        k, action_key = jax.random.split(k)
        action = weighted_sample_action(weights, s, action_key)

        # Same read-back trick as env.step's set-scatter: writing the value
        # already at the slot is a no-op, so no full-width select is needed.
        acts = acts.at[step].set(
            jnp.where(active, action.astype(LINE_ID_DTYPE), acts[step]))

        next_state, _, _ = env.step(s, action, active=active)
        return (next_state, k, step + active.astype(step.dtype), acts), None

    step_init = jnp.array(0, dtype=jnp.int32)
    init_carry: Carry = (state, key, step_init, actions_buf)
    (_, _, length, actions), _ = jax.lax.scan(
        step_fn, init_carry, None, length=max_moves
    )

    return Trajectory(
        actions=actions,
        move_masks=jnp.zeros((1, 1), dtype=jnp.bool_),
        length=length,
        score=length.astype(jnp.float32),
    )
