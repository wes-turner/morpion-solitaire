"""Utilities for agent-side Morpion actions and rollouts."""

from typing import Callable, Optional, Tuple

import chex  # type: ignore[import-untyped]
import jax
import jax.numpy as jnp

from morpion.env import morpion_env
from morpion.types import MOVE_COUNTER_DTYPE, State


def sample_random_action(state: State, key: chex.PRNGKey) -> jax.Array:
    """Sample a random legal action for the provided state.

    Args:
        state: Current environment state.
        key: PRNG key for sampling.

    Returns:
        `LineId` (as an integer array) sampled uniformly from available moves.
    """
    move_mask = jnp.asarray(state.move_mask, dtype=jnp.bool_)
    legal_counts = move_mask.astype(jnp.int32)
    total = jnp.sum(legal_counts, dtype=jnp.int32)
    target = jax.random.randint(key, (), minval=0, maxval=total, dtype=jnp.int32)
    cumsum = jnp.cumsum(legal_counts, dtype=jnp.int32)
    selected = jnp.argmax(cumsum > target)
    return selected.astype(jnp.int32)


PolicyFn = Callable[[State, chex.PRNGKey], jax.Array]
Carry = Tuple[State, chex.PRNGKey, jax.Array]


def random_rollout(env: morpion_env.MorpionEnv,
                   key: chex.PRNGKey,
                   state: State,
                   policy_fn: PolicyFn = sample_random_action,
                   max_steps: Optional[int] = None) -> Tuple[State, jax.Array, chex.PRNGKey]:
    """Play a random rollout until termination.

    Args:
        env: Morpion environment instance.
        key: PRNG key used for sampling.
        state: Starting state for the rollout.
        policy_fn: Callable that returns a `LineId` using the provided policy key.

    Returns:
        terminal_state, moves_played IN THIS ROLLOUT (scalar jax.Array), updated_key
    """
    increment = jnp.asarray(1, dtype=MOVE_COUNTER_DTYPE)

    max_steps_scalar: Optional[jax.Array]
    if max_steps is not None:
        max_steps_scalar = jnp.asarray(max_steps, dtype=MOVE_COUNTER_DTYPE)
    else:
        max_steps_scalar = None

    def cond_fun(carry: Carry) -> jax.Array:
        rollout_state, _, move_count = carry
        not_done = jnp.logical_not(rollout_state.done)
        if max_steps_scalar is None:
            return not_done
        remaining = move_count < max_steps_scalar
        return jnp.logical_and(not_done, remaining)

    def body_fun(carry: Carry) -> Carry:
        rollout_state, rollout_key, move_count = carry
        next_key, policy_key = jax.random.split(rollout_key)
        line_id = policy_fn(rollout_state, policy_key)
        next_state, _, _ = env.step(rollout_state, line_id)
        return next_state, next_key, move_count + increment

    initial_carry: Carry = (state, key, jnp.zeros((), dtype=MOVE_COUNTER_DTYPE))
    final_state, final_key, move_count = jax.lax.while_loop(cond_fun, body_fun, initial_carry)

    return final_state, move_count, final_key


def random_rollout_scan(env: morpion_env.MorpionEnv,
                        key: chex.PRNGKey,
                        state: State,
                        *,
                        horizon: int,
                        policy_fn: PolicyFn = sample_random_action) -> Tuple[State, jax.Array, chex.PRNGKey]:
    """Run a fixed-horizon rollout using a rectangular kernel.

    Executes exactly ``horizon`` iterations using a masked body and returns the
    resulting state, the number of moves executed within this call, and the
    updated PRNG key. If the game was already done, no steps are applied. This
    function does not force terminal completion; callers may run additional
    blocks or a final while-loop if any lanes remain unfinished.
    """

    increment = jnp.asarray(1, dtype=MOVE_COUNTER_DTYPE)

    def body(_i: jax.Array, carry: Carry) -> Carry:
        rollout_state, rollout_key, move_count = carry
        not_done = jnp.logical_not(rollout_state.done)
        next_key, policy_key = jax.random.split(rollout_key)

        def do_step() -> Carry:
            line_id = policy_fn(rollout_state, policy_key)
            next_state, _, _ = env.step(rollout_state, line_id)
            return next_state, next_key, move_count + increment

        def skip_step() -> Carry:
            return rollout_state, next_key, move_count

        return jax.lax.cond(not_done, do_step, skip_step)

    initial_carry: Carry = (state, key, jnp.zeros((), dtype=MOVE_COUNTER_DTYPE))
    final_state, final_key, move_count = jax.lax.fori_loop(0, int(horizon), body, initial_carry)

    return final_state, move_count, final_key
