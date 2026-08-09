"""NRPA policy: softmax-based action sampling."""

import jax
import jax.numpy as jnp

from morpion.types import State


def weighted_sample_action(
    weights: jax.Array, state: State, key: jax.Array
) -> jax.Array:
    """Sample an action from the Gibbs distribution over legal moves.

    P(a) ~ exp(weights[a]) for legal actions a.
    Illegal actions get -inf logits and are never sampled.

    Args:
        weights: (num_lines,) float32 policy weight vector.
        state: Current environment state (uses state.move_mask).
        key: PRNG key for sampling.

    Returns:
        Scalar int32 LineId of the sampled action.
    """
    logits = jnp.where(state.move_mask, weights, -jnp.inf)
    return jax.random.categorical(key, logits).astype(jnp.int32)
