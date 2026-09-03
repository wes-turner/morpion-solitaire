"""Serial NRPA implementation used as a test oracle.

A direct Python-recursive transcription of Algorithm 3 from Rosin 2011, for
e2e comparison against the JIT state machine in `nrpa/`. Nothing outside
`e2e_tests/` imports it, and the solver never calls it.
"""

import dataclasses
from typing import Callable, Optional

import jax
import jax.numpy as jnp

from morpion.env.morpion_env import MorpionEnv

from nrpa.adapt import adapt, adapt_replay
from nrpa.trajectory import (
    Trajectory,
    rollout_with_trajectory,
    rollout_without_masks,
)


@dataclasses.dataclass
class NRPAPolicy:
    """State-independent policy parameterized by per-line weights."""

    weights: jax.Array  # (num_lines,) float32

    @classmethod
    def uniform(cls, num_lines: int) -> "NRPAPolicy":
        """Create a uniform (all-zero weights) policy."""
        return cls(weights=jnp.zeros(num_lines, dtype=jnp.float32))

    def copy(self) -> "NRPAPolicy":
        """Return an independent copy of this policy."""
        return NRPAPolicy(weights=jnp.array(self.weights))


@dataclasses.dataclass
class SerialNRPAConfig:
    """Configuration for a serial NRPA search."""

    level: int  # nesting depth (3-6)
    n_iterations: int  # iterations per level (10-100)
    alpha: float = 1.0  # adaptation rate
    board_size: int = 32
    max_moves: int = 180  # trajectory buffer size
    carry_move_masks: bool = False


@dataclasses.dataclass
class NRPAResult:
    """Result of an NRPA search."""

    trajectory: Trajectory
    score: float


# Callback signature: (level, iteration, best_result, policy) -> None
OnIterationCallback = Callable[[int, int, NRPAResult, NRPAPolicy], None]


def nrpa_serial(
    level: int,
    policy: NRPAPolicy,
    config: SerialNRPAConfig,
    env: MorpionEnv,
    key: jax.Array,
    on_iteration: Optional[OnIterationCallback] = None,
    start_iteration: int = 0,
    initial_best: Optional[NRPAResult] = None,
) -> NRPAResult:
    """Core recursive NRPA (Algorithm 3 from Rosin 2011).

    Level 0: Run a single rollout using the policy weights.
    Level N > 0: Run n_iterations sub-searches at level N-1,
    adapting the policy toward the best trajectory found so far.
    """
    if level == 0:
        state = env.reset()
        if config.carry_move_masks:
            traj = rollout_with_trajectory(
                env, key, state, policy.weights, config.max_moves
            )
        else:
            traj = rollout_without_masks(
                env, key, state, policy.weights, config.max_moves
            )
        return NRPAResult(trajectory=traj, score=float(traj.score))

    best = initial_best

    for i in range(start_iteration, config.n_iterations):
        key, subkey = jax.random.split(key)
        result = nrpa_serial(
            level - 1, policy.copy(), config, env, subkey, on_iteration
        )

        if best is None or result.score > best.score:
            best = result

        if config.carry_move_masks:
            policy = NRPAPolicy(
                weights=adapt(policy.weights, best.trajectory, config.alpha)
            )
        else:
            policy = NRPAPolicy(
                weights=adapt_replay(
                    policy.weights, best.trajectory.actions,
                    best.trajectory.length, env, config.alpha,
                    config.max_moves,
                )
            )

        if on_iteration is not None:
            on_iteration(level, i, best, policy)

    assert best is not None  # n_iterations >= 1
    return best
