"""Core implementation of the Morpion environment."""

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
# TODO: be consistent in array type annotations
from numpy.typing import NDArray

from morpion import lines
from morpion import rendering
from morpion.lines_cache import StructuredCache
from morpion.types import (MOVE_COUNTER_DTYPE, EnvConfig, Observation, State)


def _compute_done(move_mask: jax.Array) -> jax.Array:
    return jnp.logical_not(jnp.any(move_mask))


def _observation_from_state(state: State, cache: StructuredCache) -> Observation:
    dense_points = state.points.reshape(cache.board_size, cache.board_size)
    dense_segments = lines.densify_segments(state.segments, cache)
    return Observation(
        points=dense_points,
        segments=dense_segments,
        move_count=state.move_count,
        done=state.done,
    )


class MorpionEnv:
    """A JAX-based implementation of Morpion."""

    def __init__(self,
                 config: EnvConfig,
                 cache: StructuredCache,
                 render_mode: rendering.RenderMode = rendering.RenderMode.INTERACTIVE):
        self.config = config
        self.cache = cache
        self._render_mode = render_mode
        self._viewer = None
        if render_mode != rendering.RenderMode.DISABLED:
            self._viewer = rendering.MorpionViewer(grid_size=config.board_size,
                                                   render_mode=render_mode)

    def reset(self) -> State:
        """Resets the environment to an initial state."""

        starter_ids = lines.starting_point_ids(self.config.board_size)

        points = jnp.zeros((self.cache.num_points,), dtype=jnp.uint8)
        points = points.at[starter_ids].set(jnp.uint8(255))

        segments = jnp.zeros((self.cache.num_segments,), dtype=jnp.bool_)
        occupancy = lines.compute_occupancy(points, self.cache)
        segment_ids = self.cache.segments_of_line
        blocked = jnp.any(segments[segment_ids], axis=1)
        move_mask = lines.compute_move_mask(occupancy, blocked, self.config.line_length)
        move_count = jnp.zeros((), dtype=MOVE_COUNTER_DTYPE)
        done = _compute_done(move_mask)

        state = State(points=points,
                      segments=segments,
                      occupancy=occupancy,
                      blocked=blocked,
                      move_mask=move_mask,
                      move_count=move_count,
                      done=done)

        return state

    def step(self,
             state: State,
             line_id: jax.Array) -> Tuple[State, jax.Array, jax.Array]:
        """Performs a step in the environment using a `LineId`."""
        reward = jnp.array(1, dtype=jnp.float32)

        point_id = lines.find_hole(line_id, state.points, self.cache)

        new_move_count = state.move_count + 1

        new_points = state.points.at[point_id].set(
            jnp.asarray(new_move_count, dtype=MOVE_COUNTER_DTYPE))
        new_segments = lines.update_segments(state.segments, line_id, self.cache)
        new_occupancy = lines.update_occupancy(state.occupancy, point_id, self.cache)
        new_blocked = lines.update_blocked(state.blocked, line_id, self.cache)
        new_move_mask = lines.compute_move_mask(new_occupancy, new_blocked, self.config.line_length)

        done = _compute_done(new_move_mask)

        new_state = State(points=new_points,
                          segments=new_segments,
                          occupancy=new_occupancy,
                          blocked=new_blocked,
                          move_mask=new_move_mask,
                          move_count=new_move_count,
                          done=done)

        return new_state, reward, done

    def observe(self, state: State) -> Observation:
        """Builds a dense observation for the provided state."""
        return _observation_from_state(state, self.cache)

    def render(self, state: State) -> Optional[NDArray]:
        if self._render_mode == rendering.RenderMode.DISABLED:
            raise RuntimeError("Rendering is disabled for this environment instance.")

        self._viewer = rendering.MorpionViewer(grid_size=self.config.board_size,
                                               render_mode=self._render_mode)

        observation = self.observe(state)
        return self._viewer.render(observation)
