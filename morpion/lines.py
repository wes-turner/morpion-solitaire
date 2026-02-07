"""Utilities for Morpion line geometry and state conversions."""

import jax
import jax.numpy as jnp

from morpion.lines_cache import StructuredCache
from morpion.types import (DIR_VEC,
                           OCCUPANCY_DTYPE,
                           OPPOSITE_DIRECTION_OFFSET,
                           POINT_ID_DTYPE,
                           PRESENCE_DTYPE)

# yapf: disable
# For the 36 initial points, their relative positions to their bounding box's
# upper-left point. This collection is independent of game size or line length.
INITIAL_PT_OFFSETS = (
    (3, 0), (4, 0), (5, 0), (6, 0), (3, 1), (6, 1), (3, 2), (6, 2), (0, 3),
    (1, 3), (2, 3), (3, 3), (6, 3), (7, 3), (8, 3), (9, 3), (0, 4), (9, 4),
    (0, 5), (9, 5), (0, 6), (1, 6), (2, 6), (3, 6), (6, 6), (7, 6), (8, 6),
    (9, 6), (3, 7), (6, 7), (3, 8), (6, 8), (3, 9), (4, 9), (5, 9), (6, 9),
)
# yapf: enable


def starting_point_ids(board_size: int) -> jax.Array:
    """Returns PointIds for the initial Morpion cross."""
    cross_indent = int((board_size - 9) / 2)
    ids = []
    for offset_x, offset_y in INITIAL_PT_OFFSETS:
        x = offset_x + cross_indent
        y = offset_y + cross_indent
        ids.append(y * board_size + x)
    return jnp.asarray(ids, dtype=POINT_ID_DTYPE)


def densify_segments(segments: jax.Array, cache: StructuredCache) -> jax.Array:
    """Converts flattened canonical segments into an 8-direction tensor."""
    board_size = cache.board_size
    dense = jnp.zeros((board_size, board_size, DIR_VEC.shape[0]), dtype=PRESENCE_DTYPE)

    valid_ids = cache.valid_segment_ids
    seg_info = cache.segment_of_id[valid_ids]
    dirs = seg_info[:, 2]
    ys = seg_info[:, 0]
    xs = seg_info[:, 1]
    active = segments[valid_ids]

    dense = dense.at[(ys, xs, dirs)].set(active)

    direction_vectors = jnp.take(DIR_VEC, dirs, axis=0)
    dx = direction_vectors[:, 0]
    dy = direction_vectors[:, 1]
    opp_dirs = dirs + OPPOSITE_DIRECTION_OFFSET
    ny = ys + dy
    nx = xs + dx
    dense = dense.at[(ny, nx, opp_dirs)].set(active)

    return dense


def find_hole(line_id: jax.Array, points: jax.Array, cache: StructuredCache) -> jax.Array:
    """Returns the PointId of the open point in a line."""
    line_points = cache.points_of_line[line_id]
    hole_mask = points[line_points] == 0
    hole_index = jnp.argmax(hole_mask)
    return line_points[hole_index]


def compute_occupancy(points: jax.Array, cache: StructuredCache) -> jax.Array:
    """Counts non-empty PointIds for every canonical line."""
    point_values = points
    line_points = cache.points_of_line
    present = point_values[line_points] > 0
    return jnp.sum(present, axis=1, dtype=OCCUPANCY_DTYPE)


def compute_move_mask(occupancy: jax.Array, blocked: jax.Array, line_length: int) -> jax.Array:
    """Derives legal-move flags per canonical line."""
    needed = occupancy == (line_length - 1)
    return jnp.logical_and(needed, jnp.logical_not(blocked))


def update_occupancy(occupancy: jax.Array, point_id: jax.Array,
                     cache: StructuredCache) -> jax.Array:
    """Increments occupancy counts for every line containing the provided point."""
    lines = cache.lines_of_point[point_id]
    mask = lines >= 0
    lines_safe = jnp.where(mask, lines, 0)

    return occupancy.at[lines_safe].add(mask)


def update_blocked(blocked: jax.Array, line_id: jax.Array, cache: StructuredCache) -> jax.Array:
    """Marks all blocker lines for the provided line as blocked."""
    blockers = cache.blockers_of_line[line_id]
    mask = blockers >= 0
    blockers_safe = jnp.where(mask, blockers, 0)

    return blocked.at[blockers_safe].max(mask)


def update_segments(segments: jax.Array, line_id: jax.Array, cache: StructuredCache) -> jax.Array:
    """Marks the canonical segments belonging to the provided line as active.
    
    Unlike with update_blocked and update_occupancy, we don't need to check for invalid segments.
    Every line has the same number of segments.
    """
    new_segments = cache.segments_of_line[line_id]
    updates = jnp.ones(new_segments.shape, dtype=segments.dtype)
    return segments.at[new_segments].set(updates)
