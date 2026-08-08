import enum
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from dataclasses import dataclass
else:
    from chex import dataclass


class Direction(enum.IntEnum):
    U = 0  # up
    UR = 1  # up-right
    R = 2  # right
    DR = 3  # down-right
    D = 4  # down
    DL = 5  # down-left
    L = 6  # left
    UL = 7  # up-left


MOVE_COUNTER_DTYPE = jnp.uint8  # Move counter will never exceed 255.

# Dtypes for canonical Morpion indices. Sized for board_size <= 27.
POINT_ID_DTYPE = jnp.int16  # flattened row-major point ids (<= 728)
SEGMENT_ID_DTYPE = jnp.int16  # point_id * 4 + direction (<= 2_915)
LINE_ID_DTYPE = jnp.int16  # canonical line ids (<= 1_980; -1 used as sentinel)
COORD_COMPONENT_DTYPE = jnp.uint8  # row/column coordinates (<= 26)
DIR_COMPONENT_DTYPE = jnp.uint8  # canonical direction indices (0..3)
DIR_STEP_DTYPE = jnp.int8  # signed offsets for direction vectors
OCCUPANCY_DTYPE = jnp.uint8  # occupancy counts per line (0..line_length)
PRESENCE_DTYPE = jnp.bool_  # 0/1 presence flags

CANONICAL_DIRECTION_COUNT = 4
OPPOSITE_DIRECTION_OFFSET = CANONICAL_DIRECTION_COUNT

DIR_VEC = jnp.array(
    [
        (0, -1),  # up
        (1, -1),  # up-right
        (1, 0),  # right
        (1, 1),  # down-right
        (0, 1),  # down
        (-1, 1),  # down-left
        (-1, 0),  # left
        (-1, -1),  # up-left
    ],
    dtype=DIR_STEP_DTYPE)

CANONICAL_DIR_VEC = DIR_VEC[:CANONICAL_DIRECTION_COUNT]


@dataclass
class EnvConfig:
    """Configuration for the Morpion environment."""
    board_size: int
    line_length: int = 5


@dataclass
class State:
    """Authoritative environment state."""

    # points is flattened board_size * board_size, where:
    # 0 = empty, 255 = starting point, N = point occupied on move N
    points: jax.Array
    # A `segments` field (num_points * 4 presence flags) was previously carried
    # here, maintained by a scatter in step(). It was removed; the same data is
    # derivable on demand from an action sequence via
    # lines.compute_dense_segments(). Carrying it again is a small change and
    # costs nothing measurable — removing it moved throughput by -0.8%, inside
    # run-to-run noise.
    occupancy: jax.Array  # Canonical LineId occupancy counts.
    blocked: jax.Array  # Lines blocked by completed lines sharing segments.
    move_mask: jax.Array  # Legal move flags per canonical LineId.
    move_count: jax.Array
    done: jax.Array


class Line(NamedTuple):
    """Represents a line segment in the Morpion game."""
    x: int
    y: int
    direction: int  # should be a Direction enum value
