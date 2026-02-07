"""Unit tests for morpion.action_utils."""

import jax
import jax.numpy as jnp
import pytest

import morpion
from morpion import action_utils


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=morpion.RenderMode.DISABLED)


def test_sample_random_action_returns_valid_line(env):
    state = env.reset()
    key = jax.random.PRNGKey(123)
    key, action_key = jax.random.split(key)

    line_id = action_utils.sample_random_action(state, action_key)

    coords = env.cache.line_of_id[line_id]
    y, x, direction = coords
    assert line_id >= 0
    assert state.move_mask[line_id]


def test_sample_random_action_single_legal_move(env):
    state = env.reset()

    target = jnp.array([5, 6, 2], dtype=jnp.int32)
    target_line = env.cache.id_of_line[target[1], target[0], target[2]]
    assert target_line >= 0

    constrained_mask = jnp.zeros_like(state.move_mask, dtype=jnp.bool_)
    constrained_mask = constrained_mask.at[target_line].set(True)
    state = state.replace(move_mask=constrained_mask)

    _, action_key = jax.random.split(jax.random.PRNGKey(0))
    sampled_line_id = action_utils.sample_random_action(state, action_key)
    observed = env.cache.line_of_id[sampled_line_id]
    expected = jnp.array([target[1], target[0], target[2]], dtype=observed.dtype)
    assert jnp.array_equal(observed, expected)


def test_sample_random_action_respects_mask(env):
    """Sample several times from a constrained mask.

    - Builds an artificial move mask that allows exactly three specific (x, y, direction) moves,
      all other entries false.
    - Replaces the state's mask with that sparse mask, then draws 32 actions by vmapping
      sample_random_action over distinct PRNG keys.
    - Asserts every sampled action indexes a True slot in the mask, so the sampler never produces an
      illegal coordinate.
    """
    state = env.reset()

    allowed = jnp.array([[3, 4, 1], [10, 8, 0], [12, 7, 2]], dtype=jnp.int32)
    line_ids = env.cache.id_of_line[allowed[:, 1], allowed[:, 0], allowed[:, 2]]
    assert jnp.all(line_ids >= 0)

    constrained_mask = jnp.zeros_like(state.move_mask, dtype=jnp.bool_)
    constrained_mask = constrained_mask.at[line_ids].set(True)
    state = state.replace(move_mask=constrained_mask)

    keys = jax.random.split(jax.random.PRNGKey(7), num=32)

    def draw(key):
        line_id = action_utils.sample_random_action(state, key)
        coords = env.cache.line_of_id[line_id]
        return jnp.stack([coords[1], coords[0], coords[2]])

    actions = jax.vmap(draw)(keys)
    ys = actions[:, 1].astype(jnp.int32)
    xs = actions[:, 0].astype(jnp.int32)
    ds = actions[:, 2].astype(jnp.int32)
    sampled_ids = env.cache.id_of_line[ys, xs, ds]
    assert jnp.all(constrained_mask[sampled_ids])


def test_random_rollout_stops_when_no_moves(env):
    state = env.reset()
    empty_state = state.replace(move_mask=jnp.zeros_like(state.move_mask), done=jnp.array(True))

    end_state, move_count, new_key = action_utils.random_rollout(
        env,
        jax.random.PRNGKey(0),
        state=empty_state,
    )

    assert int(move_count) == 0
    assert jnp.array_equal(end_state.move_mask, empty_state.move_mask)
    assert jnp.array_equal(new_key, jax.random.PRNGKey(0))


def test_random_rollout_respects_step_budget(env):
    state = env.reset()
    key = jax.random.PRNGKey(7)

    max_steps = 5

    _, move_count, _ = action_utils.random_rollout(env, key, state=state, max_steps=max_steps)

    assert 0 <= int(move_count) <= max_steps
