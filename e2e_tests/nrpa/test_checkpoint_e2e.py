"""E2E tests for checkpoint v2 format."""

import json
import os
import tempfile

import jax
import jax.numpy as jnp
import pytest

from nrpa.checkpoint import (
    CheckpointV2,
    LevelState,
    save_checkpoint_v2,
    load_checkpoint,
    checkpoint_path_from_log,
    mark_completed,
)


class TestCheckpointV2WriteRead:

    def test_roundtrip_single_level(self, tmp_path):
        """Single-level stack (default fuse) writes and reads back identically."""
        ckpt_path = str(tmp_path / "test.ckpt.json")
        policy = jnp.ones(100, dtype=jnp.float32) * 0.5
        actions = jnp.arange(50, dtype=jnp.int16)
        key = jax.random.PRNGKey(42)

        stack = [LevelState(
            level=1,
            iteration=7,
            sub_search=0,
            policy=policy,
            best_score=1.0,
            best_length=50,
            best_actions=actions,
            key=key,
        )]
        config = {"num_levels": 2, "fuse_depth": 1, "seed": 42, "max_moves": 180}

        save_checkpoint_v2(ckpt_path, stack, config, elapsed_s=100.0)
        loaded = load_checkpoint(ckpt_path, config)

        assert loaded is not None
        assert loaded.version == 2
        assert len(loaded.stack) == 1
        assert loaded.stack[0].level == 1
        assert loaded.stack[0].iteration == 7
        assert loaded.stack[0].best_score == 1.0
        assert loaded.stack[0].best_length == 50
        assert loaded.elapsed_s == 100.0

    def test_roundtrip_multi_level_stack(self, tmp_path):
        """Multi-level stack writes and reads back identically."""
        ckpt_path = str(tmp_path / "test.ckpt.json")
        policy3 = jnp.zeros(100, dtype=jnp.float32)
        policy4 = jnp.ones(100, dtype=jnp.float32) * 0.1
        actions = jnp.arange(50, dtype=jnp.int16)
        key = jax.random.PRNGKey(99)

        stack = [
            LevelState(level=4, iteration=3, sub_search=7,
                       policy=policy4, best_score=2.0,
                       best_length=50, best_actions=actions, key=key),
            LevelState(level=3, iteration=9, sub_search=0,
                       policy=policy3, best_score=3.0,
                       best_length=48, best_actions=actions, key=key),
        ]
        config = {"num_levels": 5, "fuse_depth": 2, "seed": 99, "max_moves": 180}

        save_checkpoint_v2(ckpt_path, stack, config, elapsed_s=500.0)
        loaded = load_checkpoint(ckpt_path, config)

        assert loaded is not None
        assert len(loaded.stack) == 2
        assert loaded.stack[0].level == 4
        assert loaded.stack[1].level == 3

    def test_completed_checkpoint_returns_none(self, tmp_path):
        """A completed sentinel checkpoint returns None on load."""
        ckpt_path = str(tmp_path / "test.ckpt.json")
        with open(ckpt_path, "w") as f:
            json.dump({"completed": True}, f)

        config = {"num_levels": 2, "fuse_depth": 1, "seed": 42, "max_moves": 180}
        loaded = load_checkpoint(ckpt_path, config)
        assert loaded is None

    def test_missing_checkpoint_returns_none(self, tmp_path):
        """Non-existent checkpoint file returns None."""
        ckpt_path = str(tmp_path / "nonexistent.ckpt.json")
        config = {"num_levels": 2, "fuse_depth": 1, "seed": 42, "max_moves": 180}
        loaded = load_checkpoint(ckpt_path, config)
        assert loaded is None


class TestCheckpointV1Compat:

    def test_reads_v1_checkpoint(self, tmp_path):
        """A v1 checkpoint (flat format) is readable as a single-entry stack."""
        ckpt_path = str(tmp_path / "v1.ckpt.json")
        v1_data = {
            "checkpoint_version": 1,
            "outer_iter": 5,
            "policy": [0.1] * 100,
            "best_score": 4.0,
            "best_length": 45,
            "best_actions": list(range(45)),
            "key": [0, 42],
            "rollouts_so_far": 5000,
            "elapsed_s_before_checkpoint": 200.0,
            "iter_0_elapsed": 10.0,
            "config": {
                "num_levels": 2,
                "levels": [
                    {"n": 20, "p": 10, "adapt": "best",
                     "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
                    {"n": 10, "p": 1, "adapt": "best",
                     "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
                ],
                "seed": 42,
                "board_size": 32,
                "max_moves": 180,
            },
        }
        with open(ckpt_path, "w") as f:
            json.dump(v1_data, f)

        config = v1_data["config"]
        loaded = load_checkpoint(ckpt_path, config)
        assert loaded is not None
        assert loaded.version == 1
        assert len(loaded.stack) == 1
        assert loaded.stack[0].iteration == 5
        assert loaded.stack[0].best_score == 4.0


class TestCheckpointConfigValidation:

    def test_rejects_mismatched_fuse_depth(self, tmp_path):
        """Changing fuse_depth between runs raises ValueError."""
        ckpt_path = str(tmp_path / "test.ckpt.json")
        policy = jnp.zeros(100, dtype=jnp.float32)
        actions = jnp.arange(50, dtype=jnp.int16)
        key = jax.random.PRNGKey(42)

        stack = [LevelState(
            level=1, iteration=3, sub_search=0,
            policy=policy, best_score=5.0,
            best_length=50, best_actions=actions, key=key,
        )]
        save_config = {"num_levels": 3, "fuse_depth": 2, "seed": 42, "max_moves": 180}
        save_checkpoint_v2(ckpt_path, stack, save_config, elapsed_s=50.0)

        load_config = {"num_levels": 3, "fuse_depth": 1, "seed": 42, "max_moves": 180}
        with pytest.raises(ValueError, match="fuse_depth"):
            load_checkpoint(ckpt_path, load_config)

    def test_rejects_mismatched_seed(self, tmp_path):
        """Changing seed between runs raises ValueError."""
        ckpt_path = str(tmp_path / "test.ckpt.json")
        policy = jnp.zeros(100, dtype=jnp.float32)
        actions = jnp.arange(50, dtype=jnp.int16)
        key = jax.random.PRNGKey(42)

        stack = [LevelState(
            level=1, iteration=3, sub_search=0,
            policy=policy, best_score=5.0,
            best_length=50, best_actions=actions, key=key,
        )]
        config = {"num_levels": 2, "fuse_depth": 1, "seed": 42, "max_moves": 180}
        save_checkpoint_v2(ckpt_path, stack, config, elapsed_s=50.0)

        bad_config = {"num_levels": 2, "fuse_depth": 1, "seed": 99, "max_moves": 180}
        with pytest.raises(ValueError, match="seed"):
            load_checkpoint(ckpt_path, bad_config)


class TestCheckpointPath:

    def test_derives_from_jsonl(self):
        assert checkpoint_path_from_log("run.jsonl") == "run.ckpt.json"

    def test_derives_from_other(self):
        assert checkpoint_path_from_log("run.log") == "run.log.ckpt.json"


class TestPolicyPrecision:

    def test_policy_survives_the_round_trip_bit_for_bit(self, tmp_path):
        """Every float32 weight reloads exactly as it was written.

        A policy is a vector of Gibbs logits. Any loss here perturbs the
        sampling distribution, and one flipped move is enough to send a
        resumed run down a different trajectory than the one it interrupted.
        Values are chosen adversarially: mantissas that no short decimal
        representation captures, plus the exponent extremes.
        """
        small, large = jax.random.split(jax.random.PRNGKey(0))
        weights = jnp.concatenate([
            jax.random.normal(small, (2000,), dtype=jnp.float32) * 0.1,
            jax.random.normal(large, (2000,), dtype=jnp.float32) * 50.0,
            jnp.array([0.0, -0.0, 1e-45, -1e-45, 3.4e38, -3.4e38],
                      dtype=jnp.float32),
        ])
        path = str(tmp_path / "precision.ckpt.json")
        config = {"num_levels": 1, "seed": 1, "max_moves": 180}
        save_checkpoint_v2(
            path,
            [LevelState(level=1, iteration=0, sub_search=0, policy=weights,
                        best_score=0.0, best_length=0,
                        best_actions=jnp.full(180, -1, dtype=jnp.int16),
                        key=jax.random.PRNGKey(0))],
            config, elapsed_s=1.0,
        )
        reloaded = load_checkpoint(path, config).stack[0].policy
        # Compared as bits, not as floats: `!=` reads -0.0 and 0.0 as equal,
        # which would wave through a sign flip on the zeros this test
        # deliberately includes.
        mismatched = int(jnp.sum(reloaded.view(jnp.int32) != weights.view(jnp.int32)))
        assert mismatched == 0, f"{mismatched}/{weights.size} weights changed"
