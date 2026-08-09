"""Tests for auto-chunking logic in nrpa.orchestrator."""

import json
from unittest.mock import MagicMock, patch

import pytest

import morpion
from morpion.rendering import RenderMode

from nrpa.orchestrator import auto_chunk_specs, run_levels
from nrpa.search import LevelSpec


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=RenderMode.DISABLED)


MAX_MOVES = 180
ALPHA = 1.0


def _ls(iters, width=1, **kw):
    """Helper to create a LevelSpec."""
    return LevelSpec(iters=iters, width=width, **kw)


class TestAutoChunkTriggering:

    def test_no_chunking_when_fits(self, env):
        """Large budget: no chunking needed."""
        sub_specs = [_ls(3, 4)]
        new_specs, chunked = auto_chunk_specs(
            sub_specs, outer_width=1, env=env, alpha=ALPHA,
            max_moves=MAX_MOVES, gpu_bytes=100 * 1024**3,  # 100 GiB
        )
        assert not chunked
        assert new_specs[0].chunk_size is None

    def test_chunking_fires_when_over_budget(self, env):
        """Tiny budget: chunking should fire."""
        sub_specs = [_ls(3, 4)]
        new_specs, chunked = auto_chunk_specs(
            sub_specs, outer_width=1, env=env, alpha=ALPHA,
            max_moves=MAX_MOVES, gpu_bytes=1,  # 1 byte — impossibly small
        )
        assert chunked
        widest = max(new_specs, key=lambda s: s.width)
        assert widest.chunk_size is not None
        assert widest.chunk_size < widest.width

    def test_chunking_picks_widest_level(self, env):
        """With multiple levels, chunk the widest."""
        sub_specs = [_ls(3, 4), _ls(2, 100), _ls(5)]
        new_specs, chunked = auto_chunk_specs(
            sub_specs, outer_width=1, env=env, alpha=ALPHA,
            max_moves=MAX_MOVES, gpu_bytes=1,
        )
        assert chunked
        # The spec with width=100 should be chunked
        assert new_specs[1].chunk_size is not None
        assert new_specs[1].chunk_size < 100
        # Others should be untouched
        assert new_specs[0].chunk_size is None
        assert new_specs[2].chunk_size is None

    def test_chunk_size_is_valid_divisor(self, env):
        """After auto-chunking, width % chunk_size == 0."""
        sub_specs = [_ls(3, 100)]
        new_specs, chunked = auto_chunk_specs(
            sub_specs, outer_width=1, env=env, alpha=ALPHA,
            max_moves=MAX_MOVES, gpu_bytes=1,
        )
        if chunked:
            for s in new_specs:
                if s.chunk_size is not None:
                    assert s.width % s.chunk_size == 0


class TestAutoChunkLogging:

    def test_chunking_logged_to_jsonl(self, env, tmp_path):
        """When auto-chunking fires, log entries contain auto_chunk metadata."""
        log_file = str(tmp_path / "chunked.jsonl")
        # Use a very tiny gpu_bytes via monkey-patching
        mock_stats = {"bytes_limit": 1}
        mock_device = MagicMock()
        mock_device.memory_stats.return_value = mock_stats

        with patch("nrpa.orchestrator.jax.local_devices", return_value=[mock_device]):
            run_levels(
                level_specs=[_ls(3, 4), _ls(2)],
                seed=42, max_moves=MAX_MOVES, env=env,
                log_file=log_file,
            )

        with open(log_file) as f:
            entries = [json.loads(line) for line in f if line.strip()]

        # At least one entry should have auto_chunked in config
        configs_with_chunk = [
            e for e in entries if e.get("config", {}).get("auto_chunked")
        ]
        assert len(configs_with_chunk) > 0
        # The auto_chunk_info should contain chunk_size
        info = configs_with_chunk[0]["config"]["auto_chunk_info"]
        assert "chunk_size" in info
        assert "width" in info

    def test_no_chunking_logged_when_fits(self, env, tmp_path):
        """When memory fits, no auto_chunked key in config."""
        log_file = str(tmp_path / "normal.jsonl")
        mock_stats = {"bytes_limit": 100 * 1024**3}
        mock_device = MagicMock()
        mock_device.memory_stats.return_value = mock_stats

        with patch("nrpa.orchestrator.jax.local_devices", return_value=[mock_device]):
            run_levels(
                level_specs=[_ls(3, 4), _ls(2)],
                seed=42, max_moves=MAX_MOVES, env=env,
                log_file=log_file,
            )

        with open(log_file) as f:
            entries = [json.loads(line) for line in f if line.strip()]

        for e in entries:
            assert e.get("config", {}).get("auto_chunked") is not True


class TestAutoChunkWithAdaptModes:

    @pytest.mark.parametrize("adapt", ["best", "advantage", "softmax"])
    def test_auto_chunk_with_adapt(self, env, adapt):
        """Auto-chunking produces a valid result for each adapt mode."""
        sub_specs = [_ls(3, 4, adapt=adapt)]
        new_specs, _ = auto_chunk_specs(
            sub_specs, outer_width=1, env=env, alpha=ALPHA,
            max_moves=MAX_MOVES, gpu_bytes=1,
        )
        # Verify specs are structurally valid
        for s in new_specs:
            if s.chunk_size is not None:
                assert s.chunk_size >= 1
                assert s.width % s.chunk_size == 0


class TestAutoChunkEdgeCases:

    def test_single_level_no_sub_specs(self, env):
        """run_levels with 1 level: auto-chunking should be a no-op."""
        # 1-level config has empty sub_specs
        new_specs, chunked = auto_chunk_specs(
            [], outer_width=1, env=env, alpha=ALPHA,
            max_moves=MAX_MOVES, gpu_bytes=1,
        )
        assert not chunked
        assert new_specs == []

    def test_all_width_one(self, env):
        """All levels with width=1: nothing to chunk."""
        sub_specs = [_ls(3, 1), _ls(5, 1)]
        new_specs, chunked = auto_chunk_specs(
            sub_specs, outer_width=1, env=env, alpha=ALPHA,
            max_moves=MAX_MOVES, gpu_bytes=1,
        )
        # Width=1 levels can't be chunked
        assert not chunked
        for s in new_specs:
            assert s.chunk_size is None

    def test_prime_width(self, env):
        """Prime width (821): largest_divisor may return 1."""
        sub_specs = [_ls(2, 821)]
        new_specs, chunked = auto_chunk_specs(
            sub_specs, outer_width=1, env=env, alpha=ALPHA,
            max_moves=MAX_MOVES, gpu_bytes=1,
        )
        if chunked:
            cs = new_specs[0].chunk_size
            assert cs >= 1
            assert 821 % cs == 0
            # For a prime, chunk_size is either 1 or 821
            assert cs in (1, 821)
