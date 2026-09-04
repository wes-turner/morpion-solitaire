"""Tests for nrpa.orchestrator."""

import json
import os

import jax
import jax.numpy as jnp
import pytest

import morpion
from morpion.rendering import RenderMode

from nrpa.checkpoint import (
    LevelState,
    checkpoint_path_from_log,
    load_checkpoint,
    save_checkpoint_v2,
)
from nrpa.orchestrator import run_levels
from nrpa.search import LevelSpec
from nrpa.trajectory import Trajectory


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=RenderMode.DISABLED)


MAX_MOVES = 180


def _ls(iters, width=1, **kw):
    """Helper to create a LevelSpec."""
    return LevelSpec(iters=iters, width=width, **kw)


class TestRunLevels:

    def test_basic_serial(self, env):
        """Serial 2-level search produces a valid result."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert isinstance(traj, Trajectory)
        assert float(traj.score) > 0
        assert int(traj.length) > 0

    def test_single_level(self, env):
        """Single-level search works."""
        traj = run_levels(
            level_specs=[_ls(5)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_with_outer_width(self, env):
        """Outer width > 1 produces valid results."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(2, 4)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_with_inner_width(self, env):
        """Inner width > 1 produces valid results."""
        traj = run_levels(
            level_specs=[_ls(3, 4), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_multi_width(self, env):
        """Width > 1 at multiple levels."""
        traj = run_levels(
            level_specs=[_ls(2, 4), _ls(2, 2), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_deterministic(self, env):
        """Same seed produces same result."""
        t1 = run_levels(
            level_specs=[_ls(3), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        t2 = run_levels(
            level_specs=[_ls(3), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(t1.score) == float(t2.score)
        assert int(t1.length) == int(t2.length)

    def test_env_auto_created(self):
        """env=None creates one automatically."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(2)],
            seed=42, board_size=23, max_moves=MAX_MOVES,
        )
        assert float(traj.score) > 0

    def test_verbose_prints(self, env, capsys):
        """verbose=True produces output."""
        run_levels(
            level_specs=[_ls(3), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
            verbose=True,
        )
        captured = capsys.readouterr()
        assert "Done." in captured.out
        assert "r/s" in captured.out


class TestAdvantage:

    def test_advantage_inner_level(self, env):
        """Advantage at inner level produces valid results."""
        traj = run_levels(
            level_specs=[_ls(2, 4, adapt="advantage"), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_advantage_outer_level(self, env):
        """Advantage at outer level produces valid results."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(2, 4, adapt="advantage")],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0


class TestSoftmax:

    def test_softmax_inner_level(self, env):
        """Softmax at inner level produces valid results."""
        traj = run_levels(
            level_specs=[_ls(2, 4, adapt="softmax"), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_softmax_outer_level(self, env):
        """Softmax at outer level produces valid results."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(2, 4, adapt="softmax", beta=2.0)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0


class TestGamma:

    def test_gamma_zero(self, env):
        """gamma=0 (frozen) at outer level."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(2, adapt="best", gamma=0.0)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_gamma_half(self, env):
        """gamma=0.5 at outer level."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(2, adapt="best", gamma=0.5)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0


class TestMixedConfigs:

    def test_advantage_l1_best_l2(self, env):
        """advantage at L1, best at L2."""
        traj = run_levels(
            level_specs=[
                _ls(3, 4, adapt="advantage"),
                _ls(2),
            ],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_softmax_advantage_levels(self, env):
        """softmax + advantage at different levels."""
        traj = run_levels(
            level_specs=[
                _ls(2, 4, adapt="softmax"),
                _ls(2, 2, adapt="advantage"),
                _ls(2),
            ],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0


class TestOuterPeelOffEdgeCases:
    """Edge-case tests for the peel-off in the orchestrator outer loop."""

    @pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
    def test_outer_iters_1(self, env, adapt_mode):
        """Outer level with advantage/softmax and iters=1."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(1, 4, adapt=adapt_mode)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    @pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
    def test_outer_iters_2(self, env, adapt_mode):
        """Outer level with advantage/softmax and iters=2."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(2, 4, adapt=adapt_mode)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0


class TestParselevels:

    def test_basic_format(self):
        """Default specs parse correctly."""
        from nrpa.run_nrpa import _parse_levels
        specs = _parse_levels("20x64,20x8,20")
        assert len(specs) == 3
        assert specs[0] == _ls(20, 64)
        assert specs[1] == _ls(20, 8)
        assert specs[2] == _ls(20)

    def test_adapt_mode(self):
        """Adapt mode parses correctly."""
        from nrpa.run_nrpa import _parse_levels
        specs = _parse_levels("20x100:advantage,20x10,5")
        assert specs[0] == _ls(20, 100, adapt="advantage")
        assert specs[1] == _ls(20, 10)
        assert specs[2] == _ls(5)

    def test_softmax_with_modifiers(self):
        """Softmax with gamma and beta modifiers."""
        from nrpa.run_nrpa import _parse_levels
        specs = _parse_levels("20x8:softmax:g0.5:b2.0")
        assert specs[0] == _ls(20, 8, adapt="softmax", gamma=0.5, beta=2.0)

    def test_gamma_only(self):
        """Gamma modifier without explicit adapt mode."""
        from nrpa.run_nrpa import _parse_levels
        specs = _parse_levels("20:g0.5,20,5")
        assert specs[0] == _ls(20, adapt="best", gamma=0.5)

    def test_combined_left_right_modifiers(self):
        """Modifiers can appear on either side of x."""
        from nrpa.run_nrpa import _parse_levels
        specs = _parse_levels("20:advantage:g0.8x10:b2.0")
        assert specs[0] == _ls(20, 10, adapt="advantage", gamma=0.8, beta=2.0)

    def test_invalid_gamma_range(self):
        """gamma outside [0,1] raises error."""
        import argparse
        from nrpa.run_nrpa import _parse_levels
        with pytest.raises(argparse.ArgumentTypeError, match="gamma"):
            _parse_levels("20:g1.5")

    def test_invalid_adapt_mode(self):
        """Unknown adapt mode raises error."""
        import argparse
        from nrpa.run_nrpa import _parse_levels
        with pytest.raises(argparse.ArgumentTypeError, match="Unknown modifier"):
            _parse_levels("20x10:fedavg")

    def test_alpha_modifier(self):
        """Alpha modifier parses correctly."""
        from nrpa.run_nrpa import _parse_levels
        specs = _parse_levels("20x10:a2.0,5")
        assert specs[0] == _ls(20, 10, alpha=2.0)
        assert specs[1] == _ls(5)
        assert specs[1].alpha is None

    def test_alpha_with_gamma(self):
        """Alpha + gamma modifiers together."""
        from nrpa.run_nrpa import _parse_levels
        specs = _parse_levels("20x10:advantage:g0.5:a1.5")
        assert specs[0] == LevelSpec(
            iters=20, width=10, adapt="advantage", gamma=0.5, alpha=1.5
        )

    def test_invalid_alpha(self):
        """Non-numeric alpha raises error."""
        import argparse
        from nrpa.run_nrpa import _parse_levels
        with pytest.raises(argparse.ArgumentTypeError, match="alpha"):
            _parse_levels("20:axyz")


class TestEarlyKill:
    """Tests for the timeout_s early-kill feature in run_levels."""

    def test_early_kill_fires(self, env, tmp_path):
        """With a tiny timeout, early-kill should terminate before all iters."""
        log_file = str(tmp_path / "early.jsonl")
        traj = run_levels(
            level_specs=[_ls(3), _ls(100)],  # 100 outer iters
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
            timeout_s=0.001,  # absurdly small
        )
        # Should still produce a valid trajectory
        assert float(traj.score) > 0

        # Read the JSONL log and check the final entry
        import json
        entries = []
        with open(log_file) as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))

        final = entries[-1]
        assert final["final"] is True
        assert final["meta"].get("early_killed") is True
        assert "estimated_total_elapsed_s" in final["meta"]
        assert isinstance(final["meta"]["estimated_total_elapsed_s"], float)
        # Should have completed fewer than 100 outer iters
        non_final = [e for e in entries if not e.get("final")]
        assert len(non_final) < 100

    def test_no_early_kill_when_timeout_large(self, env, tmp_path):
        """With a large timeout, all iterations should complete normally."""
        log_file = str(tmp_path / "normal.jsonl")
        traj = run_levels(
            level_specs=[_ls(3), _ls(3)],  # only 3 outer iters
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
            timeout_s=9999,  # effectively infinite
        )
        assert float(traj.score) > 0

        import json
        with open(log_file) as f:
            lines = [json.loads(l) for l in f if l.strip()]

        final = lines[-1]
        assert final["final"] is True
        assert final["meta"].get("early_killed") is not True

    def test_no_early_kill_when_timeout_none(self, env, tmp_path):
        """With timeout_s=None, early-kill is disabled."""
        log_file = str(tmp_path / "notimeout.jsonl")
        traj = run_levels(
            level_specs=[_ls(3), _ls(3)],
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
            timeout_s=None,
        )
        assert float(traj.score) > 0

        import json
        with open(log_file) as f:
            lines = [json.loads(l) for l in f if l.strip()]

        final = lines[-1]
        assert final["final"] is True
        assert final["meta"].get("early_killed") is not True

    def test_early_kill_outer_iters_lte_2(self, env, tmp_path):
        """With outer_iters <= 2, early-kill can't fire (needs i >= 1)."""
        log_file = str(tmp_path / "short.jsonl")
        traj = run_levels(
            level_specs=[_ls(3), _ls(2)],  # only 2 outer iters
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
            timeout_s=0.001,
        )
        assert float(traj.score) > 0

        import json
        with open(log_file) as f:
            lines = [json.loads(l) for l in f if l.strip()]

        final = lines[-1]
        assert final["final"] is True
        # With only 2 iters, iteration 1 is the last, so `remaining` is 0 and
        # the estimate reduces to `elapsed`. The run still finishes either
        # way: the check happens after the final iteration has already run,
        # so breaking out of the loop costs nothing.
        non_final = [e for e in lines if not e.get("final")]
        assert len(non_final) == 2  # both iters ran

    def test_early_killed_rollout_count(self, env, tmp_path):
        """Early-killed final entry should report actual rollouts, not planned."""
        log_file = str(tmp_path / "rollouts.jsonl")
        specs = [_ls(3), _ls(50)]
        run_levels(
            level_specs=specs,
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
            timeout_s=0.001,
        )

        import json
        with open(log_file) as f:
            lines = [json.loads(l) for l in f if l.strip()]

        final = lines[-1]
        if final["meta"].get("early_killed"):
            # Actual rollouts should be less than planned total
            import math
            planned = math.prod(s.iters * s.width for s in specs)
            assert final["total_rollouts"] < planned


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _make_config(seed=42, board_size=32, max_moves=180, levels=None):
    """Build a config dict matching what run_levels produces."""
    if levels is None:
        levels = [
            {"n": 3, "p": 1, "adapt": "best", "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
            {"n": 5, "p": 1, "adapt": "best", "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
        ]
    return {
        "num_levels": len(levels),
        "levels": levels,
        "seed": seed,
        "board_size": board_size,
        "max_moves": max_moves,
    }


def _write_checkpoint(tmp_path, config, num_lines, outer_iter=1,
                       filename="test.ckpt.json", elapsed_s=None):
    """Create a checkpoint file with valid default state."""
    path = str(tmp_path / filename)
    policy = jnp.zeros(num_lines, dtype=jnp.float32)
    key = jax.random.PRNGKey(0)
    best_actions = jnp.full(config["max_moves"], -1, dtype=jnp.int16)
    if elapsed_s is None:
        elapsed_s = outer_iter * 1.0
    save_checkpoint_v2(
        path,
        stack=[
            LevelState(
                level=config["num_levels"],
                iteration=outer_iter,
                sub_search=0,
                policy=policy,
                best_score=0.0,
                best_length=0,
                best_actions=best_actions,
                key=key,
            )
        ],
        config=config,
        elapsed_s=elapsed_s,
        iter_0_elapsed=1.0,
    )
    return path


# ---------------------------------------------------------------------------
# Checkpoint unit tests
# ---------------------------------------------------------------------------

class TestCheckpointPath:

    def test_jsonl_extension(self):
        """Strips .jsonl and appends .ckpt.json."""
        assert checkpoint_path_from_log("/tmp/run.jsonl") == "/tmp/run.ckpt.json"

    def test_other_extension(self):
        """Non-.jsonl path gets .ckpt.json appended."""
        assert checkpoint_path_from_log("/tmp/run.log") == "/tmp/run.log.ckpt.json"

    def test_nested_path(self):
        """Works with deeply nested paths."""
        result = checkpoint_path_from_log("/a/b/c/trial_42.jsonl")
        assert result == "/a/b/c/trial_42.ckpt.json"


class TestCheckpointSaveLoad:

    def test_load_missing_returns_none(self, tmp_path):
        """Returns None when no checkpoint file exists."""
        config = _make_config()
        result = load_checkpoint(str(tmp_path / "nope.ckpt.json"), config)
        assert result is None

    def test_config_mismatch_seed(self, env, tmp_path):
        """Raises ValueError when seed differs."""
        config_42 = _make_config(seed=42)
        path = _write_checkpoint(tmp_path, config_42, env.cache.num_lines)

        config_99 = _make_config(seed=99)
        with pytest.raises(ValueError, match="seed"):
            load_checkpoint(path, config_99)

    def test_config_mismatch_level_n(self, env, tmp_path):
        """Raises ValueError when level iters differ."""
        levels_a = [
            {"n": 3, "p": 1, "adapt": "best", "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
            {"n": 5, "p": 1, "adapt": "best", "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
        ]
        levels_b = [
            {"n": 3, "p": 1, "adapt": "best", "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
            {"n": 10, "p": 1, "adapt": "best", "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
        ]
        config_a = _make_config(levels=levels_a)
        path = _write_checkpoint(tmp_path, config_a, env.cache.num_lines)

        config_b = _make_config(levels=levels_b)
        with pytest.raises(ValueError, match="mismatch"):
            load_checkpoint(path, config_b)

    def test_config_mismatch_level_count(self, env, tmp_path):
        """Raises ValueError when number of levels differs."""
        levels_2 = [
            {"n": 3, "p": 1, "adapt": "best", "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
            {"n": 5, "p": 1, "adapt": "best", "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
        ]
        levels_3 = levels_2 + [
            {"n": 2, "p": 1, "adapt": "best", "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
        ]
        config_2 = _make_config(levels=levels_2)
        path = _write_checkpoint(tmp_path, config_2, env.cache.num_lines)

        config_3 = _make_config(levels=levels_3)
        with pytest.raises(ValueError, match="num_levels"):
            load_checkpoint(path, config_3)

    def test_atomic_write_no_tmp(self, env, tmp_path):
        """After save, .tmp file does not linger."""
        config = _make_config()
        path = _write_checkpoint(tmp_path, config, env.cache.num_lines)
        assert os.path.exists(path)
        assert not os.path.exists(path + ".tmp")


# ---------------------------------------------------------------------------
# Checkpoint integration tests (run through run_levels)
# ---------------------------------------------------------------------------

class TestCheckpointIntegration:

    def test_cleanup_on_completion(self, env, tmp_path):
        """Checkpoint is marked completed after normal completion."""
        log_file = str(tmp_path / "test.jsonl")
        ckpt_file = str(tmp_path / "test.ckpt.json")
        run_levels(
            level_specs=[_ls(3), _ls(3)],
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
        )
        assert os.path.exists(log_file)
        assert os.path.exists(ckpt_file)
        with open(ckpt_file) as f:
            sentinel = json.load(f)
        assert sentinel == {"completed": True}

    def test_no_checkpoint_flag(self, env, tmp_path):
        """checkpoint=False produces no checkpoint file."""
        log_file = str(tmp_path / "test.jsonl")
        ckpt_file = str(tmp_path / "test.ckpt.json")
        run_levels(
            level_specs=[_ls(3), _ls(3)],
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
            checkpoint=False,
        )
        assert not os.path.exists(ckpt_file)

    def test_no_checkpoint_without_log_file(self, env):
        """Without log_file, checkpoint=True is silently a no-op."""
        traj = run_levels(
            level_specs=[_ls(3), _ls(3)],
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=None,
            checkpoint=True,
        )
        assert float(traj.score) > 0

    def test_resume_from_checkpoint(self, env, tmp_path):
        """Resume from checkpoint appends to JSONL with continuous iters."""
        log_file = str(tmp_path / "resume.jsonl")
        config = _make_config()

        # Simulate previous partial run: 1 JSONL entry for iter 0
        dummy = {"config": config, "meta": {}, "outer_iter": 1,
                 "best_score": 50.0, "cand_score": 50.0,
                 "elapsed_s": 1.0, "rollouts_so_far": 3}
        with open(log_file, "w") as f:
            f.write(json.dumps(dummy) + "\n")

        # Create checkpoint at outer_iter=1 (resume from iter 1)
        _write_checkpoint(tmp_path, config, env.cache.num_lines,
                          outer_iter=1, filename="resume.ckpt.json")

        traj = run_levels(
            level_specs=[_ls(3), _ls(5)],
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
        )

        assert float(traj.score) > 0
        # Checkpoint marked completed (not deleted — FUSE workaround)
        ckpt_file = str(tmp_path / "resume.ckpt.json")
        with open(ckpt_file) as f:
            assert json.load(f) == {"completed": True}

        entries = []
        with open(log_file) as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))

        # 1 original + 4 resumed iters (2,3,4,5) + 1 final = 6
        assert len(entries) == 6

        # Original entry preserved (appended, not overwritten)
        assert entries[0]["outer_iter"] == 1

        # Resumed entries have continuous iteration numbers
        for j, expected in enumerate([2, 3, 4, 5], start=1):
            assert entries[j]["outer_iter"] == expected

        # Final entry
        assert entries[-1].get("final") is True
        assert entries[-1]["best_score"] > 0

    def test_resume_verbose_message(self, env, tmp_path, capsys):
        """Resume prints 'resuming from iter' message."""
        log_file = str(tmp_path / "verbose.jsonl")
        config = _make_config()

        with open(log_file, "w") as f:
            f.write(json.dumps({"outer_iter": 1}) + "\n")

        _write_checkpoint(tmp_path, config, env.cache.num_lines,
                          outer_iter=1, filename="verbose.ckpt.json")

        run_levels(
            level_specs=[_ls(3), _ls(5)],
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file, verbose=True,
        )
        captured = capsys.readouterr()
        assert "resuming from iter 1/5" in captured.out

    def test_resume_elapsed_cumulative(self, env, tmp_path):
        """Resumed run reports cumulative elapsed time."""
        log_file = str(tmp_path / "elapsed.jsonl")
        config = _make_config()

        with open(log_file, "w") as f:
            f.write(json.dumps({"outer_iter": 1}) + "\n")

        # Checkpoint claims 100s of prior elapsed time
        _write_checkpoint(tmp_path, config, env.cache.num_lines,
                          outer_iter=1, filename="elapsed.ckpt.json",
                          elapsed_s=100.0)

        run_levels(
            level_specs=[_ls(3), _ls(5)],
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
        )

        entries = []
        with open(log_file) as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))

        final = entries[-1]
        # total_elapsed_s must include the 100s from before the checkpoint
        assert final["total_elapsed_s"] >= 100.0

    def test_config_mismatch_via_run_levels(self, env, tmp_path):
        """Mismatched checkpoint config raises ValueError through run_levels."""
        log_file = str(tmp_path / "mismatch.jsonl")

        # Create checkpoint with seed=42 config
        config_42 = _make_config(seed=42)
        _write_checkpoint(tmp_path, config_42, env.cache.num_lines,
                          filename="mismatch.ckpt.json")

        # Run with seed=99 -> config mismatch -> ValueError
        with pytest.raises(ValueError, match="seed"):
            run_levels(
                level_specs=[_ls(3), _ls(5)],
                seed=99, max_moves=MAX_MOVES, env=env,
                log_file=log_file,
            )

    def test_early_kill_preserves_checkpoint(self, env, tmp_path):
        """Early-killed run preserves checkpoint for future resume."""
        log_file = str(tmp_path / "earlykill.jsonl")
        ckpt_file = str(tmp_path / "earlykill.ckpt.json")
        run_levels(
            level_specs=[_ls(3), _ls(100)],  # 100 outer iters
            seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
            timeout_s=0.001,
        )
        assert os.path.exists(ckpt_file)
        with open(ckpt_file) as f:
            ckpt = json.load(f)
        # Real checkpoint, not a completed sentinel
        assert ckpt["checkpoint_version"] == 2
        assert ckpt["stack"]
        assert "iteration" in ckpt["stack"][0]
        assert ckpt.get("completed") is not True
