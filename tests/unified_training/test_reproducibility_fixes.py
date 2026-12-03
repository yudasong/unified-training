# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Regression tests for paper reproducibility fixes on fix/paper-reproducibility."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from unified_training.config_validation import resolve_anchor_loss, validate_strict_batch_capacity
from unified_training.episodes import RoundWriter
from unified_training.rollout_common import rollout_request_seeds

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        env[key.strip()] = val.strip().strip('"').strip("'")
    return env


def test_strict_batch_capacity_rejects_undersized_window_and_accepts_fixed_layouts():
    # Old broken colocated2 config: 2 gen ranks x 8 prompts x 16 = 256 < 512 when window=2
    broken = {
        "UNIFIED_GEN_WORLD": "2",
        "UNIFIED_CHUNK": "8",
        "UNIFIED_G": "16",
    }
    with pytest.raises(ValueError, match="UNIFIED_CHUNK=16"):
        validate_strict_batch_capacity(
            broken,
            gbs=512,
            strict_policy_age=True,
            without_replacement=True,
            recency_window=2,
            generator_world=2,
            anchor_mode="add",
        )
    # Explicit override permits intentional within-step reuse
    assert (
        validate_strict_batch_capacity(
            {**broken, "UNIFIED_ALLOW_WITHIN_STEP_REUSE": "1"},
            gbs=512,
            strict_policy_age=True,
            without_replacement=True,
            recency_window=2,
            generator_world=2,
            anchor_mode="add",
        )
        == 1
    )

    # Every checked-in controlled layout must pass with 512 fresh rows/step
    common = _parse_env_file(REPO_ROOT / "experiments/controlled/configs/common.env")
    for layout_name in ("colocated1", "colocated2", "colocated4", "split8"):
        layout = _parse_env_file(REPO_ROOT / f"experiments/controlled/configs/layout/{layout_name}.env")
        merged = {**common, **layout}
        gen_world = len(merged["UNIFIED_GENERATOR_GPU_IDS"].split(","))
        merged["UNIFIED_GEN_WORLD"] = str(gen_world)
        min_rows = validate_strict_batch_capacity(
            merged,
            gbs=int(merged["UNIFIED_GBS"]),
            strict_policy_age=merged["UNIFIED_STRICT_POLICY_AGE"] == "1",
            without_replacement=merged["UNIFIED_WITHOUT_REPLACEMENT"] == "1",
            recency_window=int(merged["UNIFIED_RECENCY_WINDOW"]),
            generator_world=gen_world,
            anchor_mode="add",
        )
        assert min_rows == 512, layout_name


def test_resolve_anchor_loss_defaults_to_pooled_eq2():
    assert resolve_anchor_loss({}, anchor_mode="add", has_anchors=True) == ("pooled", None)
    assert resolve_anchor_loss({"UNIFIED_ANCHOR_LOSS": ""}, anchor_mode="add", has_anchors=True) == ("pooled", None)
    assert resolve_anchor_loss({"UNIFIED_SEP_SFT_ALPHA": "0.5"}, anchor_mode="add", has_anchors=True) == ("sft", 0.5)
    assert resolve_anchor_loss({"UNIFIED_ANCHOR_LOSS": "sft"}, anchor_mode="add", has_anchors=True) == ("sft", 1.0)


def test_rollout_request_seeds_deterministic_and_world_invariant():
    assert rollout_request_seeds(None, global_chunk=0, group_ids=[1, 2], n=4, repeat_prompts=True) is None
    s1 = rollout_request_seeds(1234, global_chunk=3, group_ids=[10, 20], n=4, repeat_prompts=True)
    s2 = rollout_request_seeds(1234, global_chunk=3, group_ids=[10, 20], n=4, repeat_prompts=True)
    assert s1 == s2 and len(s1) == 8 and len(set(s1)) == 8
    assert all(0 <= x < 2**31 for x in s1)
    grouped = rollout_request_seeds(1234, global_chunk=3, group_ids=[10, 20], n=4, repeat_prompts=False)
    assert len(grouped) == 2 and len(set(grouped)) == 2
    with pytest.raises(ValueError, match="non-negative"):
        rollout_request_seeds(-1, global_chunk=0, group_ids=[1], n=2, repeat_prompts=True)


def test_non_strict_auto_rescan_disabled_and_allowed_round_keys(tmp_path):
    from unified_training.dataset import StreamingEpisodeDataset
    from unified_training.hf_trainer import _micro_rows

    def write_round(root: Path, rank: int, batch: int) -> str:
        name = f"gr{rank:02d}-b{batch:07d}-q{batch * 2 + rank:09d}"
        writer = RoundWriter(root / name)
        for ep in range(256):
            ident = batch * 1024 + rank * 256 + ep + 10
            writer.add(
                np.array([ident, 2, 3], dtype=np.int32),
                np.array([0, 1, 1], dtype=np.float32),
                prompt_len=1, reward=1, weight=1, policy_version=0, group_id=ep // 16,
            )
        writer.finalize({"generator_rank": rank, "generator_world": 2, "policy_version": 0})
        return name

    root = tmp_path / "rounds"
    root.mkdir()
    write_round(root, 0, 0)
    write_round(root, 1, 0)

    r0 = StreamingEpisodeDataset(
        [str(root)], seq_length=8, total_samples=4096, seed=1234, rescan_every=16,
        recency_window=2, without_replacement=True, auto_rescan=False,
    )
    r1 = StreamingEpisodeDataset(
        [str(root)], seq_length=8, total_samples=4096, seed=1234, rescan_every=16,
        recency_window=2, without_replacement=True, auto_rescan=False,
    )
    # Publish batch 1 on disk while fetching; auto_rescan=False prevents mid-batch pool mutation
    n0 = write_round(root, 0, 1)
    n1 = write_round(root, 1, 1)
    d0_before = r0.eligible_digest
    ids0 = [int(r["tokens"][0]) for m in range(32) for r in _micro_rows(r0, base=0, micro=m, world=2, rank=0, mbs=8)]
    ids1 = [int(r["tokens"][0]) for m in range(32) for r in _micro_rows(r1, base=0, micro=m, world=2, rank=1, mbs=8)]
    assert r0.eligible_digest == d0_before == r1.eligible_digest
    assert len(set(ids0 + ids1)) == 512

    # Collective intersection: only fold n0 first, leaving n1 deferred for later
    assert set(r0.scan_new_round_keys()) == {(0, n0), (0, n1)}
    r0.rescan(allowed_round_keys=r0._seen_round_keys | {(0, n0)})
    r1.rescan(allowed_round_keys=r1._seen_round_keys | {(0, n0)})
    assert r0.eligible_digest == r1.eligible_digest
    # Deferred round n1 is still discoverable and folds cleanly next step
    assert r0.scan_new_round_keys() == [(0, n1)]
    r0.rescan(allowed_round_keys=r0._seen_round_keys | {(0, n1)})
    r1.rescan(allowed_round_keys=r1._seen_round_keys | {(0, n1)})
    assert r0.eligible_digest == r1.eligible_digest
    ids0_b1 = [int(r["tokens"][0]) for m in range(32) for r in _micro_rows(r0, base=512, micro=m, world=2, rank=0, mbs=8)]
    ids1_b1 = [int(r["tokens"][0]) for m in range(32) for r in _micro_rows(r1, base=512, micro=m, world=2, rank=1, mbs=8)]
    assert len(set(ids0_b1 + ids1_b1)) == 512
    assert min(ids0_b1 + ids1_b1) >= 1024


def test_fetch_fresh_batch_waits_for_min_pool_rows(tmp_path):
    import torch
    from unified_training.dataset import StreamingEpisodeDataset
    from unified_training.freshness_batch import fetch_fresh_batch

    def write_round(root: Path, rank: int, batch: int) -> None:
        writer = RoundWriter(root / f"gr{rank:02d}-b{batch:07d}-q{batch * 2 + rank:09d}")
        for ep in range(128):
            writer.add(
                np.array([batch * 512 + rank * 128 + ep + 10, 2, 3], dtype=np.int32),
                np.array([0, 1, 1], dtype=np.float32),
                prompt_len=1, reward=1, weight=1, policy_version=1, group_id=ep // 16,
            )
        writer.finalize({"generator_rank": rank, "generator_world": 2, "policy_version": 1})

    root = tmp_path / "rounds"
    root.mkdir()
    write_round(root, 0, 0)
    write_round(root, 1, 0)  # only 256 rows total (< 512)
    ds = StreamingEpisodeDataset(
        [str(root)], seq_length=8, total_samples=4096, seed=1234,
        recency_window=4, max_policy_age_steps=1, strict_policy_age=True,
        initial_trainer_step=1, without_replacement=True,
    )
    waited = []

    def on_wait():
        waited.append(1)
        write_round(root, 0, 1)
        write_round(root, 1, 1)  # now 512 fresh rows total

    rows, blocked = fetch_fresh_batch(
        ds, lambda: [[ds[i] for i in range(512)]],
        step=1, max_age=1, device=torch.device("cpu"),
        timeout_seconds=5, poll_seconds=0.001,
        on_wait=on_wait, min_pool_rows=512,
    )
    assert waited == [1] and blocked >= 0
    assert len({int(r["tokens"][0]) for r in rows[0]}) == 512


def test_holdout_matches_foreign_mount_path_and_schedule_horizon_freezes(tmp_path):
    from unified_training.dataset import build_unified_datasets

    primary = tmp_path / "rl"
    source = tmp_path / "midtrain-240m"
    for path, count, offset in ((primary / "round0", 32, 10000), (source, 24, 100)):
        writer = RoundWriter(path)
        for i in range(count):
            writer.add(
                np.full(4, offset + i, dtype=np.int32),
                np.array([0, 1, 1, 1], dtype=np.float32),
                prompt_len=1, reward=1, weight=1, policy_version=0, group_id=i,
            )
        writer.finalize()

    holdout = tmp_path / "holdout"
    holdout.mkdir()
    (holdout / "DONE").touch()
    indices = np.random.default_rng((17, 0)).permutation(24)[20:]
    (holdout / "manifest.json").write_text(json.dumps({
        # Foreign build-host path that does not exist on this machine
        "source_anchor": "/lus/nonexistent_build_host/realworld/midtrain-240m",
        "source_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
        "source_n_episodes": 24,
        "permutation_seed": 17,
        "permutation_epoch": 0,
        "permutation_tail_start": 20,
        "eval_windows": 4,
        "n_episodes": 4,
        "source_episode_indices": indices.tolist(),
        "source_episode_indices_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
    }))

    mix_state = tmp_path / "launch-mix-state.json"
    streams = [{"dirs": [str(source)], "token_fraction": {"start": 0.2, "end": 0.0, "end_progress": 1.0}}]
    ds1, _, banner1 = build_unified_datasets(
        episodes_dirs=[str(primary)], streams=streams,
        train_samples=64, valid_samples=0, sequence_length=8, split_seed=16,
        mix_recalc="launch", midtrain_holdout_dirs=[str(holdout)],
        mix_state_manifest=mix_state, persist_mix_state=True,
    )
    assert "identity-bound holdout guard: 1/1 source-matched streams" in banner1
    assert ds1._streams[1].n_episodes == 20
    assert json.loads(mix_state.read_text())["schedule_samples"] == 64

    # Resume with doubled train_samples: schedule horizon stays frozen at 64, holding 0 past step 8
    ds2, _, _ = build_unified_datasets(
        episodes_dirs=[str(primary)], streams=streams,
        train_samples=128, valid_samples=0, sequence_length=8, split_seed=16,
        mix_recalc="launch", midtrain_holdout_dirs=[str(holdout)],
        mix_state_manifest=mix_state, persist_mix_state=False,
    )
    for step in range(8):
        assert ds2.additive_plan(step, 8, "tokens") == ds1.additive_plan(step, 8, "tokens")
    for step in range(8, 16):
        assert ds2.additive_plan(step, 8, "tokens")[0] == 0
