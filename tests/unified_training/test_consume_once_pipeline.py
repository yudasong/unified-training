"""Unit and multi-rank DDP tests for consume-once streaming, pass wrapping, backpressure, and m0 capacity."""

from __future__ import annotations

import json
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from unified_training.config_validation import validate_strict_batch_capacity
from unified_training.dataset import StreamingEpisodeDataset
from unified_training.episodes import RoundWriter
from unified_training.freshness_batch import fetch_fresh_batch
from unified_training.rollout_common import select_prompt_shard, should_generate_next_batch


def _write_round(parent, name: str, versions: list[int], *, rank: int = 0, world: int = 1, local_batch: int = 0):
    path = parent / name
    writer = RoundWriter(path)
    for ep, ver in enumerate(versions):
        writer.add(
            np.array([1, 2, 3], dtype=np.int32),
            np.array([0.0, 1.0, 1.0], dtype=np.float32),
            prompt_len=1,
            reward=1.0,
            weight=1.0,
            policy_version=ver,
            group_id=ep,
        )
    writer.finalize(
        {
            "generator_rank": rank,
            "generator_world": world,
            "policy_version": max(versions),
            "local_batch": local_batch,
            "n_episodes": len(versions),
        }
    )
    return path


def test_m0_without_anchors_requires_full_gbs_pool():
    env = {"UNIFIED_GEN_WORLD": "4", "UNIFIED_CHUNK": "8", "UNIFIED_G": "16"}
    min_rows = validate_strict_batch_capacity(
        env,
        gbs=512,
        strict_policy_age=True,
        without_replacement=True,
        recency_window=4,
        generator_world=4,
        anchor_mode="replace",
        max_anchor_row_fraction=1.0,
        has_anchors=False,
    )
    assert min_rows == 512

    # When anchors ARE present in replace mode, legacy max_anchor_row_fraction behavior holds.
    min_rows_with_anchors = validate_strict_batch_capacity(
        env,
        gbs=512,
        strict_policy_age=True,
        without_replacement=True,
        recency_window=4,
        generator_world=4,
        anchor_mode="replace",
        max_anchor_row_fraction=0.25,
        has_anchors=True,
    )
    assert min_rows_with_anchors == 384


def test_select_prompt_shard_wrap_pass_invariance_across_layouts():
    n_prompts = 28570
    for step in (0, 891, 892, 893, 1785, 1786):
        _, c1 = select_prompt_shard(n_prompts, step, 32, 0, 1, wrap_pass=True)
        c2 = []
        for r in range(2):
            _, part = select_prompt_shard(n_prompts, step, 16, r, 2, wrap_pass=True)
            assert len(part) == 16
            c2.extend(part)
        c4 = []
        for r in range(4):
            _, part = select_prompt_shard(n_prompts, step, 8, r, 4, wrap_pass=True)
            assert len(part) == 8
            c4.extend(part)
        assert len(c1) == 32
        assert c1 == c2 == c4


def test_consume_once_single_rank_zero_cross_step_duplicates_and_resume(tmp_path):
    # Holdout excludes 2 episodes from b0 (leaving 6 trainable in b0).
    p0 = _write_round(tmp_path, "gr00-b0000000-q000000000", [0] * 8, rank=0, world=1, local_batch=0)
    _write_round(tmp_path, "gr00-b0000001-q000000001", [0] * 8, rank=0, world=1, local_batch=1)
    exclude = frozenset({(str(p0.resolve()), 0), (str(p0.resolve()), 1)})

    ds = StreamingEpisodeDataset(
        [str(tmp_path)],
        seq_length=8,
        total_samples=100,
        seed=1234,
        exclude=exclude,
        recency_window=1,
        max_policy_age_steps=1,
        strict_policy_age=True,
        initial_trainer_step=0,
        without_replacement=True,
        auto_rescan=False,
        consume_once=True,
        target_pool_rows=8,
    )
    # Step 0 consumes 6 from b0 + 2 from b1 (total 8 distinct).
    rows0, _ = fetch_fresh_batch(
        ds,
        lambda: [[ds[i] for i in range(0, 8)]],
        step=0,
        max_age=1,
        device=torch.device("cpu"),
        timeout_seconds=2.0,
        poll_seconds=0.05,
        min_pool_rows=8,
    )
    assert len(rows0[0]) == 8
    assert "gr00-b0000000-q000000000" in ds._consumed_rounds
    assert len(ds._consumed_partial["gr00-b0000001-q000000001"]) == 2

    # Save consumed state and resume at step 1 with a new v1 round b2.
    saved = ds.export_consumed_state()
    _write_round(tmp_path, "gr00-b0000002-q000000002", [1] * 8, rank=0, world=1, local_batch=2)
    ds_resumed = StreamingEpisodeDataset(
        [str(tmp_path)],
        seq_length=8,
        total_samples=100,
        seed=1234,
        exclude=exclude,
        recency_window=1,
        max_policy_age_steps=1,
        strict_policy_age=True,
        initial_trainer_step=1,
        without_replacement=True,
        auto_rescan=False,
        consume_once=True,
        target_pool_rows=8,
        initial_consumed_state=saved,
    )
    # Step 1 must draw the remaining 6 of b1 + first 2 of b2 (zero overlap with step 0).
    step1_refs = list(ds_resumed._eligible_refs)
    step1_keys = {(ds_resumed._rounds[ri].round_dir.name, ep) for ri, ep in step1_refs}
    assert len(step1_keys) == 8
    assert all(rname != "gr00-b0000000-q000000000" for rname, _ in step1_keys)
    assert sum(1 for rname, _ in step1_keys if rname == "gr00-b0000001-q000000001") == 6
    assert sum(1 for rname, _ in step1_keys if rname == "gr00-b0000002-q000000002") == 2

    fetch_fresh_batch(
        ds_resumed,
        lambda: [[ds_resumed[i] for i in range(8, 16)]],
        step=1,
        max_age=1,
        device=torch.device("cpu"),
        timeout_seconds=2.0,
        poll_seconds=0.05,
        min_pool_rows=8,
    )
    assert "gr00-b0000001-q000000001" in ds_resumed._consumed_rounds
    assert len(ds_resumed._consumed_partial["gr00-b0000002-q000000002"]) == 2

    # At step 2 with only 6 unconsumed episodes left in b2, pool must be empty (no re-consumption!).
    ds_resumed.set_trainer_step(2)
    assert ds_resumed._eligible_refs == []

    # Backpressure payload stays compact and accurate.
    prog = ds_resumed.export_backpressure_progress(
        next_step=2, max_policy_age_steps=1, target_eps_per_rank=8, generator_world=1
    )
    assert len(json.dumps(prog)) < 400
    assert prog["watermark_batch_by_rank"]["0"] == 1
    assert prog["partial_counts"] == {"gr00-b0000002-q000000002": 2}
    assert prog["holdout_counts"] == {"gr00-b0000000-q000000000": 2}


def _ddp_consume_once_worker(rank: int, world: int, port: int, root_str: str, out_path: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    try:
        ds = StreamingEpisodeDataset(
            [root_str],
            seq_length=8,
            total_samples=200,
            seed=1234,
            recency_window=world,
            max_policy_age_steps=1,
            strict_policy_age=True,
            initial_trainer_step=0,
            without_replacement=True,
            auto_rescan=False,
            consume_once=True,
            target_pool_rows=8,
        )
        seen_digests = []
        for step in range(4):
            base = step * 8
            fetch_fresh_batch(
                ds,
                lambda b=base: [[ds[b + rank * 4 + j] for j in range(4)]],
                step=step,
                max_age=1,
                device=torch.device("cpu"),
                timeout_seconds=5.0,
                poll_seconds=0.05,
                min_pool_rows=8,
            )
            assert ds.last_batch_identity["same_pool"] == 1
            assert ds.last_batch_identity["distinct"] == 8
            seen_digests.append(ds.eligible_digest)
        assert len(ds._consumed_rounds) == 4 * world
        if rank == 0:
            with open(out_path, "w") as f:
                json.dump({"consumed": sorted(ds._consumed_rounds)}, f)
    finally:
        dist.destroy_process_group()


def test_consume_once_multirank_ddp_global_commit(tmp_path):
    world = 2
    for step in range(4):
        for r in range(world):
            _write_round(
                tmp_path,
                f"gr{r:02d}-b{step:07d}-q{step * world + r:09d}",
                [step] * 4,
                rank=r,
                world=world,
                local_batch=step,
            )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out_file = tmp_path / "ddp_out.json"
    mp.spawn(
        _ddp_consume_once_worker,
        args=(world, port, str(tmp_path), str(out_file)),
        nprocs=world,
        join=True,
    )
    res = json.loads(out_file.read_text())
    assert len(res["consumed"]) == 8


def test_backpressure_predicate_bootstrap_steady_and_publish_lag():
    # Bootstrap before stream_progress.json exists allows 2 rounds on colocated1.
    assert should_generate_next_batch(
        progress=None, my_rounds={}, gen_rank=0, newest_policy_ver=0, produced=0, chunk=32, g=16
    )
    assert should_generate_next_batch(
        progress=None, my_rounds={}, gen_rank=0, newest_policy_ver=0, produced=1, chunk=32, g=16
    )
    assert not should_generate_next_batch(
        progress=None, my_rounds={}, gen_rank=0, newest_policy_ver=0, produced=2, chunk=32, g=16
    )

    # Steady state S=10, A=1: req_curr=9, req_next=10.
    prog = {
        "next_step": 10,
        "max_policy_age_steps": 1,
        "target_eps_per_rank": 512,
        "watermark_batch_by_rank": {"0": 9},
        "consumed_above_wm": [],
        "partial_counts": {},
        "holdout_counts": {},
    }
    # If v9 not published yet (newest_policy_ver=8 < req_curr=9), MUST wait (no stale-on-arrival batch).
    assert not should_generate_next_batch(
        progress=prog, my_rounds={}, gen_rank=0, newest_policy_ver=8, produced=10, chunk=32, g=16
    )
    # Once v9 is published, proceed to fill S=10.
    assert should_generate_next_batch(
        progress=prog, my_rounds={}, gen_rank=0, newest_policy_ver=9, produced=10, chunk=32, g=16
    )
    # After b10 (v9, 512 eps) is committed, u_curr=512 >= target and v10 not published yet -> pause.
    my_rounds = {10: ("gr00-b0000010-q000000010", 9, 512)}
    assert not should_generate_next_batch(
        progress=prog, my_rounds=my_rounds, gen_rank=0, newest_policy_ver=9, produced=11, chunk=32, g=16
    )
    # Once v10 is published (newest_policy_ver=10 >= req_next=10), allow 1-step pipeline batch for S=11.
    assert should_generate_next_batch(
        progress=prog, my_rounds=my_rounds, gen_rank=0, newest_policy_ver=10, produced=11, chunk=32, g=16
    )
    # Once b11 (v10, 512 eps) is also committed, leftover_next=512 >= target -> pause (no runaway!).
    my_rounds[11] = ("gr00-b0000011-q000000011", 10, 512)
    assert not should_generate_next_batch(
        progress=prog, my_rounds=my_rounds, gen_rank=0, newest_policy_ver=10, produced=12, chunk=32, g=16
    )


def test_colocated4_world4_uneven_holdout_and_async_version_jitter(tmp_path):
    """Simulate 4-rank colocated4 (CHUNK=8, G=16 -> 128 eps/round, GBS=512) with uneven holdout & jitter."""
    world = 4
    eps_per_round = 128
    gbs = 512
    steps = 40
    rng = np.random.default_rng(7)

    # Bootstrap: each of 4 ranks writes 2 initial v0 rounds.
    my_rounds = {r: {} for r in range(world)}
    next_batch = {r: 0 for r in range(world)}
    for r in range(world):
        for _ in range(2):
            b = next_batch[r]
            name = f"gr{r:02d}-b{b:07d}-q{b * world + r:09d}"
            _write_round(tmp_path, name, [0] * eps_per_round, rank=r, world=world, local_batch=b)
            my_rounds[r][b] = (name, 0, eps_per_round)
            next_batch[r] += 1

    # Uneven 128-episode valid_holdout across the 4 ranks' b0 rounds (35, 31, 30, 32).
    holdout_splits = [35, 31, 30, 32]
    exclude = set()
    for r, cnt in enumerate(holdout_splits):
        p0 = (tmp_path / f"gr{r:02d}-b0000000-q{r:09d}").resolve()
        for ep in range(cnt):
            exclude.add((str(p0), ep))

    ds = StreamingEpisodeDataset(
        [str(tmp_path)],
        seq_length=8,
        total_samples=steps * gbs,
        seed=1234,
        exclude=frozenset(exclude),
        recency_window=4,
        max_policy_age_steps=1,
        strict_policy_age=True,
        initial_trainer_step=0,
        without_replacement=True,
        auto_rescan=False,
        consume_once=True,
        target_pool_rows=gbs,
    )

    all_drawn_ids: set[int] = set()
    published_ver = 0
    for step in range(steps):
        prog = ds.export_backpressure_progress(
            next_step=step, max_policy_age_steps=1, target_eps_per_rank=128, generator_world=world
        )
        # Allow generators to produce whenever backpressure permits (with random v_{step-1} vs v_step jitter).
        for r in range(world):
            for _ in range(2):
                # Simulate async publish lag: some ranks see published_ver, some see max(0, published_ver - 1).
                seen_ver = published_ver if (rng.random() < 0.7) else max(0, published_ver - 1)
                if should_generate_next_batch(
                    progress=prog,
                    my_rounds=my_rounds[r],
                    gen_rank=r,
                    newest_policy_ver=seen_ver,
                    produced=next_batch[r],
                    chunk=8,
                    g=16,
                ):
                    b = next_batch[r]
                    name = f"gr{r:02d}-b{b:07d}-q{b * world + r:09d}"
                    _write_round(tmp_path, name, [seen_ver] * eps_per_round, rank=r, world=world, local_batch=b)
                    my_rounds[r][b] = (name, seen_ver, eps_per_round)
                    next_batch[r] += 1
        # If any rank still lagged on published_ver - 1 and couldn't satisfy step, catch up on published_ver.
        for r in range(world):
            if should_generate_next_batch(
                progress=prog,
                my_rounds=my_rounds[r],
                gen_rank=r,
                newest_policy_ver=published_ver,
                produced=next_batch[r],
                chunk=8,
                g=16,
            ):
                b = next_batch[r]
                name = f"gr{r:02d}-b{b:07d}-q{b * world + r:09d}"
                _write_round(tmp_path, name, [published_ver] * eps_per_round, rank=r, world=world, local_batch=b)
                my_rounds[r][b] = (name, published_ver, eps_per_round)
                next_batch[r] += 1

        ds.set_trainer_step(step)
        ds.rescan()
        assert len(ds._eligible_refs) == gbs, f"step {step} starved!"
        ds.begin_consumption_record()
        _ = [ds[step * gbs + j] for j in range(gbs)]
        ids = ds.end_consumption_record()
        pos = ds.end_consumption_positions()
        assert len(set(ids)) == gbs
        assert not (all_drawn_ids & set(ids)), f"cross-step duplicate at step {step}!"
        all_drawn_ids.update(ids)
        ds.commit_consumed_positions(pos)
        published_ver = step + 1

    assert len(all_drawn_ids) == steps * gbs
    total_rounds = sum(next_batch.values())
    assert total_rounds / (world * steps) <= 1.08

