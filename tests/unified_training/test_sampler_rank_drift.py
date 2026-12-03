"""Two trainer ranks must consume disjoint halves of one streaming RL pool.

Regression test for the rank-drift defect documented in docs/unified/RL_SAMPLER_RANK_DRIFT.md: the
without-replacement shuffle in StreamingEpisodeDataset was seeded by a per-process pool-revision
counter. Two ranks that reached the same pool through different rescan histories then drew from
different permutations, and hf_trainer._micro_rows' interleaved rank slices overlapped (381 distinct
rows of 512 in this fixture on the old code). Both tests fail on the old code.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from unified_training.dataset import StreamingEpisodeDataset
from unified_training.episodes import RoundWriter
from unified_training.freshness_batch import fetch_fresh_batch
from unified_training.hf_trainer import _micro_rows


def write_round(root: Path, rank: int, batch: int) -> None:
    """One generator round of 256 episodes; token 0 of each episode is a unique identity."""
    writer = RoundWriter(root / f"gr{rank:02d}-b{batch:07d}-q{batch * 2 + rank:09d}")
    for episode in range(256):
        identity = batch * 1024 + rank * 256 + episode + 10
        writer.add(np.array([identity, 2, 3], dtype=np.int32), np.array([0, 1, 1], dtype=np.float32),
                   prompt_len=1, reward=1, weight=1, policy_version=10, group_id=rank * 16 + episode // 16)
    writer.finalize({"generator_rank": rank, "generator_world": 2, "policy_version": 10})


def make(root: Path) -> StreamingEpisodeDataset:
    return StreamingEpisodeDataset([str(root)], seq_length=8, total_samples=10000, seed=1234, rescan_every=512,
                                   recency_window=2, max_policy_age_steps=1, strict_policy_age=True,
                                   initial_trainer_step=10, without_replacement=True)


def consume(ds: StreamingEpisodeDataset, rank: int) -> list[int]:
    """One 512-row update (32 micro-batches of 8 per rank, 2 ranks) through the freshness gate."""
    rows, _ = fetch_fresh_batch(
        ds, lambda: [_micro_rows(ds, base=10 * 512, micro=m, world=2, rank=rank, mbs=8) for m in range(32)],
        step=10, max_age=1, device=torch.device("cpu"), timeout_seconds=5, poll_seconds=0.001)
    return [int(r["tokens"][0]) for micro in rows for r in micro]


def test_different_scan_histories_same_pool_give_disjoint_halves():
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        root = Path(tmp)
        write_round(root, 0, 0)
        write_round(root, 1, 0)
        fast, slow = make(root), make(root)
        write_round(root, 0, 1)
        fast.rescan()                       # rank 0 sees an intermediate pool
        write_round(root, 1, 1)
        fast.rescan()
        slow.rescan()                       # rank 1 sees both publications at once
        assert fast._eligible_revision != slow._eligible_revision   # the histories really differ
        both = consume(fast, 0) + consume(slow, 1)
        assert len(both) == 512
        assert len(set(both)) == 512, f"{len(set(both))} distinct rows of 512"   # old code: 381
        assert fast.eligible_digest == slow.eligible_digest


def _worker(rank: int, root: str, later: str, port: int, out: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()):
        ds = make(Path(root))                     # both ranks: batch 0 only
        dist.barrier()
        if rank == 0:                             # publish batch 1 (atomic renames)
            for name in sorted(os.listdir(later)):
                os.rename(os.path.join(later, name), os.path.join(root, name))
        dist.barrier()
        if rank == 1:                             # rank 1 misses batch 1 on its first poll only
            real, calls = ds.rescan, {"n": 0}

            def lagging():
                calls["n"] += 1
                return 0 if calls["n"] == 1 else real()
            ds.rescan = lagging
        ids = consume(ds, rank)
    gathered = [None, None]
    dist.all_gather_object(gathered, ids)
    if rank == 0:
        every = gathered[0] + gathered[1]
        Path(out).write_text(json.dumps({"identity": ds.last_batch_identity, "total": len(every),
                                         "distinct": len(set(every)), "smallest": min(every)}))
    dist.destroy_process_group()


def test_two_ranks_retry_until_they_share_the_pool():
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        root, later = Path(tmp) / "rounds", Path(tmp) / "later"
        root.mkdir()
        later.mkdir()
        write_round(root, 0, 0)
        write_round(root, 1, 0)
        write_round(later, 0, 1)
        write_round(later, 1, 1)
        out = Path(tmp) / "result.json"
        port = 29500 + os.getpid() % 1000
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_worker, args=(rank, str(root), str(later), port, str(out))) for rank in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
            assert p.exitcode == 0
        res = json.loads(out.read_text())
        assert res["total"] == 512 and res["distinct"] == 512
        assert res["identity"]["same_pool"] == 1 and res["identity"]["pool_retries"] >= 1
        assert res["smallest"] >= 1024        # every consumed row is from batch 1 (identities 1024 + ...)
