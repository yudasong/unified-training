"""Collective, opt-in freshness admission before any model forward pass."""
from __future__ import annotations

import time
from collections.abc import Callable

import torch
import torch.distributed as dist

from unified_training.dataset import NoFreshEpisodes


def _global_max(value: int, device) -> int:
    flag = torch.tensor(value, dtype=torch.int32, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return int(flag.item())


def _global_identity(ids: list[int], digest: int, device) -> tuple[bool, int, int]:
    """Cross-rank batch check: (all ranks drew from the same pool, distinct rows, rows) over the
    whole data-parallel batch. ``ids`` are the stable 63-bit row identities this rank fetched;
    ``digest`` is its eligible-pool content digest. Collective: every rank must call it."""
    local = torch.tensor(ids, dtype=torch.int64, device=device)
    span = torch.tensor([digest, -digest], dtype=torch.int64, device=device)  # [max, -min] after MAX
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        size = torch.tensor([local.numel()], dtype=torch.int64, device=device)
        sizes = [torch.zeros_like(size) for _ in range(world)]
        dist.all_gather(sizes, size)
        longest = max(int(s.item()) for s in sizes)
        padded = torch.full((longest,), -1, dtype=torch.int64, device=device)
        padded[: local.numel()] = local
        parts = [torch.empty_like(padded) for _ in range(world)]
        dist.all_gather(parts, padded)
        every = torch.cat(parts)
        every = every[every >= 0]
        dist.all_reduce(span, op=dist.ReduceOp.MAX)
    else:
        every = local
    same_pool = int(span[0].item()) == -int(span[1].item())
    return same_pool, int(torch.unique(every).numel()), int(every.numel())


def _global_positions(positions: list[int], device) -> list[int]:
    """Gather fetched eligible-pool positions across all DP ranks."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
        return list(positions)
    local = torch.tensor(positions, dtype=torch.int64, device=device)
    world = dist.get_world_size()
    size = torch.tensor([local.numel()], dtype=torch.int64, device=device)
    sizes = [torch.zeros_like(size) for _ in range(world)]
    dist.all_gather(sizes, size)
    longest = max(int(s.item()) for s in sizes)
    padded = torch.full((longest,), -1, dtype=torch.int64, device=device)
    padded[: local.numel()] = local
    parts = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(parts, padded)
    every = torch.cat(parts)
    return [int(x) for x in every[every >= 0].cpu().tolist()]


def _transient_load_error(exc: BaseException) -> bool:
    """A generator round whose files are not yet fully visible on this node.

    Strict mode rescans the pool before every update, so a trainer rank can
    pick up a round whose index has landed on shared storage while its ``tokens.bin``
    is still shorter than the length the index declares (numpy: "mmap length
    is greater than file size"), or whose payload files are not visible yet at
    all.  The next poll sees the complete files, so this is a wait, not an
    error.
    """
    if isinstance(exc, FileNotFoundError):
        return True
    return isinstance(exc, ValueError) and "mmap length is greater than file size" in str(exc)


def _batch_status(micro_rows, step: int, max_age: int) -> int:
    """0 admissible; 1 stale; unknown/future provenance is an error."""
    stale = False
    for rows in micro_rows:
        for row in rows:
            if not bool(row.get("sampling_filter", True)):
                continue
            version = int(row.get("source_policy_version", -1))
            if version < 0 or version > step:
                raise ValueError(f"invalid consumed RL policy version {version} at trainer step {step}")
            stale |= step - version > max_age
    return int(stale)


def fetch_fresh_batch(
    stream, fetch: Callable, *, step: int, max_age: int, device,
    timeout_seconds: float, poll_seconds: float,
    stop_requested: Callable[[], bool] = lambda: False,
    service_pause: Callable[[], None] = lambda: None,
    on_wait: Callable[[], None] = lambda: None,
    min_pool_rows: int = 1,
):
    """Return (micro_rows, blocked_seconds), or (None, blocked_seconds) on stop.

    All DP ranks must call together, with the same collective callbacks. Retries
    keep the optimizer step and caller's sample indices fixed. No stale partial
    batch is returned. A rank-local load/metadata error is raised on every rank
    before any can enter a model forward or backward collective.
    """
    if max_age <= 0 or timeout_seconds <= 0 or poll_seconds <= 0:
        raise ValueError("strict age, timeout and polling interval must be positive")
    if min_pool_rows <= 0:
        raise ValueError("min_pool_rows must be positive")
    deadline = time.monotonic() + timeout_seconds
    blocked_at = None
    record = hasattr(stream, "begin_consumption_record")  # cross-rank batch identity check
    pool_retries = 0
    while True:
        service_pause()
        if stop_requested():
            return None, 0.0 if blocked_at is None else time.monotonic() - blocked_at
        status, error, rows, ids, positions = 0, None, None, None, None
        try:
            stream.set_trainer_step(step)
            stream.rescan()
            if not stream._eligible_refs or len(stream._eligible_refs) < min_pool_rows:
                raise NoFreshEpisodes(
                    f"primary stream has {len(stream._eligible_refs)} fresh episodes, "
                    f"need at least {min_pool_rows}"
                )
            if record:
                stream.begin_consumption_record()
            try:
                rows = fetch()
            finally:
                if record:
                    ids = stream.end_consumption_record()
                    if hasattr(stream, "end_consumption_positions"):
                        positions = stream.end_consumption_positions()
            status = _batch_status(rows, step, max_age)
        except NoFreshEpisodes:
            status = 1
        except Exception as exc:
            if _transient_load_error(exc):
                status = 1      # round still landing on the filesystem: wait and retry
            else:
                status, error = 2, exc
        status = _global_max(status, device)
        if status == 2:
            raise RuntimeError(f"strict freshness batch failed at step {step}: "
                               f"{error or 'another trainer rank failed'}") from error
        if status == 0 and record:
            # Admit the batch only if every rank drew from the same pool (then the
            # content-keyed permutation makes the rank slices disjoint); otherwise one rank saw
            # a round the other has not seen yet: wait and fetch again (counted in
            # pool_retries). Rank 0 logs the check every 10 steps and on any retry or duplicate.
            same_pool, distinct, total = _global_identity(ids or [], int(stream.eligible_digest), device)
            stream.last_batch_identity = {"step": step, "rows": total, "distinct": distinct,
                                          "pool_rows": len(stream._eligible_refs),
                                          "same_pool": int(same_pool), "pool_retries": pool_retries}
            rank0 = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
            if rank0 and (step % 10 == 0 or pool_retries or not same_pool or distinct != total):
                print(f"[unified-hf] batch_identity step={step} rows={total} distinct={distinct} "
                      f"pool_rows={len(stream._eligible_refs)} same_pool={int(same_pool)} "
                      f"pool_retries={pool_retries}", flush=True)
            if not same_pool:
                pool_retries += 1
                status = 1
        if status == 0:
            if getattr(stream, "_consume_once", False) and hasattr(stream, "commit_consumed_positions"):
                global_positions = _global_positions(positions or [], device)
                stream.commit_consumed_positions(global_positions)
            return rows, 0.0 if blocked_at is None else time.monotonic() - blocked_at
        if blocked_at is None:
            blocked_at = time.monotonic()
            callback_error = None
            try:
                on_wait()
            except Exception as exc:
                callback_error = exc
            if _global_max(int(callback_error is not None), device):
                raise RuntimeError("strict freshness wait callback failed") from callback_error
        if _global_max(int(time.monotonic() >= deadline), device):
            raise TimeoutError(f"strict freshness: no admissible global batch within "
                               f"{timeout_seconds:g}s at trainer step {step}")
        time.sleep(min(poll_seconds, max(0.0, deadline - time.monotonic())))
