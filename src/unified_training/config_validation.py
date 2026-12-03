# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Torch-free configuration validation helpers for the unified trainer."""

from __future__ import annotations

import math
from collections.abc import Mapping

ANCHOR_LOSSES = ("sft", "pooled")


def resolve_anchor_loss(
    env: Mapping[str, str], *, anchor_mode: str, has_anchors: bool
) -> tuple[str, float | None]:
    """How anchor (demo) rows enter the loss; returns ``(style, alpha)``.

    ``UNIFIED_ANCHOR_LOSS`` selects the style:

    * ``"pooled"`` (default): one token mean over RL and anchor tokens together,
      anchor tokens weighted by their shard weights -- the unified objective, Eq. (2)
      of the paper. ``alpha`` is None and ``UNIFIED_SEP_SFT_ALPHA`` must be unset.
    * ``"sft"``: the separately normalized objective of App. C.9; the anchor tokens
      form their own term, normalised by their own global token count (computed by
      ``separated_anchor_step``)::

          L = sum_RL(-w log pi) / T_rl + alpha * sum_anchor(-w log pi) / T_anchor

      with ``alpha = UNIFIED_SEP_SFT_ALPHA`` (1.0 when unset). Anchor tokens keep
      their shard weights ``w``. Needs ``anchor_mode == "add"`` (anchor rows in their
      own micro-batches) and anchors.
    * unset or empty: ``"sft"`` when ``UNIFIED_SEP_SFT_ALPHA`` is set, else ``"pooled"``.

    ``has_anchors``: the run configures anchor rows (UNIFIED_ANCHOR_DIRS or
    UNIFIED_STREAMS_JSON). Raises ValueError for an unknown style, a non-numeric or
    negative alpha, alpha together with ``"pooled"``, and ``"sft"`` (explicit, or
    implied by alpha) outside add mode or without anchors.
    """
    style = env.get("UNIFIED_ANCHOR_LOSS", "").strip().lower()
    alpha_raw = env.get("UNIFIED_SEP_SFT_ALPHA", "").strip()
    if style not in ("", *ANCHOR_LOSSES):
        raise ValueError(f"UNIFIED_ANCHOR_LOSS must be one of {ANCHOR_LOSSES}, got {style!r}")
    alpha = None
    if alpha_raw:
        try:
            alpha = float(alpha_raw)
        except ValueError as exc:
            raise ValueError(f"UNIFIED_SEP_SFT_ALPHA must be a number, got {alpha_raw!r}") from exc
        if not alpha >= 0.0:
            raise ValueError(f"UNIFIED_SEP_SFT_ALPHA must be non-negative, got {alpha}")
    if style == "pooled":
        if alpha is not None:
            raise ValueError("UNIFIED_SEP_SFT_ALPHA only applies to UNIFIED_ANCHOR_LOSS=sft; unset it for pooled")
        return "pooled", None
    if not style and alpha is None:
        return "pooled", None
    source = "UNIFIED_ANCHOR_LOSS=sft" if style else "UNIFIED_SEP_SFT_ALPHA (implies UNIFIED_ANCHOR_LOSS=sft)"
    if anchor_mode != "add":
        raise ValueError(
            f"{source} needs UNIFIED_ANCHOR_MODE=add (anchor rows in their own micro-batches); "
            "replace mode shares one loss, use UNIFIED_ANCHOR_LOSS=pooled"
        )
    if not has_anchors:
        raise ValueError(
            f"{source} needs anchor rows (UNIFIED_ANCHOR_DIRS or UNIFIED_STREAMS_JSON); "
            "without anchors there is nothing to separate"
        )
    return "sft", 1.0 if alpha is None else alpha


def validate_strict_batch_capacity(
    env: Mapping[str, str],
    *,
    gbs: int,
    strict_policy_age: bool,
    without_replacement: bool,
    recency_window: int,
    generator_world: int,
    anchor_mode: str = "replace",
    max_anchor_row_fraction: float = 0.0,
    has_anchors: bool = True,
) -> int:
    """Validate that a strict without-replacement pool can hold one full step of distinct RL rows.

    Returns ``min_pool_rows`` to pass to :func:`freshness_batch.fetch_fresh_batch`.
    When ``strict_policy_age`` and ``without_replacement`` are both enabled (and
    ``UNIFIED_ALLOW_WITHIN_STEP_REUSE`` is not ``"1"``), an under-sized window such as
    2 generator ranks with ``UNIFIED_CHUNK=8`` and ``UNIFIED_RECENCY_WINDOW=2`` (256 rows
    for ``UNIFIED_GBS=512``) would silently wrap the permutation and train on every rollout
    multiple times inside a single optimizer step.
    """
    if not (strict_policy_age and without_replacement):
        return 1
    if env.get("UNIFIED_ALLOW_WITHIN_STEP_REUSE", "0").strip() == "1":
        return 1
    if gbs <= 0:
        raise ValueError(f"UNIFIED_GBS must be positive, got {gbs}")
    if anchor_mode == "add" or not has_anchors:
        min_pool_rows = int(gbs)
    else:
        clamped_anchor = min(max(float(max_anchor_row_fraction), 0.0), 1.0)
        min_pool_rows = max(1, int(math.floor(gbs * (1.0 - clamped_anchor))))

    if recency_window > 0 and "UNIFIED_GEN_WORLD" in env and "UNIFIED_CHUNK" in env:
        if generator_world <= 0:
            raise ValueError(f"UNIFIED_GEN_WORLD must be positive, got {generator_world}")
        chunk = int(env["UNIFIED_CHUNK"])
        g = int(env.get("UNIFIED_G", "16"))
        if chunk <= 0 or g <= 0:
            raise ValueError(f"UNIFIED_CHUNK ({chunk}) and UNIFIED_G ({g}) must be positive")
        if recency_window < generator_world:
            raise ValueError(
                f"UNIFIED_RECENCY_WINDOW={recency_window} is smaller than UNIFIED_GEN_WORLD={generator_world}; "
                "rank-balanced selection requires at least one round per generator rank "
                f"(set UNIFIED_RECENCY_WINDOW>={generator_world})."
            )
        rounds_per_rank = recency_window // generator_world
        max_window_rows = rounds_per_rank * generator_world * chunk * g
        if max_window_rows < min_pool_rows:
            needed_chunk = math.ceil(min_pool_rows / (rounds_per_rank * generator_world * g))
            raise ValueError(
                f"strict without-replacement pool capacity ({max_window_rows} rows = "
                f"(UNIFIED_RECENCY_WINDOW={recency_window} // UNIFIED_GEN_WORLD={generator_world}) * "
                f"{generator_world} ranks * UNIFIED_CHUNK={chunk} * UNIFIED_G={g}) is smaller than "
                f"the required {min_pool_rows} RL rows per step (UNIFIED_GBS={gbs}); every optimizer "
                "step would duplicate rollouts within the same gradient update. Set "
                f"UNIFIED_CHUNK={needed_chunk} (with UNIFIED_RECENCY_WINDOW={rounds_per_rank * generator_world}), "
                "or set UNIFIED_ALLOW_WITHIN_STEP_REUSE=1 if within-step reuse is intentional."
            )
    return min_pool_rows
