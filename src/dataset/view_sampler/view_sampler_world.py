"""
World understanding view sampler.

Training:
    - Sample N context views in a configured range.
    - Keep N fixed within the same training step / mini-batch.
    - First 2 form base_views; remaining N-2 are expanded_views.
    - Target: 4 views uniformly split across the context index range.
    - Warmup: view distance expands linearly like the bounded sampler.

Eval / Test:
    - Uses an external JSON index file (same as ViewSamplerEvaluation).
"""

from dataclasses import dataclass
from typing import Literal, Optional

import torch
from jaxtyping import Float, Int64
from torch import Tensor
import random

from .view_sampler import ViewSampler


@dataclass
class ViewSamplerWorldCfg:
    name: Literal["world"]
    num_target_views: int  # fixed to 4 during training
    min_context_views: int  # 3
    max_context_views: int  # 8
    min_distance_between_context_views: int
    max_distance_between_context_views: int
    warm_up_steps: int
    initial_min_distance_between_context_views: int
    initial_max_distance_between_context_views: int


class ViewSamplerWorld(ViewSampler[ViewSamplerWorldCfg]):
    def schedule(self, initial: int, final: int) -> int:
        if self.cfg.warm_up_steps <= 0:
            return final
        fraction = self.global_step / self.cfg.warm_up_steps
        return min(initial + int((final - initial) * fraction), final)

    def _get_num_context_views(
        self,
        min_context_views: int,
        max_context_views: int,
    ) -> int:
        if self.stage != "test":
            # World training needs at least one expanded view beyond the two base
            # views, otherwise base/all renders are identical by construction.
            min_context_views = max(min_context_views, 3)
            max_context_views = max(max_context_views, min_context_views)

        if self.stage == "test" or min_context_views >= max_context_views:
            return max_context_views

        # Keep the number of context views fixed within a mini-batch by making
        # it a deterministic function of the current global step.
        seed = ((self.global_step + 1) * 104729) + (min_context_views * 997) + max_context_views
        return random.Random(seed).randint(min_context_views, max_context_views)

    def sample(
        self,
        scene: str,
        extrinsics: Float[Tensor, "view 4 4"],
        intrinsics: Float[Tensor, "view 3 3"],
        device: torch.device = torch.device("cpu"),
        min_context_views: int = 0,
        max_context_views: int = 0,
        **kwargs,
    ) -> tuple[
        Int64[Tensor, " context_view"],  # indices for context views
        Int64[Tensor, " target_view"],  # indices for target views
    ]:
        num_views, _, _ = extrinsics.shape

        if min_context_views > 0 and max_context_views > 0 and self.stage != "test":
            min_ctx = min_context_views
            max_ctx = max_context_views
        else:
            min_ctx = self.cfg.min_context_views
            max_ctx = self.cfg.max_context_views

        # --- Compute view distance schedule (warmup) ---
        if self.stage == "test":
            max_gap = self.cfg.max_distance_between_context_views
            min_gap = self.cfg.min_distance_between_context_views
        else:
            max_gap = self.schedule(
                self.cfg.initial_max_distance_between_context_views,
                self.cfg.max_distance_between_context_views,
            )
            min_gap = self.schedule(
                self.cfg.initial_min_distance_between_context_views,
                self.cfg.min_distance_between_context_views,
            )

        if not self.cameras_are_circular:
            max_gap = min(num_views - 1, max_gap)

        if max_gap < min_gap:
            raise ValueError("Example does not have enough frames!")

        # --- Choose N context views once per mini-batch / global step ---
        N = self._get_num_context_views(min_ctx, max_ctx)

        # Scale the gap by the number of views so more views = larger span
        # The total span should be roughly (N-1) * per-view-gap
        # But we sample the total context gap for the leftmost to rightmost view.
        per_view_gap_min = max(1, min_gap // max(N - 1, 1))
        per_view_gap_max = max(1, max_gap // max(N - 1, 1))
        if per_view_gap_max < per_view_gap_min:
            per_view_gap_max = per_view_gap_min

        # Total span = (N-1) * per_view_gap
        total_gap = (N - 1) * random.randint(per_view_gap_min, per_view_gap_max)
        total_gap = min(total_gap, num_views - 1)

        # Pick the left context index
        index_left = torch.randint(
            0, max(1, num_views - total_gap), size=tuple(), device=device
        ).item()
        index_right = index_left + total_gap

        # Sample N context indices: first and last are the boundaries,
        # the rest are sampled uniformly in between
        if N == 2:
            context_indices = [index_left, index_right]
        else:
            # Generate N-2 extra views uniformly spaced or randomly in [left+1, right-1]
            inner_candidates = list(range(index_left + 1, index_right))
            if len(inner_candidates) < N - 2:
                # Not enough inner positions; use all of them and adjust
                extra = sorted(inner_candidates)
            else:
                extra = sorted(random.sample(inner_candidates, N - 2))
            context_indices = [index_left] + extra + [index_right]

        # --- Sample 4 target views uniformly from context index range ---
        num_targets = self.cfg.num_target_views
        # Uniformly split the context range into num_targets+1 segments
        # and pick one target from each segment
        span = index_right - index_left
        if span <= 0:
            # Degenerate case: all the same index
            target_indices = [index_left] * num_targets
        else:
            # Uniform split: target_i = left + (i+1) * span / (num_targets+1)
            target_indices = []
            for i in range(num_targets):
                t = index_left + int(round((i + 1) * span / (num_targets + 1)))
                t = max(index_left, min(t, index_right))
                target_indices.append(t)

        context_tensor = torch.tensor(context_indices, dtype=torch.int64, device=device)
        target_tensor = torch.tensor(target_indices, dtype=torch.int64, device=device)

        return context_tensor, target_tensor

    @property
    def num_context_views(self) -> int:
        # Variable; return max for buffer allocation
        return self.cfg.max_context_views

    @property
    def num_target_views(self) -> int:
        return self.cfg.num_target_views
