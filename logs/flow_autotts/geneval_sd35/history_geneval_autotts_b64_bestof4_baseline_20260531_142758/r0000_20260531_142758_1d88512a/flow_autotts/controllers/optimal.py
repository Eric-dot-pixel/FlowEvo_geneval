"""Candidate controller for SD3.5 PickScore discovery."""

from __future__ import annotations

from flow_autotts.core.env import FlowTTSEnv
from flow_autotts.core.errors import BudgetExceededError, InvalidActionError
from flow_autotts.core.state import AnswerRecord, PreviewRecord


class OptimalController:
    """Preview-driven branch allocation with beta-scaled confirmation and local repair."""

    def solve(self, env: FlowTTSEnv, beta: float) -> AnswerRecord:
        beta = min(max(float(beta), 0.0), 1.0)
        schedule = self._schedule(env, beta)
        initial_budget = max(0, int(env.budget_left))
        target_nfe = min(schedule["target_nfe"], initial_budget)

        try:
            roots = env.spawn(int(schedule["root_count"]))
            self._run_scout_stage(env, roots, schedule, initial_budget, target_nfe)
            finalists = self._select_finalists(env, roots, schedule)
            if not finalists:
                finalists = roots[:1]
            self._complete_finalists(env, finalists, schedule, initial_budget, target_nfe)
            self._adaptive_refinement(env, finalists, schedule, initial_budget, target_nfe)
            self._late_confirmation(env, schedule, initial_budget, target_nfe)
            self._spend_residual_budget(env, finalists, schedule, initial_budget, target_nfe)
        except BudgetExceededError:
            pass
        except InvalidActionError:
            pass

        if self._has_preview(env):
            return env.answer(rule="best_preview_score")
        return env.answer(rule="latest_active")

    def _schedule(self, env: FlowTTSEnv, beta: float) -> dict[str, float | int]:
        step_count = max(1, len(env.time_grid) - 1)
        if beta < 0.40:
            scout_step = 2
        elif beta < 0.85:
            scout_step = 3
        else:
            scout_step = 4
        scout_step = min(max(1, scout_step), step_count)

        if beta < 0.40:
            confirm_step = 5
        elif beta < 0.85:
            confirm_step = 6
        else:
            confirm_step = 7
        confirm_step = min(max(scout_step + 2, confirm_step), step_count)

        root_count = 4 if beta <= 0.25 else 5
        if beta >= 0.875:
            root_count = 6

        keep_count = 1
        if beta >= 0.25:
            keep_count = 2
        if beta >= 0.625:
            keep_count = 3

        child_keep = 0
        if beta >= 0.50:
            child_keep = 1
        if beta >= 0.80:
            child_keep = 2

        late_preview_cap = 1 if beta < 0.40 else 2
        if beta >= 0.85:
            late_preview_cap = 3

        return {
            "target_nfe": self._target_nfe_for_beta(env.budget, beta),
            "root_count": root_count,
            "scout_time": env.time_grid[scout_step],
            "confirm_time": env.time_grid[confirm_step],
            "keep_count": keep_count,
            "child_keep": child_keep,
            "late_preview_cap": late_preview_cap,
            "backward_time": self._backward_time(beta),
            "backward_children": 0 if beta < 0.50 else (1 if beta < 0.85 else 2),
            "backward_strength": 0.85 if beta < 0.70 else 0.55,
            "noise_policy": "fresh_noise" if beta < 0.70 else "mixed_noise",
            "gap_refine_threshold": 0.10 - 0.03 * beta,
            "uncertainty_refine_threshold": 0.58 - 0.18 * beta,
            "gap_confirm_threshold": 0.06 + 0.03 * beta,
            "min_gap_for_prune": 0.18 - 0.08 * beta,
        }

    def _target_nfe_for_beta(self, budget: int, beta: float) -> int:
        del budget
        if beta <= 0.0:
            return 10
        if beta < 0.375:
            return 20
        if beta < 0.625:
            return 36
        if beta < 0.875:
            return 48
        return 64

    def _run_scout_stage(
        self,
        env: FlowTTSEnv,
        particle_ids: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        scout_time = float(schedule["scout_time"])
        for particle_id in particle_ids:
            scout_cost = self._cost_to_reach(env, particle_id, scout_time) + 1
            if not self._can_afford(env, initial_budget, target_nfe, scout_cost):
                break
            self._forward_to(env, particle_id, scout_time, solver="euler")
            self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)

    def _select_finalists(
        self,
        env: FlowTTSEnv,
        roots: list[int],
        schedule: dict[str, float | int],
    ) -> list[int]:
        ranked = self._ranked_particle_previews(env, roots)
        if not ranked:
            return roots[:1]

        keep_count = min(int(schedule["keep_count"]), len(ranked))
        min_gap_for_prune = float(schedule["min_gap_for_prune"])
        top_score = self._score_value(ranked[0])
        finalists = [ranked[0].particle_id]
        for preview in ranked[1:]:
            if len(finalists) >= keep_count:
                break
            if top_score - self._score_value(preview) <= min_gap_for_prune or len(finalists) == 1:
                finalists.append(preview.particle_id)

        losers = [preview.particle_id for preview in ranked if preview.particle_id not in finalists]
        self._prune_active(env, losers)
        return finalists

    def _complete_finalists(
        self,
        env: FlowTTSEnv,
        finalists: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        confirm_time = float(schedule["confirm_time"])
        for particle_id in finalists:
            if not self._is_active(env, particle_id):
                continue
            if self._can_afford(env, initial_budget, target_nfe, self._cost_to_reach(env, particle_id, confirm_time)):
                self._forward_to(env, particle_id, confirm_time, solver="euler")
            self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)

        ranked = self._ranked_particle_previews(env, finalists)
        if not ranked:
            return
        top_score = self._score_value(ranked[0])
        gap_confirm_threshold = float(schedule["gap_confirm_threshold"])

        for preview in ranked:
            particle_id = preview.particle_id
            if not self._is_active(env, particle_id):
                continue
            current_time = self._particle_time(env, particle_id)
            finish_cost = self._cost_to_reach(env, particle_id, 1.0)
            should_finish = (
                current_time >= confirm_time - 1e-9
                and (
                    len(ranked) == 1
                    or top_score - self._score_value(preview) <= gap_confirm_threshold
                    or self._uncertainty_value(preview) >= float(schedule["uncertainty_refine_threshold"])
                )
            )
            if should_finish and self._can_afford(env, initial_budget, target_nfe, finish_cost):
                self._forward_to(env, particle_id, 1.0, solver="euler")
                self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)

        ranked_after_finish = self._ranked_particle_previews(env, finalists)
        if len(ranked_after_finish) > 1:
            top_pid = ranked_after_finish[0].particle_id
            losers = [
                preview.particle_id
                for preview in ranked_after_finish[1:]
                if self._is_active(env, preview.particle_id)
                and self._score_value(ranked_after_finish[0]) - self._score_value(preview)
                > gap_confirm_threshold + 0.02
            ]
            self._prune_active(env, [pid for pid in losers if pid != top_pid])

    def _adaptive_refinement(
        self,
        env: FlowTTSEnv,
        finalists: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        backward_children = int(schedule["backward_children"])
        if backward_children <= 0:
            return

        ranked = self._ranked_particle_previews(env, finalists)
        if not ranked:
            return

        best = ranked[0]
        gap = (
            self._score_value(best) - self._score_value(ranked[1])
            if len(ranked) > 1
            else 0.0
        )
        uncertain = self._uncertainty_value(best) >= float(schedule["uncertainty_refine_threshold"])
        if gap >= float(schedule["gap_refine_threshold"]) and not uncertain:
            return

        child_time = float(schedule["backward_time"])
        child_cost = self._finish_preview_cost_from_time(env, child_time)
        if not self._can_afford(env, initial_budget, target_nfe, child_cost):
            return

        anchor_ids = [best.id]
        if len(ranked) > 1 and int(schedule["child_keep"]) > 1:
            anchor_ids.append(ranked[1].id)

        new_children: list[int] = []
        for anchor_id in anchor_ids:
            if len(new_children) >= backward_children:
                break
            if not self._can_afford(env, initial_budget, target_nfe, child_cost):
                break
            try:
                child_id = env.backward(
                    anchor_id,
                    target_time=child_time,
                    noise_policy=str(schedule["noise_policy"]),
                    num_children=1,
                    strength=float(schedule["backward_strength"]),
                )[0]
            except (BudgetExceededError, InvalidActionError):
                break
            new_children.append(child_id)
            self._finish_and_preview(env, child_id, initial_budget, target_nfe)

        if not new_children:
            return

        ranked_children = self._ranked_particle_previews(env, new_children)
        child_keep = min(max(1, int(schedule["child_keep"])), len(ranked_children))
        child_losers = [preview.particle_id for preview in ranked_children[child_keep:]]
        self._prune_active(env, child_losers)

    def _late_confirmation(
        self,
        env: FlowTTSEnv,
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        remaining = target_nfe - self._spent(env, initial_budget)
        if remaining <= 0:
            return

        late_preview_cap = int(schedule["late_preview_cap"])
        ranked = self._ranked_previews(env)
        confirmations = 0
        for preview in ranked:
            if confirmations >= late_preview_cap or remaining <= 0:
                break
            particle_id = preview.particle_id
            state = env.get_state()
            particle = state.particles.get(particle_id)
            if particle is None or particle.status == "pruned":
                continue
            last_preview_id = particle.last_preview_id
            if last_preview_id != preview.id:
                continue
            if not self._can_afford(env, initial_budget, target_nfe, 1):
                break
            try:
                env.preview(particle_id, mode="clean_anchor", scorer="default")
            except (BudgetExceededError, InvalidActionError):
                break
            confirmations += 1
            remaining = target_nfe - self._spent(env, initial_budget)

    def _spend_residual_budget(
        self,
        env: FlowTTSEnv,
        finalists: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        while True:
            remaining = target_nfe - self._spent(env, initial_budget)
            if remaining <= 0:
                return

            active_finalists = [particle_id for particle_id in finalists if self._is_active(env, particle_id)]
            if active_finalists:
                ranked_finalists = self._ranked_particle_previews(env, active_finalists)
                if ranked_finalists:
                    candidate = ranked_finalists[0].particle_id
                    total_cost = self._cost_to_reach(env, candidate, 1.0) + 1
                    if self._can_afford(env, initial_budget, target_nfe, total_cost):
                        self._finish_and_preview(env, candidate, initial_budget, target_nfe)
                        continue

            child_time = float(schedule["backward_time"])
            child_cost = self._finish_preview_cost_from_time(env, child_time)
            ranked = self._ranked_previews(env)
            if (
                len(ranked) >= 1
                and remaining >= child_cost
                and float(schedule["target_nfe"]) >= 48
            ):
                anchor_index = 0 if len(ranked) == 1 or remaining < 2 * child_cost else min(1, len(ranked) - 1)
                anchor = ranked[anchor_index]
                try:
                    child_id = env.backward(
                        anchor.id,
                        target_time=child_time,
                        noise_policy=str(schedule["noise_policy"]),
                        num_children=1,
                        strength=float(schedule["backward_strength"]),
                    )[0]
                except (BudgetExceededError, InvalidActionError):
                    child_id = None
                if child_id is not None:
                    self._finish_and_preview(env, child_id, initial_budget, target_nfe)
                    continue

            if ranked and self._can_afford(env, initial_budget, target_nfe, 1):
                try:
                    env.preview(ranked[0].particle_id, mode="clean_anchor", scorer="default")
                except (BudgetExceededError, InvalidActionError):
                    return
                continue
            return

    def _finish_and_preview(
        self,
        env: FlowTTSEnv,
        particle_id: int,
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        finish_cost = self._cost_to_reach(env, particle_id, 1.0)
        total_cost = finish_cost + 1
        if not self._can_afford(env, initial_budget, target_nfe, total_cost):
            return
        self._forward_to(env, particle_id, 1.0, solver="euler")
        self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)

    def _forward_to(self, env: FlowTTSEnv, particle_id: int, target_time: float, solver: str) -> None:
        particle = env.get_state().particles.get(particle_id)
        if particle is None or particle.status != "active":
            return
        current_time = float(particle.time)
        for grid_time in env.time_grid:
            if current_time + 1e-9 < grid_time <= target_time + 1e-9:
                env.forward(particle_id, target_time=grid_time, solver=solver)
                current_time = grid_time

    def _preview_if_affordable(
        self,
        env: FlowTTSEnv,
        particle_id: int,
        initial_budget: int,
        target_nfe: int,
    ) -> PreviewRecord | None:
        if not self._can_afford(env, initial_budget, target_nfe, 1):
            return None
        try:
            return env.preview(particle_id, mode="clean_anchor", scorer="default")
        except (BudgetExceededError, InvalidActionError):
            return None

    def _prune_active(self, env: FlowTTSEnv, particle_ids: list[int]) -> None:
        active_ids = [particle_id for particle_id in particle_ids if self._is_active(env, particle_id)]
        if not active_ids:
            return
        try:
            env.prune(active_ids)
        except InvalidActionError:
            return

    def _ranked_particle_previews(
        self,
        env: FlowTTSEnv,
        particle_ids: list[int],
    ) -> list[PreviewRecord]:
        particle_set = set(int(pid) for pid in particle_ids)
        previews = [preview for preview in self._ranked_previews(env) if preview.particle_id in particle_set]
        seen: set[int] = set()
        unique: list[PreviewRecord] = []
        for preview in previews:
            if preview.particle_id in seen:
                continue
            seen.add(preview.particle_id)
            unique.append(preview)
        return unique

    def _ranked_previews(self, env: FlowTTSEnv) -> list[PreviewRecord]:
        state = env.get_state()
        previews = [
            preview
            for preview in state.previews.values()
            if preview.score is not None
            and preview.particle_id in state.particles
            and state.particles[preview.particle_id].status != "pruned"
        ]
        return sorted(
            previews,
            key=lambda preview: (
                self._score_value(preview),
                -self._uncertainty_value(preview),
                float(preview.time),
                preview.id,
            ),
            reverse=True,
        )

    def _finish_preview_cost_from_time(self, env: FlowTTSEnv, time: float) -> int:
        return sum(1 for grid_time in env.time_grid if grid_time > time + 1e-9) + 1

    def _cost_to_reach(self, env: FlowTTSEnv, particle_id: int, target_time: float) -> int:
        particle = env.get_state().particles.get(particle_id)
        if particle is None or particle.status != "active":
            return 0
        return sum(
            1
            for grid_time in env.time_grid
            if particle.time + 1e-9 < grid_time <= target_time + 1e-9
        )

    def _particle_time(self, env: FlowTTSEnv, particle_id: int) -> float:
        particle = env.get_state().particles.get(particle_id)
        if particle is None:
            return 0.0
        return float(particle.time)

    def _is_active(self, env: FlowTTSEnv, particle_id: int) -> bool:
        particle = env.get_state().particles.get(particle_id)
        return particle is not None and particle.status == "active"

    def _has_preview(self, env: FlowTTSEnv) -> bool:
        return bool(env.get_state().previews)

    def _can_afford(
        self,
        env: FlowTTSEnv,
        initial_budget: int,
        target_nfe: int,
        extra_cost: int,
    ) -> bool:
        if extra_cost <= 0:
            return True
        return self._spent(env, initial_budget) + int(extra_cost) <= target_nfe and env.budget_left >= extra_cost

    def _backward_time(self, beta: float) -> float:
        if beta < 0.625:
            return 0.80
        if beta < 0.875:
            return 0.70
        return 0.60

    def _score_value(self, preview: PreviewRecord) -> float:
        return float(preview.score if preview.score is not None else float("-inf"))

    def _uncertainty_value(self, preview: PreviewRecord) -> float:
        return float(preview.uncertainty if preview.uncertainty is not None else 0.0)

    def _spent(self, env: FlowTTSEnv, initial_budget: int) -> int:
        return max(0, int(initial_budget - env.budget_left))
