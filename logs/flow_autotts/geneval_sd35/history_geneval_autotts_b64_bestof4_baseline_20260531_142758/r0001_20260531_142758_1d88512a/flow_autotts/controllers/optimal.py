"""Candidate controller for SD3.5 PickScore discovery."""

from __future__ import annotations

from flow_autotts.core.env import FlowTTSEnv
from flow_autotts.core.errors import BudgetExceededError, InvalidActionError
from flow_autotts.core.state import AnswerRecord, PreviewRecord


class OptimalController:
    """Gap-aware scout/confirm controller with selective root rescue and late repair."""

    def solve(self, env: FlowTTSEnv, beta: float) -> AnswerRecord:
        beta = min(max(float(beta), 0.0), 1.0)
        schedule = self._schedule(env, beta)
        initial_budget = max(0, int(env.budget_left))
        target_nfe = min(int(schedule["target_nfe"]), initial_budget)

        try:
            if int(schedule["root_count"]) == 1:
                self._single_root_progressive(env, schedule, initial_budget, target_nfe)
            else:
                roots = env.spawn(int(schedule["root_count"]))
                self._run_scout_stage(env, roots, schedule, initial_budget, target_nfe)
                promoted = self._select_promoted(env, roots, schedule)
                if not promoted:
                    promoted = roots[:1]
                self._run_confirm_stage(env, promoted, schedule, initial_budget, target_nfe)
                finalists, rescue = self._select_finish_set(env, promoted, schedule)
                self._finish_candidates(env, finalists, initial_budget, target_nfe)
                self._refine_best_anchor(env, schedule, initial_budget, target_nfe)
                self._spend_residual_budget(
                    env,
                    rescue,
                    schedule,
                    initial_budget,
                    target_nfe,
                )
        except (BudgetExceededError, InvalidActionError):
            pass

        if self._has_preview(env):
            return env.answer(rule="best_preview_score")
        return env.answer(rule="latest_active")

    def _schedule(self, env: FlowTTSEnv, beta: float) -> dict[str, float | int]:
        step_count = max(1, len(env.time_grid) - 1)
        target_nfe = self._target_nfe_for_beta(env.budget, beta)

        if beta <= 0.0:
            root_count = 1
        elif beta < 0.375:
            root_count = 4
        elif beta < 0.875:
            root_count = 5
        else:
            root_count = 6

        scout_time = self._grid_time(env, 0.18 + 0.18 * beta)
        confirm_time = self._grid_time(env, 0.52 + 0.20 * beta)
        backward_time = self._grid_time(env, 0.78 - 0.18 * beta)

        if beta <= 0.0:
            ladder_previews = min(step_count, 4)
        elif beta < 0.375:
            ladder_previews = 0
        elif beta < 0.875:
            ladder_previews = 1
        else:
            ladder_previews = 2

        if beta <= 0.0:
            promote_cap = 1
        elif beta < 0.375:
            promote_cap = 2
        elif beta < 0.875:
            promote_cap = 3
        else:
            promote_cap = 4

        if beta < 0.45:
            finish_cap = 1
        elif beta < 0.75:
            finish_cap = 2
        else:
            finish_cap = 3

        if beta < 0.45:
            refine_children = 0
        elif beta < 0.85:
            refine_children = 1
        else:
            refine_children = 2

        return {
            "target_nfe": target_nfe,
            "root_count": root_count,
            "scout_time": scout_time,
            "confirm_time": max(confirm_time, scout_time),
            "backward_time": min(backward_time, self._previous_grid_time(env, 1.0)),
            "ladder_previews": ladder_previews,
            "promote_cap": promote_cap,
            "finish_cap": finish_cap,
            "rescue_cap": 0 if beta < 0.20 else (1 if beta < 0.75 else 2),
            "refine_children": refine_children,
            "scout_keep_gap": 0.08 + 0.04 * beta,
            "confirm_keep_gap": 0.05 + 0.05 * beta,
            "prune_gap": 0.18 - 0.05 * beta,
            "refine_gap": 0.04 + 0.05 * beta,
            "uncertainty_gate": 0.55 - 0.20 * beta,
            "noise_policy": "fresh_noise" if beta < 0.75 else "mixed_noise",
            "backward_strength": 1.0 if beta < 0.75 else 0.45,
            "residual_gap": 0.03 + 0.06 * beta,
            "late_refine_cap": 0 if beta < 0.50 else (1 if beta < 0.85 else 2),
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

    def _single_root_progressive(
        self,
        env: FlowTTSEnv,
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        particle_id = env.spawn(1)[0]
        checkpoints = self._preview_ladder(env, int(schedule["ladder_previews"]))
        for target_time in checkpoints:
            cost = self._cost_to_reach(env, particle_id, target_time) + 1
            if not self._can_afford(env, initial_budget, target_nfe, cost):
                break
            self._forward_to(env, particle_id, target_time, solver="euler")
            self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)

        self._spend_progressive_steps(
            env,
            [particle_id],
            schedule,
            initial_budget,
            target_nfe,
        )
        while self._spend_leftover_preview(env, [particle_id], initial_budget, target_nfe):
            pass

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

    def _select_promoted(
        self,
        env: FlowTTSEnv,
        roots: list[int],
        schedule: dict[str, float | int],
    ) -> list[int]:
        ranked = self._ranked_particle_previews(env, roots)
        if not ranked:
            return roots[:1]

        best = ranked[0]
        best_score = self._score_value(best)
        uncertainty_gate = float(schedule["uncertainty_gate"])
        keep_gap = float(schedule["scout_keep_gap"])
        promote_cap = min(len(ranked), int(schedule["promote_cap"]))

        promoted = [best.particle_id]
        min_promote = min(promote_cap, 2)
        for preview in ranked[1:]:
            if len(promoted) >= promote_cap:
                break
            gap = best_score - self._score_value(preview)
            if (
                len(promoted) < min_promote
                or gap <= keep_gap
                or self._uncertainty_value(best) >= uncertainty_gate
                or self._uncertainty_value(preview) >= uncertainty_gate
            ):
                promoted.append(preview.particle_id)

        losers = [
            preview.particle_id
            for preview in ranked
            if preview.particle_id not in promoted
            and best_score - self._score_value(preview) > float(schedule["prune_gap"])
        ]
        self._prune_active(env, losers)
        return promoted

    def _run_confirm_stage(
        self,
        env: FlowTTSEnv,
        promoted: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        confirm_time = float(schedule["confirm_time"])
        for particle_id in promoted:
            if not self._is_active(env, particle_id):
                continue
            confirm_cost = self._cost_to_reach(env, particle_id, confirm_time) + 1
            if not self._can_afford(env, initial_budget, target_nfe, confirm_cost):
                break
            self._forward_to(env, particle_id, confirm_time, solver="euler")
            self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)

    def _select_finish_set(
        self,
        env: FlowTTSEnv,
        promoted: list[int],
        schedule: dict[str, float | int],
    ) -> tuple[list[int], list[int]]:
        ranked = self._ranked_particle_previews(env, promoted)
        if not ranked:
            return promoted[:1], promoted[1:]

        best = ranked[0]
        best_score = self._score_value(best)
        uncertainty_gate = float(schedule["uncertainty_gate"])
        finish_cap = min(len(ranked), int(schedule["finish_cap"]))
        rescue_cap = min(len(ranked), int(schedule["rescue_cap"]))

        finalists = [best.particle_id]
        for preview in ranked[1:]:
            if len(finalists) >= finish_cap:
                break
            gap = best_score - self._score_value(preview)
            if (
                gap <= float(schedule["confirm_keep_gap"])
                or self._uncertainty_value(best) >= uncertainty_gate
                or self._uncertainty_value(preview) >= uncertainty_gate
            ):
                finalists.append(preview.particle_id)

        rescue: list[int] = []
        for preview in ranked[1:]:
            if preview.particle_id in finalists or len(rescue) >= rescue_cap:
                continue
            gap = best_score - self._score_value(preview)
            if gap <= float(schedule["confirm_keep_gap"]) + 0.05:
                rescue.append(preview.particle_id)

        losers = [preview.particle_id for preview in ranked if preview.particle_id not in finalists + rescue]
        self._prune_active(env, losers)
        return finalists, rescue

    def _finish_candidates(
        self,
        env: FlowTTSEnv,
        particle_ids: list[int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        for particle_id in particle_ids:
            if not self._is_active(env, particle_id):
                continue
            self._finish_and_preview(env, particle_id, initial_budget, target_nfe)

    def _refine_best_anchor(
        self,
        env: FlowTTSEnv,
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        max_children = int(schedule["refine_children"])
        if max_children <= 0:
            return

        for _ in range(max_children):
            ranked = self._ranked_previews(env)
            if not ranked:
                return
            best = ranked[0]
            second = ranked[1] if len(ranked) > 1 else None
            gap = self._score_gap(best, second)
            should_refine = (
                second is not None
                and (
                    gap <= float(schedule["refine_gap"])
                    or self._uncertainty_value(best) >= float(schedule["uncertainty_gate"])
                    or self._uncertainty_value(second) >= float(schedule["uncertainty_gate"])
                )
            )
            if not should_refine:
                return

            child_time = float(schedule["backward_time"])
            child_cost = self._finish_preview_cost_from_time(env, child_time)
            if not self._can_afford(env, initial_budget, target_nfe, child_cost):
                return
            try:
                child_id = env.backward(
                    best.id,
                    target_time=child_time,
                    noise_policy=str(schedule["noise_policy"]),
                    num_children=1,
                    strength=float(schedule["backward_strength"]),
                )[0]
            except (BudgetExceededError, InvalidActionError):
                return
            self._finish_and_preview(env, child_id, initial_budget, target_nfe)

    def _spend_residual_budget(
        self,
        env: FlowTTSEnv,
        rescue: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        late_children = 0
        while True:
            remaining = target_nfe - self._spent(env, initial_budget)
            if remaining <= 0:
                return

            progressed = self._spend_progressive_steps(
                env,
                rescue,
                schedule,
                initial_budget,
                target_nfe,
            )
            if progressed:
                continue

            ranked = self._ranked_particle_previews(env, rescue)
            if ranked:
                candidate = ranked[0].particle_id
                total_cost = self._cost_to_reach(env, candidate, 1.0) + 1
                if self._can_afford(env, initial_budget, target_nfe, total_cost):
                    self._finish_and_preview(env, candidate, initial_budget, target_nfe)
                    continue

            if late_children < int(schedule["late_refine_cap"]) and self._try_extra_child(
                env,
                schedule,
                initial_budget,
                target_nfe,
            ):
                late_children += 1
                continue
            if self._spend_leftover_preview(env, rescue, initial_budget, target_nfe):
                continue
            return

    def _spend_progressive_steps(
        self,
        env: FlowTTSEnv,
        particle_ids: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        candidates = self._close_active_candidates(env, particle_ids, float(schedule["residual_gap"]))
        for particle_id in candidates:
            next_time = self._next_grid_time(env, particle_id)
            if next_time is None:
                continue
            step_cost = 2
            if not self._can_afford(env, initial_budget, target_nfe, step_cost):
                continue
            try:
                env.forward(particle_id, target_time=next_time, solver="euler")
                self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)
            except (BudgetExceededError, InvalidActionError):
                continue
            return True
        return False

    def _try_extra_child(
        self,
        env: FlowTTSEnv,
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        ranked = self._ranked_previews(env)
        if len(ranked) < 2:
            return False
        best = ranked[0]
        second = ranked[1]
        if self._score_gap(best, second) > float(schedule["refine_gap"]):
            return False

        child_time = float(schedule["backward_time"])
        child_cost = self._finish_preview_cost_from_time(env, child_time)
        if not self._can_afford(env, initial_budget, target_nfe, child_cost):
            return False
        try:
            child_id = env.backward(
                second.id if self._score_gap(best, second) < 0.02 else best.id,
                target_time=child_time,
                noise_policy=str(schedule["noise_policy"]),
                num_children=1,
                strength=float(schedule["backward_strength"]),
            )[0]
        except (BudgetExceededError, InvalidActionError):
            return False
        self._finish_and_preview(env, child_id, initial_budget, target_nfe)
        return True

    def _spend_leftover_preview(
        self,
        env: FlowTTSEnv,
        particle_ids: list[int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        if not self._can_afford(env, initial_budget, target_nfe, 1):
            return False
        state = env.get_state()
        candidate_ids = particle_ids or [preview.particle_id for preview in self._ranked_previews(env)]
        seen: set[int] = set()
        for particle_id in candidate_ids:
            if particle_id in seen:
                continue
            seen.add(particle_id)
            particle = state.particles.get(particle_id)
            if particle is None or particle.status == "pruned" or particle.last_preview_id is None:
                continue
            try:
                env.preview(particle_id, mode="clean_anchor", scorer="default")
            except (BudgetExceededError, InvalidActionError):
                return False
            return True
        return False

    def _preview_ladder(self, env: FlowTTSEnv, preview_count: int) -> list[float]:
        if preview_count <= 0:
            return []
        eligible = [time for time in env.time_grid if 0.0 < time <= 1.0]
        if not eligible:
            return [1.0]
        if preview_count >= len(eligible):
            return eligible
        checkpoints: list[float] = []
        for i in range(1, preview_count + 1):
            index = int(round(i * (len(eligible) - 1) / max(1, preview_count)))
            value = float(eligible[index])
            if not checkpoints or abs(checkpoints[-1] - value) > 1e-9:
                checkpoints.append(value)
        if checkpoints[-1] < 1.0 and 1.0 in eligible:
            checkpoints[-1] = 1.0
        return checkpoints

    def _grid_time(self, env: FlowTTSEnv, fraction: float) -> float:
        eligible = [time for time in env.time_grid if 0.0 < time <= 1.0]
        if not eligible:
            return 1.0
        index = min(len(eligible) - 1, max(0, int(round((len(eligible) - 1) * fraction))))
        return float(eligible[index])

    def _previous_grid_time(self, env: FlowTTSEnv, target_time: float) -> float:
        eligible = [time for time in env.time_grid if time < target_time - 1e-9]
        if not eligible:
            return 0.0
        return float(eligible[-1])

    def _next_grid_time(self, env: FlowTTSEnv, particle_id: int) -> float | None:
        particle = env.get_state().particles.get(particle_id)
        if particle is None or particle.status != "active":
            return None
        for grid_time in env.time_grid:
            if grid_time > particle.time + 1e-9:
                return float(grid_time)
        if particle.time < 1.0 - 1e-9:
            return 1.0
        return None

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
        if current_time + 1e-9 < target_time <= 1.0 + 1e-9:
            env.forward(particle_id, target_time=min(target_time, 1.0), solver=solver)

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

    def _close_active_candidates(
        self,
        env: FlowTTSEnv,
        particle_ids: list[int],
        gap_threshold: float,
    ) -> list[int]:
        ranked = self._ranked_particle_previews(env, particle_ids)
        if not ranked:
            return [particle_id for particle_id in particle_ids if self._is_active(env, particle_id)]
        best_score = self._score_value(ranked[0])
        close = [
            preview.particle_id
            for preview in ranked
            if self._is_active(env, preview.particle_id)
            and best_score - self._score_value(preview) <= gap_threshold
        ]
        if close:
            return close
        return [ranked[0].particle_id] if self._is_active(env, ranked[0].particle_id) else []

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
        cost = sum(
            1
            for grid_time in env.time_grid
            if particle.time + 1e-9 < grid_time <= target_time + 1e-9
        )
        if target_time > particle.time + 1e-9 and not any(
            particle.time + 1e-9 < grid_time <= target_time + 1e-9 for grid_time in env.time_grid
        ):
            cost += 1
        return cost

    def _is_active(self, env: FlowTTSEnv, particle_id: int) -> bool:
        particle = env.get_state().particles.get(particle_id)
        return particle is not None and particle.status == "active"

    def _has_preview(self, env: FlowTTSEnv) -> bool:
        return bool(env.get_state().previews)

    def _score_gap(self, best: PreviewRecord, second: PreviewRecord | None) -> float:
        if second is None:
            return 0.0
        return self._score_value(best) - self._score_value(second)

    def _score_value(self, preview: PreviewRecord) -> float:
        return float(preview.score if preview.score is not None else float("-inf"))

    def _uncertainty_value(self, preview: PreviewRecord) -> float:
        return float(preview.uncertainty if preview.uncertainty is not None else 0.0)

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

    def _spent(self, env: FlowTTSEnv, initial_budget: int) -> int:
        return max(0, int(initial_budget - env.budget_left))
