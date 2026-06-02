"""Candidate controller for SD3.5 PickScore discovery."""

from __future__ import annotations

from flow_autotts.core.env import FlowTTSEnv
from flow_autotts.core.errors import BudgetExceededError, InvalidActionError
from flow_autotts.core.state import AnswerRecord, PreviewRecord


class OptimalController:
    """Beta-scheduled scout/duel controller with ambiguity-triggered local repair."""

    def solve(self, env: FlowTTSEnv, beta: float) -> AnswerRecord:
        beta = min(max(float(beta), 0.0), 1.0)
        schedule = self._schedule(env, beta)
        initial_budget = max(0, int(env.budget_left))
        target_nfe = min(initial_budget, int(schedule["target_nfe"]))

        try:
            if int(schedule["root_count"]) <= 1:
                self._run_single_root(env, schedule, initial_budget, target_nfe)
            else:
                roots = env.spawn(int(schedule["root_count"]))
                self._run_scout_stage(env, roots, schedule, initial_budget, target_nfe)
                promoted = self._select_promoted(env, roots, schedule)
                if not promoted:
                    promoted = roots[:1]
                self._run_duel_stage(env, promoted, schedule, initial_budget, target_nfe)
                finalists, reserves = self._select_finalists(env, promoted, schedule)
                self._finish_candidates(env, finalists, initial_budget, target_nfe)
                self._ambiguity_refine(env, finalists, schedule, initial_budget, target_nfe)
                self._spend_residual(env, finalists, reserves, schedule, initial_budget, target_nfe)
        except (BudgetExceededError, InvalidActionError):
            pass

        if self._has_preview(env):
            return env.answer(rule="best_preview_score")
        return env.answer(rule="latest_active")

    def _schedule(self, env: FlowTTSEnv, beta: float) -> dict[str, float | int]:
        target_nfe = self._target_nfe_for_beta(env.budget, beta)

        if beta <= 0.0:
            root_count = 1
        elif beta < 0.375:
            root_count = 4
        elif beta < 0.625:
            root_count = 5
        elif beta < 0.875:
            root_count = 5
        else:
            root_count = 6

        if beta <= 0.0:
            ladder_previews = 4
        elif beta < 0.375:
            ladder_previews = 0
        elif beta < 0.625:
            ladder_previews = 1
        else:
            ladder_previews = 2

        if beta < 0.375:
            promote_cap = 2
        elif beta < 0.875:
            promote_cap = 3
        else:
            promote_cap = 4

        if beta < 0.375:
            duel_cap = 2
        elif beta < 0.625:
            duel_cap = 3
        elif beta < 0.875:
            duel_cap = 3
        else:
            duel_cap = 4

        if beta < 0.45:
            finish_cap = 1
        elif beta < 0.875:
            finish_cap = 2
        else:
            finish_cap = 3

        if beta < 0.375:
            reserve_cap = 1
        elif beta < 0.875:
            reserve_cap = 2
        else:
            reserve_cap = 3

        if beta < 0.45:
            refine_children = 0
        elif beta < 0.875:
            refine_children = 1
        else:
            refine_children = 2

        if beta < 0.45:
            residual_steps = 0
        elif beta < 0.875:
            residual_steps = 1
        else:
            residual_steps = 2

        return {
            "target_nfe": target_nfe,
            "root_count": root_count,
            "ladder_previews": ladder_previews,
            "scout_time": self._grid_time(env, 0.18 + 0.14 * beta),
            "duel_time": self._grid_time(env, 0.50 + 0.18 * beta),
            "backward_time": self._grid_time(env, 0.82 - 0.20 * beta),
            "promote_cap": promote_cap,
            "duel_cap": duel_cap,
            "finish_cap": finish_cap,
            "reserve_cap": reserve_cap,
            "refine_children": refine_children,
            "residual_steps": residual_steps,
            "scout_keep_gap": 0.08 + 0.03 * beta,
            "duel_keep_gap": 0.05 + 0.04 * beta,
            "prune_gap": 0.18 - 0.04 * beta,
            "ambiguity_gap": 0.025 + 0.045 * beta,
            "reserve_gap": 0.06 + 0.05 * beta,
            "residual_gap": 0.025 + 0.06 * beta,
            "uncertainty_gate": 0.55 - 0.18 * beta,
            "noise_policy": "fresh_noise" if beta < 0.75 else "mixed_noise",
            "backward_strength": 1.0 if beta < 0.75 else 0.40,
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

    def _run_single_root(
        self,
        env: FlowTTSEnv,
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        particle_id = env.spawn(1)[0]
        for target_time in self._preview_ladder(env, int(schedule["ladder_previews"])):
            cost = self._cost_to_reach(env, particle_id, target_time) + 1
            if not self._can_afford(env, initial_budget, target_nfe, cost):
                break
            self._forward_to(env, particle_id, target_time, solver="euler")
            self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)

        while self._spend_followup_preview(env, [particle_id], initial_budget, target_nfe):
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
        for preview in ranked[1:]:
            if len(promoted) >= promote_cap:
                break
            gap = best_score - self._score_value(preview)
            if (
                len(promoted) < min(2, promote_cap)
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

    def _run_duel_stage(
        self,
        env: FlowTTSEnv,
        promoted: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        duel_time = float(schedule["duel_time"])
        duel_cap = min(len(promoted), int(schedule["duel_cap"]))
        ranked = self._ranked_particle_previews(env, promoted)
        ordered = [preview.particle_id for preview in ranked[:duel_cap]]
        if not ordered:
            ordered = promoted[:duel_cap]

        for particle_id in ordered:
            if not self._is_active(env, particle_id):
                continue
            duel_cost = self._cost_to_reach(env, particle_id, duel_time) + 1
            if not self._can_afford(env, initial_budget, target_nfe, duel_cost):
                break
            self._forward_to(env, particle_id, duel_time, solver="euler")
            self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)

    def _select_finalists(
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
        finish_cap = min(len(ranked), int(schedule["finish_cap"]))
        reserve_cap = min(len(ranked), int(schedule["reserve_cap"]))
        duel_keep_gap = float(schedule["duel_keep_gap"])
        reserve_gap = float(schedule["reserve_gap"])
        uncertainty_gate = float(schedule["uncertainty_gate"])

        finalists = [best.particle_id]
        for preview in ranked[1:]:
            if len(finalists) >= finish_cap:
                break
            gap = best_score - self._score_value(preview)
            if (
                gap <= duel_keep_gap
                or self._uncertainty_value(best) >= uncertainty_gate
                or self._uncertainty_value(preview) >= uncertainty_gate
            ):
                finalists.append(preview.particle_id)

        reserves: list[int] = []
        for preview in ranked[1:]:
            if preview.particle_id in finalists or len(reserves) >= reserve_cap:
                continue
            if best_score - self._score_value(preview) <= reserve_gap:
                reserves.append(preview.particle_id)

        losers = [preview.particle_id for preview in ranked if preview.particle_id not in finalists + reserves]
        self._prune_active(env, losers)
        return finalists, reserves

    def _finish_candidates(
        self,
        env: FlowTTSEnv,
        particle_ids: list[int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        for particle_id in particle_ids:
            if self._is_active(env, particle_id):
                self._finish_and_preview(env, particle_id, initial_budget, target_nfe)

    def _ambiguity_refine(
        self,
        env: FlowTTSEnv,
        finalists: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        max_children = int(schedule["refine_children"])
        if max_children <= 0:
            return

        for _ in range(max_children):
            ranked = self._ranked_particle_previews(env, finalists)
            if len(ranked) < 2:
                return
            best = ranked[0]
            second = ranked[1]
            if not self._should_refine(best, second, schedule):
                return

            anchor = second if self._score_gap(best, second) <= 0.015 else best
            child_time = float(schedule["backward_time"])
            child_cost = self._finish_preview_cost_from_time(env, child_time)
            if not self._can_afford(env, initial_budget, target_nfe, child_cost):
                return
            try:
                child_id = env.backward(
                    anchor.id,
                    target_time=child_time,
                    noise_policy=str(schedule["noise_policy"]),
                    num_children=1,
                    strength=float(schedule["backward_strength"]),
                )[0]
            except (BudgetExceededError, InvalidActionError):
                return
            self._finish_and_preview(env, child_id, initial_budget, target_nfe)

    def _spend_residual(
        self,
        env: FlowTTSEnv,
        finalists: list[int],
        reserves: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        step_uses = 0
        while True:
            remaining = target_nfe - self._spent(env, initial_budget)
            if remaining <= 0:
                return

            if reserves and step_uses < int(schedule["residual_steps"]):
                if self._advance_close_reserve(env, reserves, schedule, initial_budget, target_nfe):
                    step_uses += 1
                    continue

            ranked_reserves = self._ranked_particle_previews(env, reserves)
            if ranked_reserves:
                candidate = ranked_reserves[0].particle_id
                finish_cost = self._cost_to_reach(env, candidate, 1.0) + 1
                if self._can_afford(env, initial_budget, target_nfe, finish_cost):
                    self._finish_and_preview(env, candidate, initial_budget, target_nfe)
                    reserves = [pid for pid in reserves if pid != candidate]
                    continue

            if finalists and self._spend_followup_preview(env, finalists, initial_budget, target_nfe):
                continue
            if self._spend_followup_preview(env, reserves, initial_budget, target_nfe):
                continue
            return

    def _advance_close_reserve(
        self,
        env: FlowTTSEnv,
        reserves: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        candidates = self._close_active_candidates(env, reserves, float(schedule["residual_gap"]))
        for particle_id in candidates:
            next_time = self._next_grid_time(env, particle_id)
            if next_time is None:
                continue
            if not self._can_afford(env, initial_budget, target_nfe, 2):
                continue
            try:
                env.forward(particle_id, target_time=next_time, solver="euler")
                self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)
            except (BudgetExceededError, InvalidActionError):
                continue
            return True
        return False

    def _spend_followup_preview(
        self,
        env: FlowTTSEnv,
        particle_ids: list[int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        if not self._can_afford(env, initial_budget, target_nfe, 1):
            return False
        state = env.get_state()
        seen: set[int] = set()
        ranked = self._ranked_particle_previews(env, particle_ids)
        if not ranked:
            ranked = self._ranked_previews(env)
        for preview in ranked:
            particle_id = preview.particle_id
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
        eligible = [float(time) for time in env.time_grid if 0.0 < time <= 1.0]
        if not eligible:
            return [1.0]
        if preview_count >= len(eligible):
            return eligible
        checkpoints: list[float] = []
        for index in range(1, preview_count + 1):
            raw = int(round(index * (len(eligible) - 1) / max(1, preview_count)))
            value = eligible[min(len(eligible) - 1, max(0, raw))]
            if not checkpoints or abs(checkpoints[-1] - value) > 1e-9:
                checkpoints.append(value)
        if checkpoints and checkpoints[-1] < 1.0 and 1.0 in eligible:
            checkpoints[-1] = 1.0
        return checkpoints

    def _grid_time(self, env: FlowTTSEnv, fraction: float) -> float:
        eligible = [float(time) for time in env.time_grid if 0.0 < time <= 1.0]
        if not eligible:
            return 1.0
        position = min(len(eligible) - 1, max(0, int(round((len(eligible) - 1) * fraction))))
        return eligible[position]

    def _finish_and_preview(
        self,
        env: FlowTTSEnv,
        particle_id: int,
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        finish_cost = self._cost_to_reach(env, particle_id, 1.0) + 1
        if not self._can_afford(env, initial_budget, target_nfe, finish_cost):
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
                current_time = float(grid_time)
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

    def _should_refine(
        self,
        best: PreviewRecord,
        second: PreviewRecord,
        schedule: dict[str, float | int],
    ) -> bool:
        return (
            self._score_gap(best, second) <= float(schedule["ambiguity_gap"])
            or self._uncertainty_value(best) >= float(schedule["uncertainty_gate"])
            or self._uncertainty_value(second) >= float(schedule["uncertainty_gate"])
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
