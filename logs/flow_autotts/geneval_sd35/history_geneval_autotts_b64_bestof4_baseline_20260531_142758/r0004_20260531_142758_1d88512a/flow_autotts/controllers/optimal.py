"""Candidate controller for SD3.5 PickScore discovery."""

from __future__ import annotations

from flow_autotts.core.env import FlowTTSEnv
from flow_autotts.core.errors import BudgetExceededError, InvalidActionError
from flow_autotts.core.state import AnswerRecord, PreviewRecord


class OptimalController:
    """Beta-scheduled scout/confirm controller with challenger rescue."""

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
                self._run_confirm_stage(env, promoted, schedule, initial_budget, target_nfe)
                finalists, reserves = self._select_finish_groups(env, promoted, schedule)
                self._rescue_close_challenger(
                    env,
                    finalists,
                    reserves,
                    schedule,
                    initial_budget,
                    target_nfe,
                )
                self._finish_candidates(env, finalists, initial_budget, target_nfe)
                self._repair_ambiguity(env, finalists, schedule, initial_budget, target_nfe)
                self._spend_residual_budget(
                    env,
                    finalists,
                    reserves,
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
        target_nfe = self._target_nfe_for_beta(beta)

        if beta <= 0.0:
            root_count = 1
        elif beta < 0.375:
            root_count = 3
        elif beta < 0.625:
            root_count = 4
        elif beta < 0.875:
            root_count = 5
        else:
            root_count = 6

        if beta <= 0.0:
            ladder_previews = min(4, step_count)
        elif beta < 0.375:
            ladder_previews = 0
        elif beta < 0.625:
            ladder_previews = 1
        elif beta < 0.875:
            ladder_previews = 1
        else:
            ladder_previews = 2

        if beta < 0.375:
            promote_cap = 2
            finish_cap = 1
            reserve_cap = 2
            confirm_rounds = 2
            reserve_step_cap = 3
        elif beta < 0.625:
            promote_cap = 3
            finish_cap = 2
            reserve_cap = 2
            confirm_rounds = 2
            reserve_step_cap = 3
        elif beta < 0.875:
            promote_cap = 3
            finish_cap = 2
            reserve_cap = 2
            confirm_rounds = 2
            reserve_step_cap = 3
        else:
            promote_cap = 4
            finish_cap = 3
            reserve_cap = 3
            confirm_rounds = 3
            reserve_step_cap = 5

        if beta < 0.45:
            refine_children = 0
        elif beta < 0.85:
            refine_children = 1
        else:
            refine_children = 2

        challenger_keep = 1 if 0.15 <= beta < 0.625 else 0
        challenger_rounds = 1 if 0.15 <= beta < 0.55 else 0
        challenger_gap = 0.02 if beta < 0.30 else 0.035
        reserve_floor = 0 if beta < 0.45 else (1 if beta < 0.875 else 2)
        force_finish_reserve = 1 if beta >= 0.75 else 0

        return {
            "target_nfe": target_nfe,
            "root_count": root_count,
            "ladder_previews": ladder_previews,
            "scout_time": self._grid_time(env, 0.16 + 0.10 * beta),
            "confirm_time": self._grid_time(env, 0.44 + 0.12 * beta),
            "late_confirm_time": self._grid_time(env, 0.70 + 0.10 * beta),
            "backward_time": self._grid_time(env, 0.82 - 0.18 * beta),
            "promote_cap": promote_cap,
            "finish_cap": finish_cap,
            "reserve_cap": reserve_cap,
            "reserve_floor": reserve_floor,
            "confirm_rounds": confirm_rounds,
            "reserve_step_cap": reserve_step_cap,
            "refine_children": refine_children,
            "challenger_keep": challenger_keep,
            "challenger_rounds": challenger_rounds,
            "force_finish_reserve": force_finish_reserve,
            "allow_leftover_probe": 0 if beta < 0.50 else 1,
            "scout_keep_gap": 0.08 + 0.03 * beta,
            "confirm_keep_gap": 0.045 + 0.04 * beta,
            "reserve_gap": 0.06 + 0.05 * beta,
            "prune_gap": 0.18 - 0.04 * beta,
            "ambiguity_gap": 0.025 + 0.05 * beta,
            "late_confirm_gap": 0.03 + 0.05 * beta,
            "residual_gap": 0.025 + 0.05 * beta,
            "challenger_gap": challenger_gap,
            "uncertainty_gate": 0.55 - 0.18 * beta,
            "noise_policy": "fresh_noise" if beta < 0.75 else "mixed_noise",
            "backward_strength": 1.0 if beta < 0.75 else 0.42,
        }

    def _target_nfe_for_beta(self, beta: float) -> int:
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
        checkpoints = self._single_root_checkpoints(
            env,
            int(schedule["ladder_previews"]),
            target_nfe,
        )
        for target_time in checkpoints:
            total_cost = self._cost_to_reach(env, particle_id, target_time) + 1
            if not self._can_afford(env, initial_budget, target_nfe, total_cost):
                break
            self._forward_to(env, particle_id, target_time, solver="euler")
            self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)

        while self._advance_one_step_with_preview(
            env,
            [particle_id],
            initial_budget,
            target_nfe,
        ):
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
        promote_cap = min(len(ranked), int(schedule["promote_cap"]))
        keep_gap = float(schedule["scout_keep_gap"])
        uncertainty_gate = float(schedule["uncertainty_gate"])

        promoted = [best.particle_id]
        min_promote = min(2, promote_cap)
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
        confirm_rounds = int(schedule["confirm_rounds"])
        if confirm_rounds <= 0:
            return

        checkpoints = [float(schedule["confirm_time"])]
        late_confirm_time = float(schedule["late_confirm_time"])
        if confirm_rounds > 1 and late_confirm_time > checkpoints[0] + 1e-9:
            checkpoints.append(late_confirm_time)
        while len(checkpoints) < confirm_rounds:
            checkpoints.append(1.0)

        seen_times: set[tuple[int, float]] = set()
        for target_time in checkpoints[:confirm_rounds]:
            ranked = self._ranked_particle_previews(env, promoted)
            if not ranked:
                return
            selected = self._close_particle_ids(
                ranked,
                keep_cap=min(len(ranked), int(schedule["finish_cap"]) + 1),
                keep_gap=float(schedule["confirm_keep_gap"]),
                uncertainty_gate=float(schedule["uncertainty_gate"]),
            )
            for particle_id in selected:
                if not self._is_active(env, particle_id):
                    continue
                key = (particle_id, target_time)
                if key in seen_times:
                    continue
                total_cost = self._cost_to_reach(env, particle_id, target_time) + 1
                if not self._can_afford(env, initial_budget, target_nfe, total_cost):
                    return
                self._forward_to(env, particle_id, target_time, solver="euler")
                self._preview_if_affordable(env, particle_id, initial_budget, target_nfe)
                seen_times.add(key)

    def _select_finish_groups(
        self,
        env: FlowTTSEnv,
        promoted: list[int],
        schedule: dict[str, float | int],
    ) -> tuple[list[int], list[int]]:
        ranked = self._ranked_particle_previews(env, promoted)
        if not ranked:
            return promoted[:1], promoted[1:]

        finalists = self._close_particle_ids(
            ranked,
            keep_cap=min(len(ranked), int(schedule["finish_cap"])),
            keep_gap=float(schedule["confirm_keep_gap"]),
            uncertainty_gate=float(schedule["uncertainty_gate"]),
        )
        if not finalists:
            finalists = [ranked[0].particle_id]

        best_score = self._score_value(ranked[0])
        reserves: list[int] = []
        for preview in ranked:
            if preview.particle_id in finalists:
                continue
            if len(reserves) >= min(len(ranked), int(schedule["reserve_cap"])):
                break
            if (
                best_score - self._score_value(preview) <= float(schedule["reserve_gap"])
                or self._uncertainty_value(preview) >= float(schedule["uncertainty_gate"])
            ):
                reserves.append(preview.particle_id)

        for preview in ranked:
            if preview.particle_id in finalists or preview.particle_id in reserves:
                continue
            if len(reserves) >= min(len(ranked), int(schedule["reserve_cap"])):
                break
            if len(reserves) >= int(schedule["reserve_floor"]):
                break
            reserves.append(preview.particle_id)

        losers = [preview.particle_id for preview in ranked if preview.particle_id not in finalists + reserves]
        self._prune_active(env, losers)
        return finalists, reserves

    def _rescue_close_challenger(
        self,
        env: FlowTTSEnv,
        finalists: list[int],
        reserves: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        rounds_left = int(schedule["challenger_rounds"])
        if rounds_left <= 0 or not reserves or not finalists:
            return

        while rounds_left > 0:
            ranked_finalists = self._ranked_particle_previews(env, finalists)
            ranked_reserves = self._ranked_particle_previews(env, reserves)
            if not ranked_finalists or not ranked_reserves:
                return

            best = ranked_finalists[0]
            challenger = ranked_reserves[0]
            if not self._should_rescue_challenger(best, challenger, schedule):
                return

            target_time = max(float(schedule["confirm_time"]), float(schedule["late_confirm_time"]))
            total_cost = self._cost_to_reach(env, challenger.particle_id, target_time) + 1
            if not self._can_afford(env, initial_budget, target_nfe, total_cost):
                return
            if not self._is_active(env, challenger.particle_id):
                return

            self._forward_to(env, challenger.particle_id, target_time, solver="euler")
            self._preview_if_affordable(env, challenger.particle_id, initial_budget, target_nfe)

            refreshed = self._ranked_particle_previews(env, finalists + reserves)
            if not refreshed:
                return
            keep = self._close_particle_ids(
                refreshed,
                keep_cap=min(len(refreshed), int(schedule["finish_cap"]) + int(schedule["challenger_keep"])),
                keep_gap=max(float(schedule["confirm_keep_gap"]), float(schedule["challenger_gap"])),
                uncertainty_gate=float(schedule["uncertainty_gate"]),
            )
            if challenger.particle_id in keep and challenger.particle_id not in finalists:
                finalists.append(challenger.particle_id)
                reserves = [pid for pid in reserves if pid != challenger.particle_id]
            rounds_left -= 1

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

    def _repair_ambiguity(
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

    def _spend_residual_budget(
        self,
        env: FlowTTSEnv,
        finalists: list[int],
        reserves: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> None:
        step_budget = int(schedule["reserve_step_cap"])
        used_steps = 0
        late_child_used = False

        while True:
            remaining = target_nfe - self._spent(env, initial_budget)
            if remaining <= 0:
                return

            if reserves and used_steps < step_budget:
                if self._advance_best_reserve(env, reserves, schedule, initial_budget, target_nfe):
                    used_steps += 1
                    continue

            if self._should_finish_best_reserve(env, reserves, schedule):
                ranked_reserves = self._ranked_particle_previews(env, reserves)
                if ranked_reserves:
                    candidate = ranked_reserves[0].particle_id
                    finish_cost = self._cost_to_reach(env, candidate, 1.0) + 1
                    if self._can_afford(env, initial_budget, target_nfe, finish_cost):
                        self._finish_and_preview(env, candidate, initial_budget, target_nfe)
                        reserves = [pid for pid in reserves if pid != candidate]
                        continue

            if (
                int(schedule.get("force_finish_reserve", 0)) > 0
                and self._try_force_finish_reserve(env, reserves, initial_budget, target_nfe)
            ):
                ranked_reserves = self._ranked_particle_previews(env, reserves)
                if ranked_reserves:
                    reserves = [pid for pid in reserves if pid != ranked_reserves[0].particle_id]
                continue

            if (
                not late_child_used
                and self._try_late_repair(env, finalists, reserves, schedule, initial_budget, target_nfe)
            ):
                late_child_used = True
                continue

            if self._try_preview_only_probe(env, schedule, initial_budget, target_nfe):
                continue

            if self._advance_one_step_with_preview(env, finalists, initial_budget, target_nfe):
                continue
            return

    def _advance_best_reserve(
        self,
        env: FlowTTSEnv,
        reserves: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        ranked = self._ranked_particle_previews(env, reserves)
        if not ranked:
            return False
        candidates = self._close_particle_ids(
            ranked,
            keep_cap=min(len(ranked), 2),
            keep_gap=float(schedule["residual_gap"]),
            uncertainty_gate=float(schedule["uncertainty_gate"]),
        )
        for particle_id in candidates:
            if self._advance_one_step_with_preview(env, [particle_id], initial_budget, target_nfe):
                return True
        return False

    def _should_finish_best_reserve(
        self,
        env: FlowTTSEnv,
        reserves: list[int],
        schedule: dict[str, float | int],
    ) -> bool:
        ranked_reserves = self._ranked_particle_previews(env, reserves)
        if not ranked_reserves:
            return False
        ranked_all = self._ranked_previews(env)
        best_reserve = ranked_reserves[0]
        best_all = ranked_all[0] if ranked_all else best_reserve
        gap = self._score_value(best_all) - self._score_value(best_reserve)
        return (
            gap <= float(schedule["late_confirm_gap"])
            or self._uncertainty_value(best_all) >= float(schedule["uncertainty_gate"])
            or self._uncertainty_value(best_reserve) >= float(schedule["uncertainty_gate"])
        )

    def _try_force_finish_reserve(
        self,
        env: FlowTTSEnv,
        reserves: list[int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        ranked_reserves = self._ranked_particle_previews(env, reserves)
        if not ranked_reserves:
            return False
        candidate = ranked_reserves[0].particle_id
        finish_cost = self._cost_to_reach(env, candidate, 1.0) + 1
        if not self._can_afford(env, initial_budget, target_nfe, finish_cost):
            return False
        self._finish_and_preview(env, candidate, initial_budget, target_nfe)
        return True

    def _try_late_repair(
        self,
        env: FlowTTSEnv,
        finalists: list[int],
        reserves: list[int],
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        ranked = self._ranked_previews(env)
        if len(ranked) < 2:
            return False
        best = ranked[0]
        second = ranked[1]
        if (
            best.particle_id not in finalists
            and best.particle_id not in reserves
            and second.particle_id not in finalists
            and second.particle_id not in reserves
        ):
            return False
        if not self._should_refine(best, second, schedule):
            return False

        child_time = float(schedule["backward_time"])
        child_cost = self._finish_preview_cost_from_time(env, child_time)
        if not self._can_afford(env, initial_budget, target_nfe, child_cost):
            return False
        anchor = second if second.particle_id in reserves and self._score_gap(best, second) <= 0.02 else best
        try:
            child_id = env.backward(
                anchor.id,
                target_time=child_time,
                noise_policy=str(schedule["noise_policy"]),
                num_children=1,
                strength=float(schedule["backward_strength"]),
            )[0]
        except (BudgetExceededError, InvalidActionError):
            return False
        self._finish_and_preview(env, child_id, initial_budget, target_nfe)
        return True

    def _try_preview_only_probe(
        self,
        env: FlowTTSEnv,
        schedule: dict[str, float | int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        remaining = target_nfe - self._spent(env, initial_budget)
        if remaining != 1 or env.budget_left < 1:
            return False

        ranked = self._ranked_previews(env)
        if not ranked:
            return False
        best = ranked[0]
        second = ranked[1] if len(ranked) > 1 else None
        if second is not None and self._should_refine(best, second, schedule):
            anchor = second if self._score_gap(best, second) <= 0.02 else best
        elif int(schedule.get("allow_leftover_probe", 0)) > 0:
            anchor = best
        else:
            return False
        try:
            child_id = env.backward(
                anchor.id,
                target_time=float(schedule["backward_time"]),
                noise_policy=str(schedule["noise_policy"]),
                num_children=1,
                strength=float(schedule["backward_strength"]),
            )[0]
            env.preview(child_id, mode="clean_anchor", scorer="default")
        except (BudgetExceededError, InvalidActionError):
            return False
        return True

    def _advance_one_step_with_preview(
        self,
        env: FlowTTSEnv,
        particle_ids: list[int],
        initial_budget: int,
        target_nfe: int,
    ) -> bool:
        for particle_id in particle_ids:
            if not self._is_active(env, particle_id):
                continue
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

    def _single_root_checkpoints(
        self,
        env: FlowTTSEnv,
        preview_count: int,
        target_nfe: int,
    ) -> list[float]:
        eligible = [float(time) for time in env.time_grid if 0.0 < time <= 1.0]
        if preview_count <= 0 or not eligible:
            return []

        forward_budget = max(1, min(len(eligible), int(target_nfe) - preview_count))
        if preview_count == 4 and forward_budget >= 4:
            base_steps = [1, 2, 4, 6]
            scaled: list[int] = []
            for step in base_steps:
                mapped = int(round(step * forward_budget / 6.0))
                scaled.append(min(forward_budget, max(1, mapped)))
            scaled[-1] = forward_budget

            deduped_steps: list[int] = []
            for step in scaled:
                if deduped_steps and step <= deduped_steps[-1]:
                    step = min(forward_budget, deduped_steps[-1] + 1)
                if step > forward_budget:
                    break
                deduped_steps.append(step)

            checkpoints = [eligible[min(len(eligible) - 1, step - 1)] for step in deduped_steps]
            if len(checkpoints) == preview_count:
                return checkpoints

        return self._preview_ladder(env, preview_count)

    def _grid_time(self, env: FlowTTSEnv, fraction: float) -> float:
        eligible = [float(time) for time in env.time_grid if 0.0 < time <= 1.0]
        if not eligible:
            return 1.0
        position = min(len(eligible) - 1, max(0, int(round((len(eligible) - 1) * fraction))))
        return eligible[position]

    def _close_particle_ids(
        self,
        ranked: list[PreviewRecord],
        keep_cap: int,
        keep_gap: float,
        uncertainty_gate: float,
    ) -> list[int]:
        if not ranked or keep_cap <= 0:
            return []
        best = ranked[0]
        best_score = self._score_value(best)
        chosen = [best.particle_id]
        min_keep = min(2, keep_cap)
        for preview in ranked[1:]:
            if len(chosen) >= keep_cap:
                break
            gap = best_score - self._score_value(preview)
            if (
                len(chosen) < min_keep
                or gap <= keep_gap
                or self._uncertainty_value(best) >= uncertainty_gate
                or self._uncertainty_value(preview) >= uncertainty_gate
            ):
                chosen.append(preview.particle_id)
        return chosen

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

    def _should_rescue_challenger(
        self,
        best: PreviewRecord,
        challenger: PreviewRecord,
        schedule: dict[str, float | int],
    ) -> bool:
        gap = self._score_gap(best, challenger)
        return (
            gap <= float(schedule["challenger_gap"])
            or self._uncertainty_value(best) >= float(schedule["uncertainty_gate"])
            or self._uncertainty_value(challenger) >= float(schedule["uncertainty_gate"])
        )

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
