"""Run a sharded best-of-4 deterministic ODE baseline and build a compact summary."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from flow_autotts.experiments.geneval_sd35.build_bestof4_baseline_summary import (
    build_bestof4_baseline_summary,
)
from flow_autotts.experiments.geneval_sd35.dataset import PromptSample, sample_prompt_file
from flow_autotts.experiments.geneval_sd35.env import (
    SD35EnvConfig,
    SD35GenevalEnv,
    SD35Resources,
)


TRIAL_SEED_STRIDE = 104_729


def _split_devices(value: str) -> list[str]:
    devices = [item.strip() for item in value.replace(",", " ").split()]
    return [device for device in devices if device]


def _slug_beta(beta: float) -> str:
    text = f"{float(beta):g}"
    return text.replace("-", "m").replace(".", "p")


def _default_dataset_dir(repo_root: Path) -> Path:
    return repo_root.parent / "flow_grpo" / "dataset" / "geneval"


def _default_model_path(repo_root: Path) -> Path | str:
    local_path = repo_root / "SD_3.5_med"
    return local_path if local_path.exists() else "stabilityai/stable-diffusion-3.5-medium"


def _trial_seed(base_seed: int, trial_index: int) -> int:
    return int(base_seed) + (int(trial_index) + 1) * TRIAL_SEED_STRIDE


def _bestof4_behavior_summary(total_nfe: int, single_ode_nfe: int) -> str:
    return (
        "best-of-4 deterministic ODE "
        f"(spawn=4.00, forward={float(total_nfe):.2f}, "
        f"nfe={float(total_nfe):.2f}, single_ode_nfe={single_ode_nfe})"
    )


def _select_samples(
    *,
    dataset_dir: Path,
    split: str,
    sample_size: int,
    sample_seed: int,
    num_shards: int,
    shard_index: int,
) -> tuple[list[PromptSample], list[int]]:
    all_samples = sample_prompt_file(
        dataset_dir=dataset_dir,
        split=split,
        sample_size=sample_size,
        seed=sample_seed,
    )
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    ranked = [
        (rank, sample)
        for rank, sample in enumerate(all_samples)
        if rank % num_shards == shard_index
    ]
    return [sample for _rank, sample in ranked], [rank for rank, _sample in ranked]


def _deterministic_ode_answer(
    *,
    resources: SD35Resources,
    prompt: str,
    metadata: dict[str, Any],
    seed: int,
    single_ode_nfe: int,
    resolution: int,
    guidance_scale: float,
    noise_level: float,
    sde_type: str,
) -> tuple[float | None, int]:
    env = SD35GenevalEnv(
        resources=resources,
        prompt=prompt,
        metadata=metadata,
        seed=seed,
        budget=single_ode_nfe,
        config=SD35EnvConfig(
            resolution=resolution,
            num_steps=single_ode_nfe,
            guidance_scale=guidance_scale,
            noise_level=noise_level,
            sde_type=sde_type,
        ),
    )
    particle_id = env.spawn(1)[0]
    for target_time in env.time_grid[1:]:
        env.forward(particle_id, target_time=target_time, solver="euler")
    answer = env.answer(rule="latest_active")
    return answer.reward, int(answer.nfe_used)


def _evaluate_worker(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = Path(args.dataset).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    shard_dir = Path(args.output_dir).expanduser().resolve()
    shard_dir.mkdir(parents=True, exist_ok=True)

    single_ode_nfe = int(args.single_ode_nfe)
    total_nfe = int(args.total_nfe)
    beta = float(args.beta)

    samples, sample_ranks = _select_samples(
        dataset_dir=dataset_dir,
        split=args.split,
        sample_size=int(args.sample_size),
        sample_seed=int(args.sample_seed),
        num_shards=int(args.num_shards),
        shard_index=int(args.shard_index),
    )

    resources = SD35Resources.load(
        model_path=model_path,
        geneval_url=args.geneval_url,
        device=args.device,
        text_encoder_device=args.text_encoder_device or args.device,
        offload_text_encoders_after_encode=bool(args.offload_text_encoders_after_encode),
        score_device=args.score_device or args.device,
        dtype=args.dtype,
        score_dtype=args.score_dtype,
        num_steps=single_ode_nfe,
        local_files_only=not bool(args.allow_remote_files),
        progress=bool(args.progress),
    )

    episodes: list[dict[str, Any]] = []
    for local_rank, sample in enumerate(samples):
        sample_rank = int(sample_ranks[local_rank])
        base_seed = int(sample.seed)
        trial_rewards: list[float | None] = []
        trial_nfes: list[int] = []
        for trial_index in range(4):
            reward, answer_nfe = _deterministic_ode_answer(
                resources=resources,
                prompt=sample.prompt,
                metadata=sample.metadata,
                seed=_trial_seed(base_seed, trial_index),
                single_ode_nfe=single_ode_nfe,
                resolution=int(args.resolution),
                guidance_scale=float(args.guidance_scale),
                noise_level=float(args.noise_level),
                sde_type=args.sde_type,
            )
            trial_rewards.append(reward)
            trial_nfes.append(answer_nfe)
            resources.prompt_cache.clear()
            if str(resources.device).startswith("cuda") and hasattr(resources.torch, "cuda"):
                resources.torch.cuda.empty_cache()

        best_trial = max(
            range(4),
            key=lambda index: (
                float("-inf") if trial_rewards[index] is None else float(trial_rewards[index])
            ),
        )
        episodes.append(
            {
                "sample_rank": sample_rank,
                "prompt_index": int(sample.index),
                "prompt": sample.prompt,
                "metadata": sample.metadata,
                "base_seed": base_seed,
                "best_of": 4,
                "selected_trial": int(best_trial),
                "selected_seed": _trial_seed(base_seed, best_trial),
                "selected_answer_nfe": int(trial_nfes[best_trial]),
                "total_nfe": total_nfe,
                "reward": trial_rewards[best_trial],
            }
        )

    rewards = [float(item["reward"]) for item in episodes if item.get("reward") is not None]
    reward_per_nfes = [
        float(item["reward"]) / float(item["total_nfe"])
        for item in episodes
        if item.get("reward") is not None and item.get("total_nfe") not in {None, 0}
    ]
    action_statistics = {
        "answer": 4.0,
        "forward": float(total_nfe),
        "mean_nfe": float(total_nfe),
        "spawn": 4.0,
    }
    raw_result = {
        "beta": beta,
        "num_samples": len(samples),
        "final_reward": mean(rewards) if rewards else None,
        "nfe": float(total_nfe),
        "reward_per_nfe": mean(reward_per_nfes) if reward_per_nfes else None,
        "episodes": episodes,
        "action_statistics": action_statistics,
        "behavior_summary": _bestof4_behavior_summary(total_nfe, single_ode_nfe),
    }
    compact_row = {
        "beta": beta,
        "reward": raw_result["final_reward"],
        "nfe": float(total_nfe),
        "reward_per_nfe": raw_result["reward_per_nfe"],
        "action_statistics": action_statistics,
        "behavior_summary": raw_result["behavior_summary"],
    }
    round_result = {
        "round_id": 0,
        "controller_name": "BestOf4DeterministicOdeBaseline",
        "controller_key": "bestof4_ode",
        "beta_sweep": [compact_row],
        "pareto_frontier": [compact_row],
        "raw_results": [raw_result],
    }
    history = {
        "experiment": "geneval_sd35",
        "dataset": str(dataset_dir),
        "split": args.split,
        "sample_size": int(args.sample_size),
        "evaluated_sample_size": len(samples),
        "sample_seed": int(args.sample_seed),
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
        "model_path": str(model_path),
        "geneval_url": args.geneval_url,
        "device": args.device,
        "text_encoder_device": args.text_encoder_device or args.device,
        "score_device": args.score_device or args.device,
        "dtype": args.dtype,
        "betas": [beta],
        "budget": int(args.budget),
        "target_total_nfe": int(args.target_total_nfe),
        "single_ode_nfe": single_ode_nfe,
        "rounds": [round_result],
    }
    history_path = shard_dir / "history.json"
    history_path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    summary_path = shard_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "experiment": history["experiment"],
                "sample_size": history["sample_size"],
                "evaluated_sample_size": history["evaluated_sample_size"],
                "sample_seed": history["sample_seed"],
                "num_shards": history["num_shards"],
                "shard_index": history["shard_index"],
                "betas": history["betas"],
                "budget": history["budget"],
                "rounds": [
                    {
                        "round_id": 0,
                        "controller": "bestof4_ode",
                        "controller_name": "BestOf4DeterministicOdeBaseline",
                        "beta_sweep": [compact_row],
                        "pareto_frontier": [compact_row],
                    }
                ],
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return {
        "history_path": str(history_path),
        "summary_path": str(summary_path),
        "num_samples": len(samples),
        "beta": beta,
        "single_ode_nfe": single_ode_nfe,
        "total_nfe": total_nfe,
    }


def _run_main(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(args.repo_root).expanduser().resolve()
    source_root = Path(args.source_root).expanduser().resolve()
    compact_output_dir = Path(args.output_dir).expanduser().resolve()
    devices = _split_devices(args.devices)
    if not devices:
        raise ValueError("--devices must contain at least one device")
    text_devices = _split_devices(args.text_encoder_devices or "")
    score_devices = _split_devices(args.score_devices or "")
    if text_devices and len(text_devices) not in {1, len(devices)}:
        raise ValueError("--text-encoder-devices must have length 1 or match --devices")
    if score_devices and len(score_devices) not in {1, len(devices)}:
        raise ValueError("--score-devices must have length 1 or match --devices")

    betas = [float(item) for item in args.betas]
    target_nfes = [int(item) for item in args.target_nfes]
    if len(betas) != len(target_nfes):
        raise ValueError("--betas and --target-nfes must have the same length")

    source_root.mkdir(parents=True, exist_ok=True)
    run_manifest: dict[str, Any] = {
        "source_root": str(source_root),
        "output_dir": str(compact_output_dir),
        "devices": devices,
        "betas": betas,
        "target_nfes": target_nfes,
        "runs": [],
    }

    for beta, target_total_nfe in zip(betas, target_nfes, strict=True):
        single_ode_nfe = max(1, int(target_total_nfe) // 4)
        actual_total_nfe = int(single_ode_nfe * 4)
        beta_dir = source_root / f"beta_{_slug_beta(beta)}_target_{target_total_nfe}_single_{single_ode_nfe}"
        beta_dir.mkdir(parents=True, exist_ok=True)

        procs: list[tuple[int, str, Path, subprocess.Popen[str]]] = []
        for shard_index, device in enumerate(devices):
            shard_dir = beta_dir / f"shard_{shard_index:02d}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-m",
                "flow_autotts.experiments.geneval_sd35.bestof4_ode_baseline",
                "--worker",
                "--repo-root",
                str(repo_root),
                "--dataset",
                args.dataset,
                "--split",
                args.split,
                "--sample-size",
                str(args.sample_size),
                "--sample-seed",
                str(args.sample_seed),
                "--num-shards",
                str(len(devices)),
                "--shard-index",
                str(shard_index),
                "--beta",
                str(beta),
                "--budget",
                str(args.budget),
                "--target-total-nfe",
                str(target_total_nfe),
                "--single-ode-nfe",
                str(single_ode_nfe),
                "--total-nfe",
                str(actual_total_nfe),
                "--output-dir",
                str(shard_dir),
                "--model",
                args.model,
                "--geneval-url",
                args.geneval_url,
                "--resolution",
                str(args.resolution),
                "--guidance-scale",
                str(args.guidance_scale),
                "--noise-level",
                str(args.noise_level),
                "--sde-type",
                args.sde_type,
                "--score-dtype",
                args.score_dtype,
                "--device",
                device,
            ]
            if args.text_encoder_devices:
                text_device = text_devices[0] if len(text_devices) == 1 else text_devices[shard_index]
                cmd.extend(["--text-encoder-device", text_device])
            if args.score_devices:
                score_device = score_devices[0] if len(score_devices) == 1 else score_devices[shard_index]
                cmd.extend(["--score-device", score_device])
            if args.dtype:
                cmd.extend(["--dtype", args.dtype])
            if args.allow_remote_files:
                cmd.append("--allow-remote-files")
            if args.progress:
                cmd.append("--progress")
            if args.offload_text_encoders_after_encode:
                cmd.append("--offload-text-encoders-after-encode")

            (shard_dir / "command.json").write_text(
                json.dumps(cmd, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            stdout = (shard_dir / "stdout.log").open("w", encoding="utf-8")
            stderr = (shard_dir / "stderr.log").open("w", encoding="utf-8")
            proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, text=True)
            stdout.close()
            stderr.close()
            procs.append((shard_index, device, shard_dir, proc))

        failures: list[str] = []
        for shard_index, device, shard_dir, proc in procs:
            returncode = proc.wait()
            if returncode != 0:
                failures.append(
                    f"beta={beta} shard {shard_index} on {device}: rc={returncode}, dir={shard_dir}"
                )
        if failures:
            raise RuntimeError("; ".join(failures))

        run_manifest["runs"].append(
            {
                "beta": beta,
                "target_total_nfe": int(target_total_nfe),
                "single_ode_nfe": single_ode_nfe,
                "actual_total_nfe": actual_total_nfe,
                "beta_dir": str(beta_dir),
            }
        )

    compact_manifest = build_bestof4_baseline_summary(source_root, compact_output_dir)
    run_manifest["compact_manifest"] = compact_manifest
    (compact_output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return run_manifest


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo-root", default=str(repo_root))
    parser.add_argument("--dataset", default=str(_default_dataset_dir(repo_root)))
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--devices", default="cuda:0 cuda:1 cuda:2 cuda:3")
    parser.add_argument("--text-encoder-devices", default="")
    parser.add_argument("--score-devices", default="")
    parser.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--target-nfes", type=int, nargs="+", default=[8, 20, 36, 48, 64])
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--budget", type=int, default=64)
    parser.add_argument("--target-total-nfe", type=int, default=8)
    parser.add_argument("--single-ode-nfe", type=int, default=2)
    parser.add_argument("--total-nfe", type=int, default=8)
    parser.add_argument("--source-root", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=str(_default_model_path(repo_root)))
    parser.add_argument("--geneval-url", default="http://127.0.0.1:18085")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-encoder-device", default=None)
    parser.add_argument("--offload-text-encoders-after-encode", action="store_true")
    parser.add_argument("--score-device", default=None)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--score-dtype", default="float32")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--noise-level", type=float, default=0.7)
    parser.add_argument("--sde-type", choices=["sde", "cps"], default="sde")
    parser.add_argument("--allow-remote-files", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()

    if args.worker:
        result = _evaluate_worker(args)
    else:
        if not args.source_root:
            raise ValueError("--source-root is required in coordinator mode")
        result = _run_main(args)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
