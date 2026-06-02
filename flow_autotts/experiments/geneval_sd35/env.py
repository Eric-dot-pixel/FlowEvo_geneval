"""Online SD3.5 environment scored by GenEval."""

from __future__ import annotations

from flow_autotts.experiments.pickscore_sd35.env import (  # reuse unchanged sampler logic
    SD35EnvConfig,
    SD35PickScoreEnv,
    SD35Resources as PickScoreSD35Resources,
    _move_text_encoders,
    _torch_dtype,
)
from flow_autotts.experiments.geneval_sd35.scoring import GenevalBatchScorer


class SD35Resources(PickScoreSD35Resources):
    """Shared heavyweight model resources reused across prompt episodes."""

    @classmethod
    def load(
        cls,
        model_path="SD_3.5_med",
        geneval_url: str = "http://127.0.0.1:18085",
        device: str = "cuda",
        text_encoder_device: str | None = None,
        offload_text_encoders_after_encode: bool = False,
        score_device: str | None = None,
        dtype: str = "bfloat16",
        score_dtype: str = "float32",
        num_steps: int = 10,
        local_files_only: bool = False,
        progress: bool = False,
        reward_timeout: float = 120.0,
        reward_batch_size: int = 64,
    ) -> "SD35Resources":
        del score_device, score_dtype
        import torch
        from diffusers import StableDiffusion3Pipeline

        torch_dtype = _torch_dtype(torch, dtype)
        pipeline = StableDiffusion3Pipeline.from_pretrained(
            str(model_path),
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        )
        pipeline = pipeline.to(device)
        pipeline.set_progress_bar_config(disable=not progress, leave=False)
        pipeline.scheduler.set_timesteps(int(num_steps), device=device)
        encoder_device = text_encoder_device or device

        pipeline.vae.to(device=device, dtype=torch.float32)
        if encoder_device != device:
            _move_text_encoders(pipeline, encoder_device)
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        elif offload_text_encoders_after_encode:
            pipeline.transformer.to("cpu")
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        if hasattr(pipeline, "safety_checker"):
            pipeline.safety_checker = None

        scorer = GenevalBatchScorer(
            url=geneval_url,
            timeout=reward_timeout,
            batch_size=reward_batch_size,
            only_strict=False,
        )
        return cls(
            pipeline=pipeline,
            scorer=scorer,
            torch=torch,
            device=device,
            text_encoder_device=encoder_device,
            offload_text_encoders_after_encode=bool(offload_text_encoders_after_encode),
            dtype=torch_dtype,
            timesteps=pipeline.scheduler.timesteps.detach().clone(),
            sigmas=pipeline.scheduler.sigmas.detach().clone(),
        )


class SD35GenevalEnv(SD35PickScoreEnv):
    """Controller environment backed by SD3.5 Medium and GenEval reward-server."""

    def __init__(self, *args, metadata=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.metadata = dict(metadata or {})

    def _score_latents(self, latents):
        image = self._decode_latents(latents)
        result = self.resources.scorer(
            [self.prompt],
            [image],
            [self.metadata],
            only_strict=False,
        )[0]
        score = float(result["score"])
        score_dict = {
            "geneval_score": score,
            "geneval_reward": float(result["reward"]),
            "geneval_strict_reward": float(result["strict_reward"]),
        }
        for key, value in result["group_rewards"].items():
            score_dict[f"group_reward/{key}"] = float(value)
        for key, value in result["group_strict_rewards"].items():
            score_dict[f"group_strict_reward/{key}"] = float(value)
        return score, score_dict
