"""GenEval scoring wrapper backed by the local reward server."""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any, Sequence


class GenevalBatchScorer:
    """Score generated images against GenEval metadata using reward-server."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:18085",
        timeout: float = 120.0,
        batch_size: int = 64,
        only_strict: bool = False,
    ) -> None:
        import requests
        from requests.adapters import HTTPAdapter, Retry

        self.url = str(url)
        self.timeout = float(timeout)
        self.batch_size = int(batch_size)
        self.only_strict = bool(only_strict)
        self.requests = requests
        self.session = requests.Session()
        retries = Retry(
            total=1000,
            backoff_factor=1,
            status_forcelist=[500],
            allowed_methods=False,
        )
        self.session.mount("http://", HTTPAdapter(max_retries=retries))

    def __call__(
        self,
        prompts: Sequence[str],
        images: Sequence[object],
        metadatas: Sequence[dict[str, Any]],
        only_strict: bool | None = None,
    ) -> list[dict[str, Any]]:
        del prompts
        if len(images) != len(metadatas):
            raise ValueError("images and metadatas must have the same length")

        results: list[dict[str, Any]] = []
        strict_flag = self.only_strict if only_strict is None else bool(only_strict)
        for start in range(0, len(images), self.batch_size):
            image_batch = list(images[start : start + self.batch_size])
            metadata_batch = list(metadatas[start : start + self.batch_size])
            jpeg_images = []
            for image in image_batch:
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG")
                jpeg_images.append(buffer.getvalue())

            payload = {
                "images": jpeg_images,
                "meta_datas": metadata_batch,
                "only_strict": strict_flag,
            }
            response = self.session.post(
                self.url,
                data=pickle.dumps(payload),
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = pickle.loads(response.content)

            batch_size = len(image_batch)
            for offset in range(batch_size):
                group_rewards = {
                    key: value[offset]
                    for key, value in dict(data.get("group_rewards", {})).items()
                    if offset < len(value)
                }
                group_strict_rewards = {
                    key: value[offset]
                    for key, value in dict(data.get("group_strict_rewards", {})).items()
                    if offset < len(value)
                }
                results.append(
                    {
                        "score": float(data["scores"][offset]),
                        "reward": float(data["rewards"][offset]),
                        "strict_reward": float(data["strict_rewards"][offset]),
                        "group_rewards": group_rewards,
                        "group_strict_rewards": group_strict_rewards,
                    }
                )
        return results
