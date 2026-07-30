"""Injectable raw-logit cross-encoder scorer."""

from __future__ import annotations

from dataclasses import dataclass
import random
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from enterprise_rag.rerank.config import RerankerConfig


class PairScorer(Protocol):
    model_parameter_count: int
    environment: dict[str, str | int | None]

    def score_pairs(
        self, queries: Sequence[str], passages: Sequence[str]
    ) -> np.ndarray: ...

    def tokenization_diagnostics(
        self, queries: Sequence[str], passages: Sequence[str]
    ) -> dict[str, list[int]]: ...


def set_determinism(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for formal reranker inference")
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@dataclass
class TransformersPairScorer:
    config: RerankerConfig
    cache_directory: Path

    def __post_init__(self) -> None:
        import platform
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        set_determinism(self.config.inference["seed"])
        snapshot = snapshot_download(
            repo_id=self.config.model["model_id"],
            revision=self.config.model["model_revision"],
            cache_dir=str(self.cache_directory),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False
        )
        self.tokenizer.truncation_side = self.config.tokenizer["truncation_side"]
        self.model = AutoModelForSequenceClassification.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
            attn_implementation="eager",
        ).to("cuda")
        self.model.eval()
        self.model_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.environment = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "tokenizers": __import__("tokenizers").__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0),
        }

    def tokenization_diagnostics(
        self, queries: Sequence[str], passages: Sequence[str]
    ) -> dict[str, list[int]]:
        if len(queries) != len(passages):
            raise ValueError("query/passage pair counts differ")
        output = {
            "query_raw": [], "passage_raw": [], "pair_untruncated": [],
            "query_with_special": [], "query_deleted": [],
            "passage_deleted": [], "input_truncated": [],
        }
        analysis_batch = 256
        for start in range(0, len(queries), analysis_batch):
            q = list(queries[start : start + analysis_batch])
            p = list(passages[start : start + analysis_batch])
            q_raw = self.tokenizer(q, add_special_tokens=False, truncation=False)
            p_raw = self.tokenizer(p, add_special_tokens=False, truncation=False)
            q_special = self.tokenizer(q, add_special_tokens=True, truncation=False)
            pairs = self.tokenizer(
                q, p, add_special_tokens=True, truncation=False
            )
            truncated = self.tokenizer(
                q,
                p,
                add_special_tokens=True,
                truncation=self.config.tokenizer["truncation"],
                max_length=self.config.tokenizer["max_length"],
                padding=False,
            )
            for index in range(len(q)):
                q_len = len(q_raw["input_ids"][index])
                p_len = len(p_raw["input_ids"][index])
                sequence_ids = truncated.sequence_ids(index)
                kept_q = sum(value == 0 for value in sequence_ids)
                kept_p = sum(value == 1 for value in sequence_ids)
                output["query_raw"].append(q_len)
                output["passage_raw"].append(p_len)
                output["query_with_special"].append(
                    len(q_special["input_ids"][index])
                )
                output["pair_untruncated"].append(
                    len(pairs["input_ids"][index])
                )
                output["query_deleted"].append(q_len - kept_q)
                output["passage_deleted"].append(p_len - kept_p)
                output["input_truncated"].append(
                    len(truncated["input_ids"][index])
                )
        max_length = self.config.tokenizer["max_length"]
        if any(length > max_length for length in output["input_truncated"]):
            raise ValueError(
                f"longest_first produced an input longer than {max_length}"
            )
        return output

    def score_pairs(
        self, queries: Sequence[str], passages: Sequence[str]
    ) -> np.ndarray:
        import torch

        if len(queries) != len(passages):
            raise ValueError("query/passage pair counts differ")
        scores: list[np.ndarray] = []
        batch_size = self.config.inference["batch_size"]
        with torch.inference_mode():
            for start in range(0, len(queries), batch_size):
                encoded = self.tokenizer(
                    list(queries[start : start + batch_size]),
                    list(passages[start : start + batch_size]),
                    padding=self.config.tokenizer["padding"],
                    truncation=self.config.tokenizer["truncation"],
                    max_length=self.config.tokenizer["max_length"],
                    return_tensors="pt",
                )
                encoded = {key: value.to("cuda") for key, value in encoded.items()}
                logits = self.model(**encoded).logits.reshape(-1)
                scores.append(logits.detach().to(torch.float32).cpu().numpy())
        result = np.concatenate(scores).astype(np.float32, copy=False)
        if result.shape != (len(queries),) or not np.isfinite(result).all():
            raise ValueError("invalid raw reranker logits")
        return result
