"""CodeBERT-backed predictor (Milestone 9.1).

Serving wrapper around the M7 checkpoint. The checkpoint is used unchanged
(decision D3); this module only decides *how it is run* for one pasted snippet.

Concepts
--------
* Inference: running the trained model on new input, with no learning.
* Logits: the model's 9 raw output scores. Softmax turns them into 9 numbers that
  sum to 1. We call these "model scores", not probabilities: the M8 evaluation found
  the model overconfident (decision D4).
* Autocast: PyTorch's mixed-precision mode. Training and evaluation ran with bf16
  autocast on the GPU, so the CUDA path here does the same; the CPU path uses plain fp32.

Consistency with M3 and M8
--------------------------
Tokenization repeats the two steps used to build the training cache
(``sdp.data.dataset.tokenize_example``): encode with special tokens, then head-only
truncation to 512 tokens. The class is the argmax of the logits (as in the M8 dumps),
and ``truncated`` uses the M3 rule: full token count above 512, special tokens included.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sdp.data.tokenization import DEFAULT_MAX_LENGTH, Tokenizer, head_truncate
from sdp.evaluation.predictions import load_model, require_hash
from sdp.schemas import ClassProbability, PredictionResponse
from sdp.taxonomy import CLASS_NAMES, DefectClass

logger = logging.getLogger(__name__)

WARMUP_SNIPPET = "int main() { return 0; }"


@dataclass(frozen=True)
class RawOutput:
    """Model output for one snippet, before softmax."""

    logits: np.ndarray  # shape (9,), float32, class-ID order
    tokens_total: int  # full token count, special tokens included
    tokens_read: int  # tokens the model actually saw (at most 512)


def resolve_device(requested: str = "auto") -> tuple[torch.device, torch.dtype | None]:
    """Pick the device and autocast dtype.

    ``auto``: CUDA with bf16 autocast if a GPU is available, else CPU in fp32.
    ``cuda``: like auto, but raises if there is no GPU (never silently falls back).
    ``cpu``: CPU, fp32.
    """
    if requested not in ("auto", "cuda", "cpu"):
        raise ValueError(f"device must be 'auto', 'cuda' or 'cpu'; got {requested!r}")
    cuda_available = torch.cuda.is_available()
    if requested == "cuda" and not cuda_available:
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    if requested == "cpu" or not cuda_available:
        return torch.device("cpu"), None
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else None
    return torch.device("cuda"), dtype


class CodeBERTPredictor:
    """Implements the ``Predictor`` Protocol with the fine-tuned CodeBERT classifier."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Tokenizer,
        label_names: list[str],
        device: torch.device,
        dtype: torch.dtype | None = None,
        name: str = "codebert-9class",
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        if list(label_names) != CLASS_NAMES:
            raise ValueError(f"label order {list(label_names)} differs from taxonomy {CLASS_NAMES}")
        self._model = model.to(device).eval()
        self._tokenizer = tokenizer
        self._labels = [DefectClass(label) for label in label_names]
        self._device = device
        self._dtype = dtype
        self._name = name
        self._max_length = max_length
        # One forward pass at a time: simple and safe for a single-user demo.
        self._lock = threading.Lock()
        self.checkpoint_sha256: str | None = None  # set by from_checkpoint after verification

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        expected_sha256: str,
        device: str = "auto",
        name: str = "codebert-9class",
    ) -> CodeBERTPredictor:
        """Verify the checkpoint hash, load model and tokenizer offline, and warm up."""
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
        require_hash(checkpoint_path, expected_sha256, "checkpoint")  # D3: weights unchanged

        resolved_device, dtype = resolve_device(device)
        model, meta = load_model(checkpoint_path, resolved_device)

        from transformers import AutoTokenizer  # lazy: only the real model needs it

        tokenizer = AutoTokenizer.from_pretrained(meta["model_name"], local_files_only=True)
        predictor = cls(model, tokenizer, meta["label_names"], resolved_device, dtype, name=name)
        predictor.checkpoint_sha256 = expected_sha256.lower()
        predictor.logits(WARMUP_SNIPPET)  # first CUDA call is slow; pay for it at start-up
        logger.info(
            "CodeBERT predictor ready: device=%s precision=%s",
            predictor.device_name,
            predictor.precision,
        )
        return predictor

    # --- Predictor Protocol ------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_placeholder(self) -> bool:
        return False

    @property
    def device_name(self) -> str:
        return self._device.type

    @property
    def precision(self) -> str:
        return "bf16" if self._dtype is torch.bfloat16 else "fp32"

    def predict(self, code: str) -> PredictionResponse:
        """Classify one snippet; scores are softmax of the logits, in class-ID order."""
        raw = self.logits(code)
        scores = torch.softmax(torch.from_numpy(raw.logits).double(), dim=-1).tolist()
        winner = int(np.argmax(raw.logits))  # same rule as the M8 dumps
        return PredictionResponse(
            predicted_class=self._labels[winner],
            confidence=scores[winner],
            probabilities=[
                ClassProbability(label=label, probability=score)
                for label, score in zip(self._labels, scores, strict=True)
            ],
            model_name=self._name,
            is_placeholder=False,
            truncated=raw.tokens_total > self._max_length,
            tokens_total=raw.tokens_total,
            tokens_read=raw.tokens_read,
            device=self.device_name,
        )

    # --- Lower level, also used by the M9.2 verification script -------------

    def encode(self, code: str) -> tuple[list[int], int]:
        """Tokenize with head truncation; return (ids the model reads, full token count)."""
        full_ids = self._tokenizer.encode(code, add_special_tokens=True)
        sep_id = getattr(self._tokenizer, "sep_token_id", None)
        ids = head_truncate(full_ids, max_length=self._max_length, sep_token_id=sep_id)
        return ids, len(full_ids)

    def logits(self, code: str) -> RawOutput:
        """Tokenize (head truncation) and run one forward pass; return raw logits."""
        with self._lock:
            ids, tokens_total = self.encode(code)
            input_ids = torch.tensor([ids], dtype=torch.long, device=self._device)
            attention_mask = torch.ones_like(input_ids)  # one sequence, no padding
            autocast = (
                torch.autocast(device_type=self._device.type, dtype=self._dtype)
                if self._dtype is not None
                else contextlib.nullcontext()
            )
            with torch.no_grad(), autocast:
                logits = self._model(input_ids, attention_mask).float()
        return RawOutput(
            logits=logits[0].cpu().numpy().astype(np.float32),
            tokens_total=tokens_total,
            tokens_read=len(ids),
        )
