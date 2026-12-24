"""Model implementations and the factory that selects between them."""

import re
from pathlib import Path
from typing import Any

from sdp.config import PROJECT_ROOT
from sdp.model.base import Predictor
from sdp.model.dummy import DummyPredictor

_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


def build_predictor(config: dict[str, Any]) -> Predictor:
    """Construct the predictor named in the configuration.

    Adding a model means adding one branch here, with no other module changing.
    """
    predictor_type = config.get("type", "dummy")

    if predictor_type == "dummy":
        return DummyPredictor(seed=config.get("seed"))

    if predictor_type == "codebert":
        missing = [key for key in ("checkpoint_path", "expected_sha256") if not config.get(key)]
        if missing:
            raise ValueError(f"codebert predictor config is missing: {missing}")
        if not _SHA256_PATTERN.fullmatch(str(config["expected_sha256"])):
            raise ValueError("expected_sha256 must be the full 64-character hex SHA-256")
        checkpoint = Path(config["checkpoint_path"])
        if not checkpoint.is_absolute():
            checkpoint = PROJECT_ROOT / checkpoint
        # Imported here so dummy mode and the test suite never load torch/transformers.
        # Windows: pandas (pyarrow) must be imported before torch, or pyarrow prints an
        # access-violation traceback. Importing it here keeps that order in the server.
        import pandas  # noqa: F401

        from sdp.model.codebert import CodeBERTPredictor

        return CodeBERTPredictor.from_checkpoint(
            checkpoint,
            expected_sha256=str(config["expected_sha256"]),
            device=config.get("device", "auto"),
            name=config.get("name", "codebert-9class-v1"),
        )

    raise ValueError(
        f"Unknown predictor type: {predictor_type!r}. Available: ['dummy', 'codebert']"
    )
