"""API tests for the CodeBERT predictor path (Milestone 9.5; report Table 7.4).

Group 1 always runs: a tiny random-weight CodeBERTPredictor sits behind the real API,
so no checkpoint or GPU is needed. Group 2 runs only when the trained checkpoint and the
M6/M8 artifacts are on disk (it skips on a fresh clone): it sends real validation files
through /predict and compares the answers with the stored offline evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import RobertaConfig, RobertaModel

from sdp.api.main import app, get_predictor
from sdp.config import PROJECT_ROOT, load_config
from sdp.data.dataset import MANIFEST_9CLASS_PATH, SOURCES_DIR
from sdp.data.taxonomy import ID_TO_LEAF
from sdp.data.tokenization import _decode
from sdp.evaluation.predictions import LOGIT_COLUMNS, read_dump
from sdp.model import build_predictor
from sdp.model.classifier import CodeBERTClassifier
from sdp.model.codebert import CodeBERTPredictor
from sdp.model.dummy import DummyPredictor
from sdp.schemas import MAX_CODE_LENGTH
from sdp.taxonomy import CLASS_NAMES

SAMPLE_PROGRAM = (
    "#include <iostream>\n"
    "int main() {\n"
    "    int n;\n"
    "    std::cin >> n;\n"
    "    std::cout << n * 2 << std::endl;\n"
    "    return 0;\n"
    "}\n"
)


@pytest.fixture(autouse=True)
def clear_overrides():
    yield
    app.dependency_overrides.clear()


def serve(predictor) -> TestClient:
    """A test client whose /predict and /health use `predictor`."""
    app.dependency_overrides[get_predictor] = lambda: predictor
    return TestClient(app)


# --- Group 1: always runs, tiny random model --------------------------------------------------


class StubTokenizer:
    """Returns `n_tokens` ids: [CLS]=0, filler, [SEP]=2 (special tokens included)."""

    sep_token_id = 2

    def __init__(self, n_tokens: int) -> None:
        self.n_tokens = n_tokens

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [0] + [5] * (self.n_tokens - 2) + [2]


def tiny_predictor(n_tokens: int) -> CodeBERTPredictor:
    # Same tiny model as tests/test_codebert_predictor.py
    # (kept local so test files stay independent).
    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=100,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=520,
        pad_token_id=1,
        type_vocab_size=1,
    )
    model = CodeBERTClassifier(RobertaModel(config, add_pooling_layer=False), num_labels=9)
    return CodeBERTPredictor(
        model, StubTokenizer(n_tokens), CLASS_NAMES, torch.device("cpu"), dtype=None
    )


class CountingPredictor(DummyPredictor):
    def __init__(self) -> None:
        super().__init__(seed=0)
        self.calls = 0

    def predict(self, code):
        self.calls += 1
        return super().predict(code)


@pytest.mark.parametrize(
    ("n_tokens", "truncated", "tokens_read"), [(512, False, 512), (513, True, 512)]
)
def test_api_sets_truncation_flag(n_tokens, truncated, tokens_read):  # TC-18
    with serve(tiny_predictor(n_tokens)) as client:
        body = client.post("/predict", json={"code": "int main() {}"}).json()
    assert body["truncated"] is truncated
    assert body["tokens_total"] == n_tokens
    assert body["tokens_read"] == tokens_read


def test_api_reports_real_predictor_not_placeholder():  # TC-16, TC-20
    with serve(tiny_predictor(20)) as client:
        prediction = client.post("/predict", json={"code": "int main() {}"}).json()
        health = client.get("/health").json()
    assert prediction["is_placeholder"] is False
    assert [p["label"] for p in prediction["probabilities"]] == CLASS_NAMES
    assert sum(p["probability"] for p in prediction["probabilities"]) == pytest.approx(1.0)
    assert health["is_placeholder"] is False
    assert health["device"] == "cpu"
    assert health["precision"] == "fp32"
    assert health["checkpoint_sha256"] is None  # only from_checkpoint records a verified hash


@pytest.mark.parametrize(
    "bad_code",
    ["", " \n\t ", "x" * (MAX_CODE_LENGTH + 1)],
    ids=["empty", "whitespace-only", "oversized"],
)
def test_invalid_input_never_reaches_predictor(bad_code):  # TC-17
    predictor = CountingPredictor()
    with serve(predictor) as client:
        response = client.post("/predict", json={"code": bad_code})
    assert response.status_code == 422
    assert predictor.calls == 0


# --- Group 2: needs the trained checkpoint and the M6/M8 artifacts ----------------------------

REAL_SETTINGS = load_config(PROJECT_ROOT / "configs" / "app.yaml")["predictor"]
CHECKPOINT = PROJECT_ROOT / REAL_SETTINGS["checkpoint_path"]
VAL_DUMP_PATH = PROJECT_ROOT / "reports" / "m8" / "val_predictions.parquet"
REAL_MODEL_AVAILABLE = all(
    path.exists() for path in (CHECKPOINT, VAL_DUMP_PATH, MANIFEST_9CLASS_PATH, SOURCES_DIR)
)
needs_real_model = pytest.mark.skipif(
    not REAL_MODEL_AVAILABLE, reason="trained checkpoint or M6/M8 artifacts not on disk"
)


def confident_validation_files() -> list[tuple[str, str, str]]:
    """One validation file per predicted class: the one the M8 dump is most sure about."""
    if not REAL_MODEL_AVAILABLE:
        return []
    dump = read_dump(VAL_DUMP_PATH)
    sorted_logits = np.sort(dump[list(LOGIT_COLUMNS)].to_numpy(dtype=float), axis=1)
    dump = dump.assign(margin=sorted_logits[:, -1] - sorted_logits[:, -2])
    top = dump.sort_values("margin", ascending=False).groupby("y_pred").head(1)
    manifest = pd.read_parquet(MANIFEST_9CLASS_PATH).set_index("submission_id")
    return [
        (
            row.submission_id,
            manifest.at[row.submission_id, "rel_path"],
            ID_TO_LEAF[int(row.y_pred)].value,
        )
        for row in top.itertuples()
    ]


CONFIDENT_FILES = confident_validation_files()


@pytest.fixture(scope="module")
def real_predictor():
    return build_predictor({**REAL_SETTINGS, "type": "codebert"})


@needs_real_model
def test_health_reports_trained_model(real_predictor):  # TC-15, TC-20
    with serve(real_predictor) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_name"] == REAL_SETTINGS["name"]
    assert body["is_placeholder"] is False
    assert body["checkpoint_sha256"] == str(REAL_SETTINGS["expected_sha256"]).lower()
    assert body["device"] in ("cuda", "cpu")


@needs_real_model
def test_valid_program_returns_nine_scores(real_predictor):  # TC-16
    with serve(real_predictor) as client:
        body = client.post("/predict", json={"code": SAMPLE_PROGRAM}).json()
    labels = [p["label"] for p in body["probabilities"]]
    scores = [p["probability"] for p in body["probabilities"]]
    assert labels == CLASS_NAMES
    assert sum(scores) == pytest.approx(1.0)
    assert body["predicted_class"] in labels
    assert body["confidence"] == max(scores)
    assert body["is_placeholder"] is False
    assert body["truncated"] is False


@needs_real_model
def test_long_input_is_truncated_and_flagged(real_predictor):  # TC-18
    code = "int main() {\n" + "int a = 1;\n" * 400 + "}\n"
    with serve(real_predictor) as client:
        body = client.post("/predict", json={"code": code}).json()
    assert body["truncated"] is True
    assert body["tokens_total"] > 512
    assert body["tokens_read"] == 512


@needs_real_model
def test_crlf_input_gets_a_valid_response(real_predictor):
    code = SAMPLE_PROGRAM.replace("\n", "\r\n")
    with serve(real_predictor) as client:
        response = client.post("/predict", json={"code": code})
    assert response.status_code == 200
    body = response.json()
    assert [p["label"] for p in body["probabilities"]] == CLASS_NAMES
    assert sum(p["probability"] for p in body["probabilities"]) == pytest.approx(1.0)


@needs_real_model
@pytest.mark.parametrize(
    ("submission_id", "rel_path", "expected_class"),
    CONFIDENT_FILES,
    ids=[f[2] for f in CONFIDENT_FILES],
)
def test_matches_offline_evaluation(
    real_predictor, submission_id, rel_path, expected_class
):  # TC-19
    code = _decode((SOURCES_DIR / rel_path).read_bytes())
    if len(code) > MAX_CODE_LENGTH:
        pytest.skip(f"{submission_id} is longer than the API limit")
    with serve(real_predictor) as client:
        body = client.post("/predict", json={"code": code}).json()
    assert body["predicted_class"] == expected_class
