"""CodeBERTPredictor unit tests: tiny random encoder, stub tokenizer, no GPU or checkpoint."""

import numpy as np
import pytest
import torch
from transformers import RobertaConfig, RobertaModel

from sdp.data.taxonomy import LEAF_ORDER
from sdp.model import build_predictor
from sdp.model.base import Predictor
from sdp.model.classifier import CodeBERTClassifier
from sdp.model.codebert import CodeBERTPredictor, resolve_device
from sdp.taxonomy import CLASS_NAMES, DefectClass


class StubTokenizer:
    """Returns `n_tokens` ids: [CLS]=0, filler, [SEP]=2 (special tokens included)."""

    sep_token_id = 2

    def __init__(self, n_tokens: int) -> None:
        self.n_tokens = n_tokens

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [0] + [5] * (self.n_tokens - 2) + [2]


def make_predictor(n_tokens: int = 20) -> CodeBERTPredictor:
    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=100,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=520,  # RoBERTa positions start at 2, so 512 tokens need 514
        pad_token_id=1,
        type_vocab_size=1,
    )
    model = CodeBERTClassifier(RobertaModel(config, add_pooling_layer=False), num_labels=9)
    return CodeBERTPredictor(
        model, StubTokenizer(n_tokens), CLASS_NAMES, torch.device("cpu"), dtype=None
    )


def test_implements_predictor_protocol():
    predictor = make_predictor()
    assert isinstance(predictor, Predictor)
    assert predictor.is_placeholder is False


def test_scores_cover_all_classes_in_order_and_sum_to_one():
    response = make_predictor().predict("int main() {}")
    assert [p.label for p in response.probabilities] == [DefectClass(n) for n in CLASS_NAMES]
    assert sum(p.probability for p in response.probabilities) == pytest.approx(1.0)
    assert response.is_placeholder is False
    assert response.device == "cpu"


def test_predicted_class_is_argmax_of_logits():
    predictor = make_predictor()
    raw = predictor.logits("int main() {}")
    response = predictor.predict("int main() {}")
    assert response.predicted_class == LEAF_ORDER[int(np.argmax(raw.logits))]
    assert response.confidence == max(p.probability for p in response.probabilities)


def test_same_input_gives_identical_logits():
    predictor = make_predictor()
    first = predictor.logits("int main() {}").logits
    second = predictor.logits("int main() {}").logits
    assert np.array_equal(first, second)  # eval mode: dropout off


@pytest.mark.parametrize(
    ("n_tokens", "truncated", "tokens_read"),
    [(20, False, 20), (512, False, 512), (513, True, 512), (2000, True, 512)],
)
def test_truncation_flag_matches_m3_rule(n_tokens, truncated, tokens_read):
    response = make_predictor(n_tokens).predict("x")
    assert response.truncated is truncated
    assert response.tokens_total == n_tokens
    assert response.tokens_read == tokens_read


def test_wrong_label_order_is_rejected():
    with pytest.raises(ValueError, match="differs from taxonomy"):
        CodeBERTPredictor(
            torch.nn.Identity(),
            StubTokenizer(10),
            list(reversed(CLASS_NAMES)),
            torch.device("cpu"),
        )


def test_resolve_device_cpu():
    assert resolve_device("cpu") == (torch.device("cpu"), None)


def test_resolve_device_auto_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == (torch.device("cpu"), None)


def test_resolve_device_cuda_requested_but_missing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="not available"):
        resolve_device("cuda")


def test_resolve_device_auto_with_cuda_uses_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert resolve_device("auto") == (torch.device("cuda"), torch.bfloat16)


def test_resolve_device_rejects_unknown_value():
    with pytest.raises(ValueError, match="device must be"):
        resolve_device("tpu")


def test_factory_requires_checkpoint_settings():
    with pytest.raises(ValueError, match="missing"):
        build_predictor({"type": "codebert"})


def test_factory_rejects_malformed_hash():
    with pytest.raises(ValueError, match="64-character"):
        build_predictor(
            {"type": "codebert", "checkpoint_path": "x.pt", "expected_sha256": "not-a-hash"}
        )


def test_factory_unknown_type_lists_available():
    with pytest.raises(ValueError, match="codebert"):
        build_predictor({"type": "nope"})


def test_encode_applies_head_truncation_with_sep():
    ids, total = make_predictor(600).encode("x")
    assert total == 600
    assert len(ids) == 512
    assert ids[0] == 0 and ids[-1] == 2  # [CLS] kept, last token forced to [SEP]
