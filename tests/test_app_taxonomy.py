"""The app's class list must be the model's class list, in the same order."""

from sdp.data.taxonomy import LEAF_ORDER
from sdp.evaluation.metrics import LEAF_NAMES
from sdp.taxonomy import CLASS_NAMES, NUM_CLASSES


def test_app_taxonomy_matches_model_label_order():
    assert CLASS_NAMES == list(LEAF_NAMES)
    assert CLASS_NAMES == [c.value for c in LEAF_ORDER]
    assert NUM_CLASSES == 9
