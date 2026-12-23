"""App-facing view of the defect taxonomy.

The single source of truth is `sdp.data.taxonomy` (nine leaf classes, frozen IDs).
This module re-exports it so the API, the placeholder predictor and the tests use
exactly the class names and order the trained model uses. Until Milestone 9 this
file held a provisional six-class list from the project skeleton; do not define
class names here.
"""

from sdp.data.taxonomy import LEAF_ORDER, NUM_LEAVES, DefectClass

#: Class names in model-output order (list index == class ID).
CLASS_NAMES: list[str] = [c.value for c in LEAF_ORDER]

NUM_CLASSES: int = NUM_LEAVES

__all__ = ["CLASS_NAMES", "NUM_CLASSES", "DefectClass"]
