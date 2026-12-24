"""Force the placeholder predictor in every test, regardless of the shell environment."""

import os
from pathlib import Path

import pandas  # noqa: F401  (Windows: import before torch, which some test modules load first)

os.environ["SDP_CONFIG"] = str(Path(__file__).resolve().parents[1] / "configs" / "app_test.yaml")
