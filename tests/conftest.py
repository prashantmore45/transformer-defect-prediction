"""Force the placeholder predictor in every test, regardless of the shell environment."""

import os
from pathlib import Path

os.environ["SDP_CONFIG"] = str(Path(__file__).resolve().parents[1] / "configs" / "app_test.yaml")
