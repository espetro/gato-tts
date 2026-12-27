"""Where setup.py puts what training starts from."""
import os
from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "models"
KITTEN = Path(os.environ.get("KITTEN_DIR", MODELS / "kitten"))
MOS = Path(os.environ.get("MOS_DIR", MODELS / "mos"))
