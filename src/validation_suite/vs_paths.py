"""paths for the validation suite: src/validation_suite -> repo root"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
REPO = SRC.parent
RESULTS = Path(os.environ.get("VS_RESULTS", REPO / "results" / "validation_suite"))
MD = REPO / "md" / "validation_suite"
for p in (str(SRC), str(SRC / "theory_extensions")):
    if p not in sys.path:
        sys.path.insert(0, p)
