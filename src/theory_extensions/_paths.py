"""sys.path / package-alias setup so the solver modules import from a plain checkout (no install needed)."""
import sys, types, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
SRC = Path(__file__).resolve().parents[1]
REPO = SRC.parent
for p in (SRC / "menahem_new", SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if "project3_code" not in sys.modules:           # pyproject maps project3_code -> src
    m = types.ModuleType("project3_code"); m.__path__ = [str(SRC)]; sys.modules["project3_code"] = m
import numpy as np, scipy.integrate
if not hasattr(scipy.integrate, "simps"): scipy.integrate.simps = scipy.integrate.simpson
if not hasattr(np, "trapz"): np.trapz = np.trapezoid
if not hasattr(np, "trapezoid"): np.trapezoid = np.trapz
RESULTS = REPO / "results" / "theory_extensions"
