import sys
from pathlib import Path
TOOL = Path(__file__).resolve().parents[1]
ROOT = TOOL.parent
for p in (TOOL, ROOT / "Experiments" / "Phase4", ROOT / "Experiments" / "Pak_Reproduction" / "baselines",
          ROOT / "Experiments" / "Pak_Reproduction" / "preprocessing" / "etc"):
    sys.path.insert(0, str(p))
