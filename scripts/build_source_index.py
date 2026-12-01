import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nshagrag.source_index import build

print(json.dumps(build(ROOT / "data/source_index"), indent=2))
