from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from accuteyield.pipeline import run_training_pipeline


def main() -> None:
    metrics = run_training_pipeline()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()