from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.summary_cache import regenerate_summary_cache


def main() -> None:
    result = regenerate_summary_cache()
    print(json.dumps({"status": "ok", "generated": list(result.keys())}, indent=2))


if __name__ == "__main__":
    main()
