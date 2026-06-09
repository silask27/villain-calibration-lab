from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LEGACY_PATHS = [
    PROJECT_ROOT / "data" / "trained_models_v3" / "open_bet_size_model_v3.pkl",
    PROJECT_ROOT / "data" / "trained_models_v3" / "raise_vs_bet_size_model_v3.pkl",
]


def main() -> None:
    removed = []
    missing = []
    for path in LEGACY_PATHS:
        if path.exists():
            path.unlink()
            removed.append(path)
        else:
            missing.append(path)
    print("=" * 72)
    print("Cleanup Legacy V3 Size Artifacts")
    print("=" * 72)
    print("Removed:")
    for path in removed:
        print(f"  - {path}")
    if missing:
        print("Already missing:")
        for path in missing:
            print(f"  - {path}")


if __name__ == "__main__":
    main()
