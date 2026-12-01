"""Explicit correction BC planning/execution; invoking --help never trains."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from valorant_lab.correction_finetune import main

if __name__ == "__main__":
    raise SystemExit(main())
