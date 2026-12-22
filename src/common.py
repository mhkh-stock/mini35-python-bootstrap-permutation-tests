"""Shared paths for Mini #35 (SAMPLE data)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "outputs"
SRC = ROOT / "src"

BUSINESS = "Quetta Dry Fruits Online (fictional, SAMPLE)"
N_RESAMPLES = 10_000          # bootstrap resamples / permutations per lesson
ALPHA = 0.05                  # 95% intervals, two-sided tests
