"""Puts the repository root on the import path so that `pytest` works from any directory."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
