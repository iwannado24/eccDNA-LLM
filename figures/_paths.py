"""Data and output directories for the standalone drawing scripts."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = Path(os.environ.get("ECCDNA_FIGURE_TABLES", HERE.parents[1] / "附表")).resolve()
OUTPUT = Path(os.environ.get("ECCDNA_FIGURE_OUTPUT", HERE / "output")).resolve()
