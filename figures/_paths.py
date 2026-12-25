"""Data and output directories for the standalone drawing scripts."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMAL_TABLES = Path(os.environ.get("ECCDNA_FORMAL_TABLES", HERE.parents[1] / "附表")).resolve()
DEFAULT_TABLES = FORMAL_TABLES / "extracts"
TABLES = Path(os.environ.get("ECCDNA_FIGURE_TABLES", DEFAULT_TABLES)).resolve()
OUTPUT = Path(os.environ.get("ECCDNA_FIGURE_OUTPUT", HERE / "output")).resolve()
