"""Rebuild quantitative main-figure panels from the final supplementary tables."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FIGURES = {
    "2": "Fig2/Fig2_c-h_v2.py",
    "3": "Fig3/Fig3.py",
    "4": "Fig4/Fig4_v2.py",
    "5": "Fig5/Fig5.py",
    "6": "Fig6/Fig6.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="+", choices=[*FIGURES, "all"])
    parser.add_argument("--tables-dir", type=Path, default=HERE.parents[1] / "附表")
    parser.add_argument("--out-dir", type=Path, default=HERE / "output")
    args = parser.parse_args()
    tables = args.tables_dir.resolve()
    output = args.out_dir.resolve()
    if not tables.is_dir():
        parser.error(f"supplementary-table directory does not exist: {tables}")
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "ECCDNA_FIGURE_TABLES": str(tables), "ECCDNA_FIGURE_OUTPUT": str(output)}
    figures = FIGURES if "all" in args.figures else dict.fromkeys(args.figures)
    for number in figures:
        subprocess.run([sys.executable, str(HERE / FIGURES[number])], env=env, check=True)


if __name__ == "__main__":
    main()
