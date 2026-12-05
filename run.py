"""Run a submission entry point with an explicit data root and interpreter."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Root that contains the existing eccDNA data layout")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for the selected script")
    parser.add_argument("script", help="Repository-relative .py or .sh entry point")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    path = (root / args.script).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix not in {".py", ".sh"}:
        parser.error("select an existing repository-relative .py or .sh script")
    env = os.environ.copy()
    if args.data_root:
        data = args.data_root.resolve()
        if not data.is_dir():
            parser.error(f"data root does not exist: {data}")
        env["ECCDNA_ROOT"] = str(data)
    interpreter = args.python if path.suffix == ".py" else "bash"
    options = args.script_args
    if options[:1] == ["--"]:
        options = options[1:]
    return subprocess.call([interpreter, str(path), *options], env=env)


if __name__ == "__main__":
    raise SystemExit(main())
