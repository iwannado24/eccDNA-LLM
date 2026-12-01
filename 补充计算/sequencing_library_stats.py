#!/usr/bin/env python3
"""Count read pairs, reads and compressed bytes for the clean libraries in S1b."""
import argparse
import csv
import gzip
from pathlib import Path


def fastq_reads(path):
    opener = gzip.open if path.suffix == ".gz" else open
    total = 0
    with opener(path, "rb") as stream:
        for header in stream:
            sequence = stream.readline().rstrip(b"\r\n")
            separator = stream.readline()
            quality = stream.readline().rstrip(b"\r\n")
            if not header.startswith(b"@") or not separator.startswith(b"+") or not sequence or len(sequence) != len(quality):
                raise ValueError(f"{path}: invalid four-line FASTQ record {total + 1}")
            total += 1
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libraries", type=Path, required=True, help="TSV columns: sample_id, read1, read2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with args.libraries.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            paths = [args.libraries.parent / row[key] for key in ("read1", "read2")]
            counts = [fastq_reads(path) for path in paths]
            if counts[0] != counts[1] or not counts[0]:
                raise ValueError(f"{row['sample_id']}: expected equal nonzero mate counts, got {counts}")
            size = sum(path.stat().st_size for path in paths)
            rows.append((row["sample_id"], counts[0], sum(counts), size, size / 1e9))
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError("library list is empty or has duplicate sample IDs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("sample_id", "read_pairs", "reads", "bytes", "GB"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
