#!/usr/bin/env python3
"""Prepare a separate DNABERT-2 snapshot with the recorded PyTorch attention fallback."""

import argparse
import ast
import hashlib
from pathlib import Path
import shutil


REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
ORIGINAL_SHA256 = "317ad7e9667980ac724c07f0174ba265c8446ca5230f6b473068ff1b911edcf9"
PATCHED_SHA256 = "b41212660d12501074144ca923bb2a90e209744f5c6ce436e5ae6c6adc3c992c"
IMPORT_LINE = b"    from .flash_attn_triton import flash_attn_qkvpacked_func\n"
FALLBACK_LINE = b"    raise ImportError('flash attention disabled by fig2 pipeline (triton/torch 2.11 mismatch)')\n"


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def patch_bert_layers(content):
    digest = sha256(content)
    if digest == PATCHED_SHA256:
        return content
    if digest != ORIGINAL_SHA256 or content.count(IMPORT_LINE) != 1:
        raise ValueError(f"Unexpected bert_layers.py SHA-256 ({digest}). Use revision {REVISION}.")
    patched = content.replace(IMPORT_LINE, FALLBACK_LINE + IMPORT_LINE, 1)
    if sha256(patched) != PATCHED_SHA256:
        raise ValueError("Patched bert_layers.py does not match the recorded server snapshot.")
    ast.parse(patched)
    return patched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="downloaded snapshot directory")
    parser.add_argument("destination", type=Path, help="new directory for the patched copy")
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        parser.error("destination must be a new directory outside the source snapshot")
    patched = patch_bert_layers((source / "bert_layers.py").read_bytes())
    shutil.copytree(source, destination)
    (destination / "bert_layers.py").write_bytes(patched)
    print(destination)


if __name__ == "__main__":
    main()
