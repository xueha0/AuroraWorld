"""Public inference command for AuroraWorld."""

from __future__ import annotations

import argparse
import runpy
import sys


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="auroraworld", description="AuroraWorld inference")
    if not args or args[0] in {"-h", "--help"}:
        parser.print_help()
        print("\nAvailable command: inference run")
        return
    if len(args) < 2 or args[:2] != ["inference", "run"]:
        parser.error("Expected: inference run")
    old_argv = sys.argv
    try:
        sys.argv = ["auroraworld inference run", *args[2:]]
        runpy.run_module("auroraworld.inference.run", run_name="__main__")
    finally:
        sys.argv = old_argv
