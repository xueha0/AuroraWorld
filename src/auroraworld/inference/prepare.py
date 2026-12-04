from __future__ import annotations

import argparse
import json

from .input import prepare_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare one source-only inference sample.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()
    prepared = prepare_sample(args.input, args.work_dir)
    print(
        json.dumps(
            {
                "manifest": str(prepared.manifest),
                "valid_frames": prepared.valid_frames,
                "fps": prepared.fps,
            }
        )
    )


if __name__ == "__main__":
    main()
