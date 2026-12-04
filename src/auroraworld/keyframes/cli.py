from __future__ import annotations

import argparse
from pathlib import Path

from auroraworld.contracts import (
    ANCHOR_METHOD,
    MODEL_FRAMES,
    ensure_clip_identity,
    manifest_relative_path,
    resolve_manifest_path,
    validate_clip_row,
)

from .config import SelectionConfig
from .data import read_action_state
from .selector import select_keyframes
from .utils import load_jsonl, write_jsonl


def _rebase_pred_state_references(
    record: dict,
    *,
    input_manifest: str | Path,
    output_manifest: str | Path,
) -> None:
    """Keep IDM payload references valid when the enriched manifest moves."""

    for field, reference in tuple(record.items()):
        if not field.startswith("pred_state") or not isinstance(reference, dict):
            continue
        if not reference.get("data"):
            continue
        resolved = resolve_manifest_path(reference, manifest_path=input_manifest)
        updated = dict(reference)
        updated["data"] = manifest_relative_path(resolved, output_manifest)
        record[field] = updated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select AuroraWorld motion-stabilized event keyframes"
    )
    parser.add_argument(
        "--dataset-base-path",
        default=".",
        help="Root for legacy dataset references; predicted states resolve from the manifest",
    )
    parser.add_argument("--metadata-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument(
        "--split",
        help="DROID split if rows do not already contain split or data_type",
    )
    parser.add_argument(
        "--trajectory-field",
        default="pred_state_raw",
        help="Metadata field containing the raw 7-D predicted trajectory",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--candidate-start", type=int, default=8)
    parser.add_argument("--candidate-end", type=int, default=72)
    parser.add_argument("--min-frame-gap", type=int, default=12)
    parser.add_argument("--smooth-window", type=int, default=3)
    parser.add_argument("--view-delta-window", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = SelectionConfig(
        num_frames=MODEL_FRAMES,
        candidate_start=args.candidate_start,
        candidate_end=args.candidate_end,
        k=3,
        min_gap=args.min_frame_gap,
        action_smooth_window=args.smooth_window,
        view_delta_window=args.view_delta_window,
    )
    rows = load_jsonl(args.metadata_path, limit=args.limit)
    outputs = []
    for row in rows:
        valid_frames = min(int(row.get("valid_frames", config.num_frames)), config.num_frames)
        if valid_frames < 1:
            raise ValueError("valid_frames must be positive")
        action_state = read_action_state(
            args.dataset_base_path,
            row,
            config.num_frames,
            trajectory_field=args.trajectory_field,
            manifest_path=(
                args.metadata_path
                if args.trajectory_field.startswith("pred_state")
                else None
            ),
        )
        result = select_keyframes(action_state, valid_frames, config)
        record = dict(row)
        for legacy_field in (
            "event_frames",
            "event_score",
            "view_delta",
            "settledness",
            "method",
        ):
            record.pop(legacy_field, None)
        _rebase_pred_state_references(
            record,
            input_manifest=args.metadata_path,
            output_manifest=args.output_path,
        )
        record["valid_frames"] = valid_frames
        record = ensure_clip_identity(record, split=args.split)
        record["anchor_frames"] = list(result.anchor_frames)
        record["anchor_method"] = ANCHOR_METHOD
        validate_clip_row(record, require_anchors=True, paper_profile=True)
        outputs.append(record)
    write_jsonl(args.output_path, outputs)
    print(f"Wrote {len(outputs)} enriched clips to {args.output_path}")


if __name__ == "__main__":
    main()
