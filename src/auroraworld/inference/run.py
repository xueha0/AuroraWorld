from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_INSTALL = (PROJECT_ROOT / "configs/droid/view_inference.yaml").is_file()
CONFIG_DIR = (
    PROJECT_ROOT / "configs/droid"
    if SOURCE_INSTALL
    else Path(sys.prefix) / "share/auroraworld/configs/droid"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run source-only AuroraWorld inference from two external videos."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--wan-model", required=True, type=Path)
    parser.add_argument("--idm-env", default=os.environ.get("AURORAWORLD_IDM_ENV", "auroraworld-idm"))
    parser.add_argument("--studio-env", default=os.environ.get("AURORAWORLD_STUDIO_ENV", "studio"))
    parser.add_argument("--idm-checkpoint", type=Path)
    parser.add_argument("--lagernvs-checkpoint", type=Path)
    parser.add_argument("--stage2-checkpoint", type=Path)
    parser.add_argument("--quat-state-stats", type=Path)
    parser.add_argument("--rpy-state-stats", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument(
        "--view-config",
        type=Path,
        default=CONFIG_DIR / "view_inference.yaml",
    )
    parser.add_argument(
        "--world-config",
        type=Path,
        default=CONFIG_DIR / "world_inference.yaml",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def environment_command(environment: str, module: str, *arguments: object) -> list[str]:
    command = ["python", "-m", module, *(str(value) for value in arguments)]
    if environment not in {"", "current", "host"}:
        command = ["conda", "run", "--no-capture-output", "-n", environment, *command]
    return command


def build_commands(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    input_dir = args.input.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    work_dir = output_dir / "work"
    manifests = work_dir / "manifests"
    idm_checkpoint = (args.idm_checkpoint or model_dir / "idm").expanduser().resolve()
    lagernvs_checkpoint = (
        args.lagernvs_checkpoint or model_dir / "lagernvs_hybrid.pt"
    ).expanduser().resolve()
    stage2_checkpoint = (
        args.stage2_checkpoint or model_dir / "auroraworld_world.safetensors"
    ).expanduser().resolve()
    quat_stats = (
        args.quat_state_stats or model_dir / "stat_state_pose_quat_8d.json"
    ).expanduser().resolve()
    rpy_stats = (
        args.rpy_state_stats or model_dir / "stat_state_pose_7d.json"
    ).expanduser().resolve()
    calibration = (
        args.calibration or model_dir / "droid_virtual_wrist_calibration.json"
    ).expanduser().resolve()
    fps = args.fps
    if fps is None:
        sample = json.loads((input_dir / "sample.json").read_text(encoding="utf-8"))
        fps = int(round(float(sample.get("fps", 15))))

    prepared_manifest = work_dir / "input.jsonl"
    quat_dir = work_dir / "idm_quat"
    quat_manifest = manifests / "quat.jsonl"
    rpy_dir = work_dir / "idm_rpy"
    predicted_manifest = manifests / "predicted.jsonl"
    anchor_manifest = manifests / "anchors.jsonl"
    final_video = output_dir / "generated_wrist.mp4"

    return [
        (
            "prepare input",
            environment_command(
                args.idm_env,
                "auroraworld.inference.prepare",
                "--input",
                input_dir,
                "--work-dir",
                work_dir,
            ),
        ),
        (
            "predict action/state",
            environment_command(
                args.idm_env,
                "auroraworld_idm.dump_droid_idm_pred_state",
                "--checkpoint_path",
                idm_checkpoint,
                "--manifest_path",
                prepared_manifest,
                "--dataset_base_path",
                work_dir,
                "--state_stat_path",
                quat_stats,
                "--data_config",
                "droid_state_pose_quat_8d",
                "--video_width",
                320,
                "--video_height",
                180,
                "--output_dir",
                quat_dir,
                "--raw_output_dir",
                quat_dir / "raw",
                "--write_manifest",
                quat_manifest,
                "--max_samples",
                1,
                "--batch_size",
                1,
                "--num_workers",
                0,
                "--seed",
                args.seed,
            ),
        ),
        (
            "export trajectory",
            environment_command(
                args.idm_env,
                "auroraworld_idm.export_droid_idm_quat8_to_diffsynth",
                "--manifest-path",
                quat_manifest,
                "--quat-pred-dir",
                quat_dir,
                "--quat-raw-pred-dir",
                quat_dir / "raw",
                "--quat-state-stat-path",
                quat_stats,
                "--rpy-state-stat-path",
                rpy_stats,
                "--output-dir",
                rpy_dir,
                "--write-manifest",
                predicted_manifest,
                "--max-samples",
                1,
            ),
        ),
        (
            "select keyframes",
            environment_command(
                args.idm_env,
                "auroraworld.keyframes.cli",
                "--metadata-path",
                predicted_manifest,
                "--output-path",
                anchor_manifest,
                "--dataset-base-path",
                work_dir,
                "--limit",
                1,
            ),
        ),
        (
            "render and generate",
            environment_command(
                args.studio_env,
                "auroraworld_world.inference.source_only_runner",
                "--manifest",
                anchor_manifest,
                "--output",
                final_video,
                "--view-config",
                args.view_config.expanduser().resolve(),
                "--world-config",
                args.world_config.expanduser().resolve(),
                "--lagernvs-checkpoint",
                lagernvs_checkpoint,
                "--stage2-checkpoint",
                stage2_checkpoint,
                "--wan-model",
                args.wan_model.expanduser().resolve(),
                "--state-stats",
                rpy_stats,
                "--calibration",
                calibration,
                "--seed",
                args.seed,
                "--num-inference-steps",
                args.num_inference_steps,
                "--cfg-scale",
                args.cfg_scale,
                "--fps",
                fps,
            ),
        ),
    ]


def main() -> None:
    args = build_parser().parse_args()
    commands = build_commands(args)
    if args.dry_run:
        print(json.dumps([{"stage": name, "argv": argv} for name, argv in commands], indent=2))
        return

    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if SOURCE_INSTALL:
        package_paths = [
            PROJECT_ROOT / "src",
            PROJECT_ROOT / "components/idm",
            PROJECT_ROOT / "components/view_synthesis",
            PROJECT_ROOT / "components/world_model",
        ]
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join(
            [*(str(path) for path in package_paths), *([existing] if existing else [])]
        )
    for index, (name, command) in enumerate(commands, start=1):
        print(f"[{index}/{len(commands)}] {name}", flush=True)
        started = time.perf_counter()
        subprocess.run(command, cwd=PROJECT_ROOT if SOURCE_INSTALL else Path.cwd(), env=env, check=True)
        if os.environ.get("AURORAWORLD_BENCHMARK") == "1":
            print(json.dumps({"benchmark_stage": name, "seconds": time.perf_counter() - started}), flush=True)

    summary = {
        "video": str(output_dir / "generated_wrist.mp4"),
        "pred_state_quat8": str(output_dir / "work/idm_quat/0000000.npy"),
        "pred_state_rpy7": str(output_dir / "work/idm_rpy/0000000.npy"),
        "anchor_manifest": str(output_dir / "work/manifests/anchors.jsonl"),
        "work_dir": str(output_dir / "work"),
        "anchors_written_to_disk": False,
    }
    (output_dir / "result.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
