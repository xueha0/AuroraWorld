# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""State-pose data configurations for GR00T-Dreams IDM fine-tuning."""

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.idm_state import (
    STATE_POSE_7D,
    STATE_POSE_QUAT_8D,
    action_key,
    load_state_stats,
    state_dim,
)
from gr00t.data.schema import DatasetMetadata
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoResize, VideoToNumpy, VideoToTensor
from gr00t.model.transforms_idm import GR00TIDMTransform


IDM_VIDEO_METADATA_DEFAULTS = {
    "droid_state_pose_7d": (15.0, 320, 180),
    "droid_state_pose_quat_8d": (15.0, 320, 180),
    "realbot_state_pose_7d": (15.0, 640, 480),
    "realbot_state_pose_quat_8d": (15.0, 640, 480),
}

IDM_STATE_TYPE_BY_DATA_CONFIG = {
    "droid_state_pose_7d": STATE_POSE_7D,
    "droid_state_pose_quat_8d": STATE_POSE_QUAT_8D,
    "realbot_state_pose_7d": STATE_POSE_7D,
    "realbot_state_pose_quat_8d": STATE_POSE_QUAT_8D,
}


def resolve_idm_video_metadata(
    data_config: str,
    fps: float | None,
    video_width: int | None,
    video_height: int | None,
) -> tuple[float, int, int]:
    if data_config not in IDM_VIDEO_METADATA_DEFAULTS:
        raise ValueError(f"Unsupported IDM data config: {data_config!r}")
    default_fps, default_width, default_height = IDM_VIDEO_METADATA_DEFAULTS[data_config]
    return (
        default_fps if fps is None else float(fps),
        default_width if video_width is None else int(video_width),
        default_height if video_height is None else int(video_height),
    )


class ModalityConfig:
    def __init__(self, delta_indices: list[int], modality_keys: list[str]):
        self.delta_indices = delta_indices
        self.modality_keys = modality_keys


def state_pose_idm_metadata(
    stat_path: str,
    state_type: str,
    fps: float = 15.0,
    video_width: int = 320,
    video_height: int = 180,
    num_source_views: int = 2,
) -> DatasetMetadata:
    stat = load_state_stats(stat_path, state_type)
    stats = {
        "min": stat["min"],
        "max": stat["max"],
        "mean": stat["mean"],
        "std": stat["std"],
        "q01": stat.get("q01", stat.get("p01")),
        "q99": stat.get("q99", stat.get("p99")),
    }
    return DatasetMetadata.model_validate(
        {
            "statistics": {"state": {}, "action": {state_type: stats}},
            "modalities": {
                "video": {
                    f"source_{index}": {
                        "resolution": [video_width, video_height],
                        "channels": 3,
                        "fps": fps,
                    }
                    for index in range(num_source_views)
                },
                "state": {},
                "action": {
                    state_type: {
                        "absolute": True,
                        "rotation_type": None,
                        "shape": [state_dim(state_type)],
                        "continuous": True,
                    }
                },
            },
            "embodiment_tag": EmbodimentTag.NEW_EMBODIMENT.value,
        }
    )


class DroidStatePose7DDataConfig:
    video_keys = ["video.source_0", "video.source_1"]
    action_keys = [action_key(STATE_POSE_7D)]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0, 1, 2]
    action_indices = list(range(16))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(self.observation_indices, self.video_keys),
            "action": ModalityConfig(self.action_indices, self.action_keys),
            "language": ModalityConfig(self.observation_indices, self.language_keys),
        }

    def transform(self) -> ComposedModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResize(
                apply_to=self.video_keys,
                height=224,
                width=224,
                interpolation="linear",
            ),
            VideoToNumpy(apply_to=self.video_keys),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "q99" for key in self.action_keys},
            ),
            ConcatTransform(
                video_concat_order=self.video_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TIDMTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
                max_num_images_per_sequence=6,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)


class DroidStatePoseQuat8DDataConfig(DroidStatePose7DDataConfig):
    action_keys = [action_key(STATE_POSE_QUAT_8D)]


class RealBotStatePose7DDataConfig(DroidStatePose7DDataConfig):
    """RealBot uses one external camera as the IDM visual observation."""

    video_keys = ["video.source_0"]


class RealBotStatePoseQuat8DDataConfig(RealBotStatePose7DDataConfig):
    action_keys = [action_key(STATE_POSE_QUAT_8D)]


DATA_CONFIG_MAP = {
    "droid_state_pose_7d": DroidStatePose7DDataConfig(),
    "droid_state_pose_quat_8d": DroidStatePoseQuat8DDataConfig(),
    "realbot_state_pose_7d": RealBotStatePose7DDataConfig(),
    "realbot_state_pose_quat_8d": RealBotStatePoseQuat8DDataConfig(),
}
