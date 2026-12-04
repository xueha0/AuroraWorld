"""Save generated wrist videos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from diffsynth.utils.data import save_video


def save_video_tensor(
    video: torch.Tensor,
    output_path: str | Path,
    *,
    fps: int,
    quality: int = 9,
) -> Path:
    if not isinstance(video, torch.Tensor) or video.ndim != 5 or video.shape[0] != 1:
        raise ValueError("video must have shape (1,C,T,H,W)")
    frames = video[0].detach().float().cpu().permute(1, 2, 3, 0).numpy()
    frames = np.clip((frames + 1.0) * 127.5, 0, 255).astype(np.uint8)
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_video(frames, str(path), fps=int(fps), quality=int(quality))
    return path
