import torch
import torch.nn as nn
from einops import rearrange


class CrossViewTargetStateHead(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states)


class CrossViewTargetCameraEncoder(nn.Module):
    """目标视角相机 token 编码器（瓶颈结构）。

    结构: camera_dim → bottleneck_dim → bottleneck_dim → dim
    相比 camera_dim → dim → dim 设计:
    - 低维 11D 信号在 bottleneck (256D) 内做非线性 refinement, 充分但不冗余
    - 去掉高维空间 (1536D) 内的 redundant projection
    - 参数量从 ~2.38M 降至 ~0.46M, 同时保持两层非线性深度
    """

    def __init__(self, dim: int, camera_dim: int = 11, bottleneck_dim: int = 256):
        super().__init__()
        bottleneck_dim = max(int(bottleneck_dim), int(camera_dim))
        self.proj = nn.Sequential(
            nn.LayerNorm(camera_dim),
            nn.Linear(camera_dim, bottleneck_dim),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, bottleneck_dim),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, camera_tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(camera_tokens)


class DynamicViewActionScene3DNoisePriorAdapter(nn.Module):
    def __init__(
        self,
        scene_dim: int = 1536,
        condition_dim: int = 7,
        latent_channels: int = 16,
        hidden_dim: int = 512,
        num_heads: int = 8,
        max_views: int = 8,
    ):
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.hidden_dim = int(hidden_dim)
        self.max_views = int(max_views)
        self.scene_proj = nn.Sequential(
            nn.LayerNorm(scene_dim),
            nn.Linear(scene_dim, hidden_dim),
        )
        self.grid_mlp = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.condition_mlp = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.wrist_camera_token = nn.Parameter(torch.zeros(1, 1, 1, hidden_dim))
        self.query_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            batch_first=True,
        )
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_channels),
        )
        nn.init.normal_(self.wrist_camera_token, mean=0.0, std=0.02)

    def forward(
        self,
        scene_tokens: torch.Tensor,
        latent_shape: tuple[int, int, int, int, int],
        condition_sequence: torch.Tensor,
        source_view_ids=None,
        target_view_id: int | None = None,
    ) -> torch.Tensor:
        batch_size, _, num_frames, height, width = latent_shape
        scene_tokens = self.scene_proj(scene_tokens)
        if scene_tokens.shape[0] == 1 and batch_size != 1:
            scene_tokens = scene_tokens.expand(batch_size, -1, -1)
        elif scene_tokens.shape[0] != batch_size:
            raise ValueError(
                "DynamicViewActionScene3DNoisePriorAdapter scene-token batch size "
                f"{scene_tokens.shape[0]} does not match latent batch size {batch_size}."
            )

        if condition_sequence.ndim == 2:
            condition_sequence = condition_sequence.unsqueeze(0)
        if condition_sequence.shape[1] != num_frames:
            raise ValueError(
                "DynamicViewActionScene3DNoisePriorAdapter expects condition length "
                f"{num_frames}, got {condition_sequence.shape[1]}."
            )
        if condition_sequence.shape[0] == 1 and batch_size != 1:
            condition_sequence = condition_sequence.expand(batch_size, -1, -1)
        elif condition_sequence.shape[0] != batch_size:
            raise ValueError(
                "DynamicViewActionScene3DNoisePriorAdapter condition batch size "
                f"{condition_sequence.shape[0]} does not match latent batch size "
                f"{batch_size}."
            )
        condition_sequence = condition_sequence.to(
            device=scene_tokens.device,
            dtype=scene_tokens.dtype,
        )

        y = torch.linspace(
            -1.0,
            1.0,
            height,
            device=scene_tokens.device,
            dtype=scene_tokens.dtype,
        )
        x = torch.linspace(
            -1.0,
            1.0,
            width,
            device=scene_tokens.device,
            dtype=scene_tokens.dtype,
        )
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack([yy, xx], dim=-1).reshape(1, 1, height * width, 2)
        grid_emb = self.grid_mlp(grid).expand(batch_size, num_frames, -1, -1)

        condition_emb = self.condition_mlp(condition_sequence).unsqueeze(2)
        condition_emb = condition_emb.expand(-1, -1, height * width, -1)
        wrist_emb = self.wrist_camera_token.to(
            dtype=scene_tokens.dtype,
            device=scene_tokens.device,
        ).expand(batch_size, num_frames, height * width, -1)

        query_factors = torch.cat([grid_emb, condition_emb, wrist_emb], dim=-1)
        queries = self.query_norm(self.query_mlp(query_factors))
        queries = queries.reshape(batch_size * num_frames, height * width, self.hidden_dim)
        scene_memory = scene_tokens[:, None].expand(
            batch_size,
            num_frames,
            scene_tokens.shape[1],
            scene_tokens.shape[2],
        ).reshape(batch_size * num_frames, scene_tokens.shape[1], scene_tokens.shape[2])
        noise_tokens, _ = self.cross_attn(
            queries,
            scene_memory,
            scene_memory,
            need_weights=False,
        )
        noise = self.out(noise_tokens)
        noise = rearrange(
            noise,
            "(b t) (h w) c -> b c t h w",
            b=batch_size,
            t=num_frames,
            h=height,
            w=width,
        )
        return normalize_noise_like(noise)


def normalize_noise_like(noise: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = noise.mean(dim=(1, 2, 3, 4), keepdim=True)
    std = noise.std(dim=(1, 2, 3, 4), keepdim=True).clamp_min(eps)
    return (noise - mean) / std
