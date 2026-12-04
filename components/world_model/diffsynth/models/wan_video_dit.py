import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange
from ..core.gradient import gradient_checkpoint_forward

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
    if compatibility_mode:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x,tuple):
            x = x[0]
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    freqs = freqs.to(torch.complex64) if freqs.device.type == "npu" else freqs
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


def set_to_torch_norm(models):
    for model in models:
        for module in model.modules():
            if isinstance(module, RMSNorm):
                module.use_torch_norm = True


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.use_torch_norm = False
        self.normalized_shape = (dim,)

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        if self.use_torch_norm:
            return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
        else:
            return self.norm(x.float()).to(dtype) * self.weight


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def forward(self, x, freqs):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        x = self.attn(q, k, v)
        return self.o(x)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)


class TimestepSourceRouter(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hidden_dim = max(64, dim // 4)
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer("min_alpha", torch.tensor(0.0), persistent=True)
        self.fixed_alpha: Optional[float] = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @torch.no_grad()
    def set_min_alpha(self, min_alpha: float):
        min_alpha = float(min_alpha)
        if not 0.0 <= min_alpha < 1.0:
            raise ValueError(f"min_alpha must be in [0, 1), got {min_alpha}.")
        self.min_alpha.fill_(min_alpha)

    def set_fixed_alpha(self, fixed_alpha: Optional[float]):
        if fixed_alpha is not None:
            fixed_alpha = float(fixed_alpha)
            if not 0.0 <= fixed_alpha <= 1.0:
                raise ValueError(
                    f"fixed_alpha must be in [0, 1], got {fixed_alpha}."
                )
        self.fixed_alpha = fixed_alpha

    @torch.no_grad()
    def reset_output_to_alpha(self, alpha: float):
        alpha = float(alpha)
        min_alpha = float(self.min_alpha.item())
        if not min_alpha < alpha < 1.0:
            raise ValueError(
                "Router reset alpha must satisfy min_alpha < alpha < 1, "
                f"got min_alpha={min_alpha}, alpha={alpha}."
            )
        normalized_alpha = (alpha - min_alpha) / (1.0 - min_alpha)
        bias = math.log(normalized_alpha / (1.0 - normalized_alpha))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, bias)

    def forward(self, timestep_emb: torch.Tensor) -> torch.Tensor:
        if timestep_emb.ndim not in (2, 3):
            raise ValueError(
                "Expected timestep embedding with shape (B,D) or (B,T,D), "
                f"got {tuple(timestep_emb.shape)}."
            )
        gate = torch.sigmoid(self.net(timestep_emb))
        min_alpha = self.min_alpha.to(dtype=gate.dtype, device=gate.device)
        gate = min_alpha + (1.0 - min_alpha) * gate
        if self.fixed_alpha is not None:
            # Keep router parameters in the graph so DDP does not classify them
            # as unused while the warmup phase fixes their effective output.
            gate = gate * 0.0 + self.fixed_alpha
        return gate


class GateModule(nn.Module):
    def __init__(self,):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual

class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(
            approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()
        # Added only after the pretrained WAN weights have been loaded. Keeping
        # these empty here preserves strict loading of the original checkpoint.
        self.source_norm = None
        self.source_context_norm = None
        self.source_cross_attn = None
        self.source_router = None
        self._normalize_source_memory_context = False

    def enable_source_memory_attention(self):
        if self.source_cross_attn is not None:
            return

        reference = self.cross_attn.q.weight
        device, dtype = reference.device, reference.dtype
        self.source_norm = nn.LayerNorm(
            self.dim,
            eps=self.norm3.eps,
        ).to(device=device, dtype=dtype)
        self.source_context_norm = nn.LayerNorm(
            self.dim,
            eps=self.norm3.eps,
            elementwise_affine=False,
        ).to(device=device, dtype=dtype)
        self.source_cross_attn = CrossAttention(
            self.dim,
            self.num_heads,
            eps=self.cross_attn.norm_q.eps,
            has_image_input=False,
        ).to(device=device, dtype=dtype)
        self.source_router = TimestepSourceRouter(self.dim).to(
            device=device,
            dtype=dtype,
        )
        self.register_buffer(
            "source_context_norm_enabled",
            torch.tensor(False, device=device),
            persistent=True,
        )
        self.initialize_source_memory_attention_from_base()

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        if hasattr(self, "source_context_norm_enabled"):
            self._normalize_source_memory_context = bool(
                self.source_context_norm_enabled.item()
            )

    @torch.no_grad()
    def set_source_memory_context_normalization(self, enabled: bool):
        if self.source_context_norm is None:
            raise RuntimeError("Source-memory attention has not been enabled.")
        self._normalize_source_memory_context = bool(enabled)
        self.source_context_norm_enabled.fill_(self._normalize_source_memory_context)

    @torch.no_grad()
    def initialize_source_memory_attention_from_base(self):
        if self.source_cross_attn is None or self.source_router is None:
            raise RuntimeError("Source-memory attention has not been enabled.")

        self.source_norm.load_state_dict(self.norm3.state_dict())
        for name in ("q", "k", "v", "norm_q", "norm_k"):
            source_module = getattr(self.source_cross_attn, name)
            base_module = getattr(self.cross_attn, name)
            source_module.load_state_dict(base_module.state_dict())
        nn.init.zeros_(self.source_cross_attn.o.weight)
        nn.init.zeros_(self.source_cross_attn.o.bias)
        self.source_router.reset_parameters()

    @torch.no_grad()
    def initialize_source_output_from_base(
        self,
        scale: float,
        only_if_zero: bool = True,
    ) -> bool:
        if self.source_cross_attn is None:
            raise RuntimeError("Source-memory attention has not been enabled.")
        if only_if_zero and (
            torch.count_nonzero(self.source_cross_attn.o.weight).item() > 0
            or torch.count_nonzero(self.source_cross_attn.o.bias).item() > 0
        ):
            return False
        scale = float(scale)
        self.source_cross_attn.o.weight.copy_(self.cross_attn.o.weight)
        self.source_cross_attn.o.weight.mul_(scale)
        self.source_cross_attn.o.bias.copy_(self.cross_attn.o.bias)
        self.source_cross_attn.o.bias.mul_(scale)
        return True

    def _batched_temporal_source_cross_attn(
        self,
        x: torch.Tensor,
        source_memory_by_time: torch.Tensor,
        source_window_radius: int,
        token_grid: Tuple[int, int, int],
    ) -> torch.Tensor:
        if self.source_cross_attn is None:
            raise RuntimeError("Source-memory attention has not been enabled.")

        batch_size, num_tokens, dim = x.shape
        num_frames, height, width = token_grid
        spatial_tokens = height * width
        if num_tokens != num_frames * spatial_tokens:
            raise ValueError(
                f"Token count {num_tokens} does not match token grid {token_grid}."
            )
        if source_memory_by_time.shape[0] != batch_size:
            raise ValueError(
                "Temporal source memory batch size "
                f"{source_memory_by_time.shape[0]} does not match token batch size "
                f"{batch_size}."
            )
        if self._normalize_source_memory_context:
            source_memory_by_time = self.source_context_norm(source_memory_by_time)

        x_by_time = x.reshape(batch_size, num_frames, spatial_tokens, dim)
        radius = int(source_window_radius)
        frame_groups: dict[int, list[tuple[int, int, int]]] = {}
        for frame_id in range(num_frames):
            left = max(0, frame_id - radius)
            right = min(num_frames, frame_id + radius + 1)
            frame_groups.setdefault(right - left, []).append((frame_id, left, right))

        outputs = [None] * num_frames
        for _, frames in frame_groups.items():
            frame_ids = [item[0] for item in frames]
            group_size = len(frames)
            group_x = x_by_time[:, frame_ids].reshape(
                batch_size * group_size,
                spatial_tokens,
                dim,
            )

            local_source = torch.stack(
                [
                    source_memory_by_time[:, left:right].reshape(
                        batch_size,
                        -1,
                        source_memory_by_time.shape[-1],
                    )
                    for _, left, right in frames
                ],
                dim=1,
            )
            local_source = local_source.reshape(
                batch_size * group_size,
                -1,
                local_source.shape[-1],
            )
            group_output = self.source_cross_attn(group_x, local_source).reshape(
                batch_size,
                group_size,
                spatial_tokens,
                dim,
            )
            for group_index, frame_id in enumerate(frame_ids):
                outputs[frame_id] = group_output[:, group_index]

        return torch.stack(outputs, dim=1)

    def temporal_source_cross_attn(
        self,
        x: torch.Tensor,
        source_memory_by_time: torch.Tensor,
        source_window_radius: int,
        token_grid: Tuple[int, int, int],
        timestep_emb: torch.Tensor,
    ) -> torch.Tensor:
        if self.source_router is None:
            raise RuntimeError("Source-memory router has not been enabled.")

        source_output = self._batched_temporal_source_cross_attn(
            x,
            source_memory_by_time,
            source_window_radius,
            token_grid,
        )
        batch_size, num_frames, spatial_tokens, dim = source_output.shape
        source_gate = self.source_router(timestep_emb)
        if source_gate.shape[0] != batch_size:
            raise ValueError(
                "Source router batch size "
                f"{source_gate.shape[0]} does not match source output batch size "
                f"{batch_size}."
            )
        if source_gate.ndim == 2:
            source_gate = source_gate[:, None, None, :]
        else:
            if source_gate.shape[1] != num_frames:
                raise ValueError(
                    "Per-frame source router length "
                    f"{source_gate.shape[1]} does not match token-grid length "
                    f"{num_frames}."
                )
            source_gate = source_gate[:, :, None, :]
        return (source_gate * source_output).reshape(
            batch_size,
            num_frames * spatial_tokens,
            dim,
        )

    def forward(
        self,
        x,
        context,
        t_mod,
        freqs,
        source_memory_by_time: Optional[torch.Tensor] = None,
        source_window_radius: int = 1,
        token_grid: Optional[Tuple[int, int, int]] = None,
        timestep_emb: Optional[torch.Tensor] = None,
    ):
        """
        DiT (Diffusion Transformer) Block 的前向传播

        参数:
        - x: (B, N_tokens, D_model) - 输入的 token 序列 (视频 latent 转换成的 patch tokens)
        - context: (B, L_text + N_img, D_model) - 条件信息 (文本嵌入 + 可选的图像嵌入)
        - t_mod: (B, 6, D_model) - 时间步调制参数,用于 AdaLN (Adaptive Layer Normalization)
        - freqs: (N_tokens, 1, D_freq) - RoPE (旋转位置编码) 的频率参数

        返回:
        - x: (B, N_tokens, D_model) - 经过自注意力、交叉注意力和前馈网络处理后的特征

        工作流程:
        1. 使用 AdaLN-Zero 对输入进行调制后计算自注意力 (Self-Attention)
        2. 使用门控机制 (Gate) 融合自注意力输出
        3. 计算交叉注意力 (Cross-Attention),融合条件信息
        4. 使用 AdaLN-Zero 对特征进行调制后通过前馈网络 (FFN)
        5. 使用门控机制融合 FFN 输出
        """
        # 判断是否为序列化的时间步 (用于支持不同的训练/推理模式)
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        # ========== 步骤1: 解析 AdaLN 调制参数 ==========
        # 将时间步嵌入 t_mod 分解为 6 个调制参数:
        # - shift_msa, scale_msa, gate_msa: 用于调制自注意力 (MSA: Multi-head Self-Attention)
        # - shift_mlp, scale_mlp, gate_mlp: 用于调制前馈网络 (MLP: Multi-Layer Perceptron)
        # modulation 是可学习参数,与时间嵌入相加后分割
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)

        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
            )

        # ========== 步骤2: 自注意力分支 (Self-Attention) ==========
        # 2.1 AdaLN 调制: 使用 shift 和 scale 对归一化后的特征进行仿射变换
        # norm(x) * (1 + scale) + shift
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)

        # 2.2 计算自注意力: 使用 RoPE 位置编码
        # self_attn 内部会对 query 和 key 应用 RoPE,让模型感知 token 的 3D 位置 (时间、高度、宽度)
        attn_output = self.self_attn(input_x, freqs)

        # 2.3 门控残差连接 (Gated Residual)
        #  x + gate_msa * attn_output
        x = self.gate(x, gate_msa, attn_output)

        # ========== 步骤3: 交叉注意力分支 (Cross-Attention) ==========
        # 将视频特征 x 与条件信息 context (文本 + 可选的图像特征) 进行交叉注意力
        # Query 来自 x, Key 和 Value 来自 context
        x = x + self.cross_attn(self.norm3(x), context)
        if source_memory_by_time is not None:
            if token_grid is None:
                raise ValueError("token_grid is required for temporal source memory.")
            if timestep_emb is None:
                raise ValueError("timestep_emb is required for source-memory routing.")
            if self.source_norm is None:
                raise RuntimeError("Source-memory attention has not been enabled.")
            source_output = self.temporal_source_cross_attn(
                self.source_norm(x),
                source_memory_by_time,
                source_window_radius,
                token_grid,
                timestep_emb,
            )
            x = x + source_output

        # ========== 步骤4: 前馈网络分支 (Feed-Forward Network) ==========
        # norm(x) * （1 + scale_mlp）* scale_mlp
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)

        # 4.2 通过前馈网络: Linear -> GELU -> Linear
        ffn_output = self.ffn(input_x)

        # 4.3 门控残差连接: x = x + gate_mlp * ffn_output
        x = self.gate(x, gate_mlp, ffn_output)

        return x


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)).chunk(2, dim=2)
            x = (self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2)))
        else:
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
            x = (self.head(self.norm(x) * (1 + scale) + shift))
        return x


class WanModel(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
        require_vae_embedding: bool = True,
        require_clip_embedding: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)

        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        self.has_image_pos_emb = has_image_pos_emb

    def enable_source_memory_attention(self):
        for block in self.blocks:
            block.enable_source_memory_attention()

    def initialize_source_memory_attention_from_base(self):
        for block in self.blocks:
            block.initialize_source_memory_attention_from_base()

    def set_source_router_min_alpha(self, min_alpha: float):
        for block in self.blocks:
            if block.source_router is None:
                raise RuntimeError("Source-memory attention has not been enabled.")
            block.source_router.set_min_alpha(min_alpha)

    def set_source_router_fixed_alpha(self, fixed_alpha: Optional[float]):
        for block in self.blocks:
            if block.source_router is None:
                raise RuntimeError("Source-memory attention has not been enabled.")
            block.source_router.set_fixed_alpha(fixed_alpha)

    def reset_source_routers(self, alpha: float):
        for block in self.blocks:
            if block.source_router is None:
                raise RuntimeError("Source-memory attention has not been enabled.")
            block.source_router.reset_output_to_alpha(alpha)

    def set_source_memory_context_normalization(self, enabled: bool):
        for block in self.blocks:
            block.set_source_memory_context_normalization(enabled)

    def initialize_zero_source_outputs_from_base(self, scale: float) -> int:
        initialized = 0
        for block in self.blocks:
            initialized += int(
                block.initialize_source_output_from_base(
                    scale,
                    only_if_zero=True,
                )
            )
        return initialized

    def patchify(self, x: torch.Tensor):
        return self.patch_embedding(x)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2],
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    def forward(self,
                x: torch.Tensor,
                timestep: torch.Tensor,
                context: torch.Tensor,
                clip_feature: Optional[torch.Tensor] = None,
                y: Optional[torch.Tensor] = None,
                use_gradient_checkpointing: bool = False,
                use_gradient_checkpointing_offload: bool = False,
                **kwargs,
                ):
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)

        x, (f, h, w) = self.patchify(x)

        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

        for block in self.blocks:
            if self.training:
                x = gradient_checkpoint_forward(
                    block,
                    use_gradient_checkpointing,
                    use_gradient_checkpointing_offload,
                    x, context, t_mod, freqs
                )
            else:
                x = block(x, context, t_mod, freqs)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x
