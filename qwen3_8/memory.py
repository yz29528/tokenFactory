from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Union
import torch

from .config import Qwen3_8Config


@dataclass(frozen=True)
class MemoryFootprint:
    """单张卡 (per TP rank) 在不同显存池上的精确理论字节预算。"""

    tp_size: int
    fp8_mode: str
    is_fp8: bool
    enable_mtp: bool
    max_reqs: int
    max_total_tokens: int
    max_snapshots: int
    weights_bytes: int
    full_kv_bytes: int
    mtp_kv_bytes: int
    mtp_hidden_bytes: int
    linear_state_bytes: int

    @property
    def total_bytes(self) -> int:
        return (
            self.weights_bytes
            + self.full_kv_bytes
            + self.mtp_kv_bytes
            + self.mtp_hidden_bytes
            + self.linear_state_bytes
        )

    @property
    def kv_bytes_per_token(self) -> float:
        if self.max_total_tokens <= 0:
            return 0.0
        return (
            self.full_kv_bytes + self.mtp_kv_bytes + self.mtp_hidden_bytes
        ) / float(self.max_total_tokens)

    @property
    def linear_state_bytes_per_slot(self) -> float:
        total_slots = self.max_reqs + self.max_snapshots
        if total_slots <= 0:
            return 0.0
        return self.linear_state_bytes / float(total_slots)


def _dtype_nbytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _linear_weight_bytes(
    out_features: int,
    in_features: int,
    *,
    is_fp8: bool,
    resolved_fp8_mode: str,
    dtype_bytes: int,
    block_h: int,
    block_w: int,
    bias: bool = False,
) -> int:
    numel = out_features * in_features
    bias_bytes = out_features * dtype_bytes if bias else 0
    if not is_fp8:
        return numel * dtype_bytes + bias_bytes
    if resolved_fp8_mode == "inplace":
        return numel * dtype_bytes + bias_bytes
    scale_h = math.ceil(out_features / block_h)
    scale_w = math.ceil(in_features / block_w)
    scale_bytes = scale_h * scale_w * 4
    if resolved_fp8_mode == "cache":
        return numel * (1 + dtype_bytes) + scale_bytes + bias_bytes
    return numel + scale_bytes + bias_bytes


def _col_parallel_linear_bytes(
    in_features: int,
    global_out_features: int,
    *,
    tp_size: int,
    is_fp8: bool,
    resolved_fp8_mode: str,
    dtype_bytes: int,
    block_h: int,
    block_w: int,
    bias: bool = False,
    partition_sizes: Optional[Sequence[int]] = None,
    num_total_heads: Optional[int] = None,
) -> int:
    if partition_sizes is not None:
        local_out = global_out_features // tp_size
        eff_block_h = (
            math.gcd(block_h, *(p // tp_size for p in partition_sizes))
            if (tp_size > 1 and is_fp8)
            else block_h
        )
    elif num_total_heads is not None and num_total_heads < tp_size:
        local_out = global_out_features // num_total_heads
        eff_block_h = (
            math.gcd(block_h, local_out) if (tp_size > 1 and is_fp8) else block_h
        )
    else:
        local_out = global_out_features // tp_size
        eff_block_h = (
            math.gcd(block_h, local_out) if (tp_size > 1 and is_fp8) else block_h
        )
    return _linear_weight_bytes(
        local_out,
        in_features,
        is_fp8=is_fp8,
        resolved_fp8_mode=resolved_fp8_mode,
        dtype_bytes=dtype_bytes,
        block_h=eff_block_h,
        block_w=block_w,
        bias=bias,
    )


def _row_parallel_linear_bytes(
    global_in_features: int,
    out_features: int,
    *,
    tp_size: int,
    is_fp8: bool,
    resolved_fp8_mode: str,
    dtype_bytes: int,
    block_h: int,
    block_w: int,
    bias: bool = False,
) -> int:
    local_in = global_in_features // tp_size
    eff_block_w = (
        math.gcd(block_w, local_in) if (tp_size > 1 and is_fp8) else block_w
    )
    return _linear_weight_bytes(
        out_features,
        local_in,
        is_fp8=is_fp8,
        resolved_fp8_mode=resolved_fp8_mode,
        dtype_bytes=dtype_bytes,
        block_h=block_h,
        block_w=eff_block_w,
        bias=bias,
    )


def _decoder_layer_weight_bytes(
    config: Qwen3_8Config,
    layer_type: str,
    *,
    tp_size: int,
    is_fp8: bool,
    resolved_fp8_mode: str,
    dtype_bytes: int,
    block_h: int,
    block_w: int,
) -> int:
    total = 2 * config.hidden_size * dtype_bytes  # input_layernorm + post_attention_layernorm

    # MLP: gate_proj, up_proj, down_proj
    total += 2 * _col_parallel_linear_bytes(
        config.hidden_size,
        config.intermediate_size,
        tp_size=tp_size,
        is_fp8=is_fp8,
        resolved_fp8_mode=resolved_fp8_mode,
        dtype_bytes=dtype_bytes,
        block_h=block_h,
        block_w=block_w,
    )
    total += _row_parallel_linear_bytes(
        config.intermediate_size,
        config.hidden_size,
        tp_size=tp_size,
        is_fp8=is_fp8,
        resolved_fp8_mode=resolved_fp8_mode,
        dtype_bytes=dtype_bytes,
        block_h=block_h,
        block_w=block_w,
    )

    if layer_type == "full_attention":
        global_q_out = config.num_attention_heads * config.head_dim * (
            2 if config.attn_output_gate else 1
        )
        global_kv_out = config.num_key_value_heads * config.head_dim
        total += _col_parallel_linear_bytes(
            config.hidden_size,
            global_q_out,
            tp_size=tp_size,
            is_fp8=is_fp8,
            resolved_fp8_mode=resolved_fp8_mode,
            dtype_bytes=dtype_bytes,
            block_h=block_h,
            block_w=block_w,
            bias=config.attention_bias,
        )
        total += 2 * _col_parallel_linear_bytes(
            config.hidden_size,
            global_kv_out,
            tp_size=tp_size,
            is_fp8=is_fp8,
            resolved_fp8_mode=resolved_fp8_mode,
            dtype_bytes=dtype_bytes,
            block_h=block_h,
            block_w=block_w,
            bias=config.attention_bias,
            num_total_heads=config.num_key_value_heads,
        )
        total += _row_parallel_linear_bytes(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            tp_size=tp_size,
            is_fp8=is_fp8,
            resolved_fp8_mode=resolved_fp8_mode,
            dtype_bytes=dtype_bytes,
            block_h=block_h,
            block_w=block_w,
            bias=config.attention_bias,
        )
        total += 2 * config.head_dim * dtype_bytes  # q_norm + k_norm
    elif layer_type == "linear_attention":
        global_k_dim = config.linear_num_key_heads * config.linear_key_head_dim
        global_v_dim = config.linear_num_value_heads * config.linear_value_head_dim
        global_conv_dim = global_k_dim * 2 + global_v_dim
        local_v_heads = config.linear_num_value_heads // tp_size
        local_conv_dim = global_conv_dim // tp_size

        total += _col_parallel_linear_bytes(
            config.hidden_size,
            global_conv_dim,
            tp_size=tp_size,
            is_fp8=is_fp8,
            resolved_fp8_mode=resolved_fp8_mode,
            dtype_bytes=dtype_bytes,
            block_h=block_h,
            block_w=block_w,
            partition_sizes=[global_k_dim, global_k_dim, global_v_dim],
        )
        total += _col_parallel_linear_bytes(
            config.hidden_size,
            global_v_dim,
            tp_size=tp_size,
            is_fp8=is_fp8,
            resolved_fp8_mode=resolved_fp8_mode,
            dtype_bytes=dtype_bytes,
            block_h=block_h,
            block_w=block_w,
        )
        # in_proj_b, in_proj_a (non-FP8), conv1d, A_log (FP32), dt_bias, norm (FP32)
        total += 2 * local_v_heads * config.hidden_size * dtype_bytes
        total += local_conv_dim * config.linear_conv_kernel_dim * dtype_bytes
        total += local_v_heads * 4
        total += local_v_heads * dtype_bytes
        total += config.linear_value_head_dim * 4
        total += _row_parallel_linear_bytes(
            global_v_dim,
            config.hidden_size,
            tp_size=tp_size,
            is_fp8=is_fp8,
            resolved_fp8_mode=resolved_fp8_mode,
            dtype_bytes=dtype_bytes,
            block_h=block_h,
            block_w=block_w,
        )
    else:
        raise ValueError(f"未知的 layer_type: {layer_type}")

    return total


def estimate_model_memory(
    config: Qwen3_8Config,
    max_reqs: int,
    max_total_tokens: int,
    max_snapshots: int,
    dtype: torch.dtype = torch.bfloat16,
    enable_mtp: bool = False,
    tp_size: Optional[int] = None,
    fp8_mode: Optional[str] = None,
) -> MemoryFootprint:
    """精确估算单卡 (per TP rank) 模型权重、Full KV、MTP 缓存与 Linear State 的理论显存占用。"""
    tp = config.tp_size if tp_size is None else tp_size
    config.validate_tp(tp)

    raw_mode = config.fp8_mode if fp8_mode is None else fp8_mode
    resolved_fp8_mode = "on_the_fly" if raw_mode == "auto" else raw_mode
    dtype_bytes = _dtype_nbytes(dtype)

    quant_cfg = config.quantization_config
    is_fp8 = isinstance(quant_cfg, dict) and quant_cfg.get("quant_method") == "fp8"
    block_size = (
        quant_cfg.get("weight_block_size", [128, 128])
        if isinstance(quant_cfg, dict)
        else [128, 128]
    )
    block_h, block_w = int(block_size[0]), int(block_size[1])

    # 1. 模型权重
    weights_bytes = config.vocab_size * config.hidden_size * dtype_bytes  # embed_tokens
    if not config.tie_word_embeddings:
        weights_bytes += config.vocab_size * config.hidden_size * dtype_bytes  # lm_head
    weights_bytes += config.hidden_size * dtype_bytes  # model.language_model.norm

    for layer_type in config.layer_types:
        weights_bytes += _decoder_layer_weight_bytes(
            config,
            layer_type,
            tp_size=tp,
            is_fp8=is_fp8,
            resolved_fp8_mode=resolved_fp8_mode,
            dtype_bytes=dtype_bytes,
            block_h=block_h,
            block_w=block_w,
        )

    use_mtp = enable_mtp and config.mtp_num_hidden_layers > 0
    if use_mtp:
        weights_bytes += 3 * config.hidden_size * dtype_bytes  # pre_fc_norms + mtp.norm
        weights_bytes += (config.hidden_size * 2) * config.hidden_size * dtype_bytes  # mtp.fc
        for _ in range(config.mtp_num_hidden_layers):
            weights_bytes += _decoder_layer_weight_bytes(
                config,
                "full_attention",
                tp_size=tp,
                is_fp8=is_fp8,
                resolved_fp8_mode=resolved_fp8_mode,
                dtype_bytes=dtype_bytes,
                block_h=block_h,
                block_w=block_w,
            )

    # 2. Full Attention KV Cache
    num_full_layers = len(config.full_attention_layer_indices)
    local_kv_heads = max(1, config.num_key_value_heads // tp)
    full_kv_bytes = (
        num_full_layers
        * 2
        * max_total_tokens
        * local_kv_heads
        * config.head_dim
        * dtype_bytes
    )

    # 3. MTP 额外缓冲 (MTP KV + _mtp_hidden_buffer)
    if use_mtp:
        mtp_kv_bytes = (
            config.mtp_num_hidden_layers
            * 2
            * max_total_tokens
            * local_kv_heads
            * config.head_dim
            * dtype_bytes
        )
        mtp_hidden_bytes = max_total_tokens * config.hidden_size * dtype_bytes
    else:
        mtp_kv_bytes = 0
        mtp_hidden_bytes = 0

    # 4. Linear Attention 双区状态池
    num_linear_layers = len(config.linear_attention_layer_indices)
    local_k_heads = config.linear_num_key_heads // tp
    local_v_heads = config.linear_num_value_heads // tp
    conv_dim = (
        2 * local_k_heads * config.linear_key_head_dim
        + local_v_heads * config.linear_value_head_dim
    )
    ssm_dtype_bytes = 4 if config.mamba_ssm_dtype == "float32" else dtype_bytes
    per_layer_per_slot = (
        conv_dim * (config.linear_conv_kernel_dim - 1) * dtype_bytes
        + local_v_heads
        * config.linear_key_head_dim
        * config.linear_value_head_dim
        * ssm_dtype_bytes
    )
    linear_state_bytes = (
        num_linear_layers * (max_reqs + max_snapshots) * per_layer_per_slot
    )

    return MemoryFootprint(
        tp_size=tp,
        fp8_mode=raw_mode,
        is_fp8=is_fp8,
        enable_mtp=use_mtp,
        max_reqs=max_reqs,
        max_total_tokens=max_total_tokens,
        max_snapshots=max_snapshots,
        weights_bytes=weights_bytes,
        full_kv_bytes=full_kv_bytes,
        mtp_kv_bytes=mtp_kv_bytes,
        mtp_hidden_bytes=mtp_hidden_bytes,
        linear_state_bytes=linear_state_bytes,
    )


def _fmt_gib(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 3):.2f} GiB"


def format_memory_summary(
    footprint: MemoryFootprint,
    device: Optional[Union[str, torch.device]] = None,
) -> str:
    """格式化输出单卡显存预算摘要；当超出 CUDA 设备安全水位 (>90%) 时附带告警。"""
    lines: List[str] = [
        f"[Memory Budget | tp_size={footprint.tp_size}, fp8={footprint.is_fp8} ({footprint.fp8_mode}), mtp={footprint.enable_mtp}]",
        (
            f"  Weights/rank : {_fmt_gib(footprint.weights_bytes)} | "
            f"Full KV ({footprint.max_total_tokens} tok): {_fmt_gib(footprint.full_kv_bytes)} | "
            f"MTP KV+Hid: {_fmt_gib(footprint.mtp_kv_bytes + footprint.mtp_hidden_bytes)} | "
            f"Linear State ({footprint.max_reqs}+{footprint.max_snapshots} slots): {_fmt_gib(footprint.linear_state_bytes)}"
        ),
        (
            f"  Total/rank   : {_fmt_gib(footprint.total_bytes)} "
            f"({footprint.kv_bytes_per_token / 1024:.1f} KiB/tok, "
            f"{footprint.linear_state_bytes_per_slot / (1024 ** 2):.2f} MiB/slot)"
        ),
    ]

    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device)
        dev_idx = dev.index if dev.index is not None else 0
        if dev_idx < torch.cuda.device_count():
            total_vram = torch.cuda.get_device_properties(dev_idx).total_memory
            ratio = footprint.total_bytes / float(total_vram)
            if ratio > 0.90:
                lines.append(
                    f"  [WARNING] 预计单卡占用 {_fmt_gib(footprint.total_bytes)} 已超过物理显存 "
                    f"{_fmt_gib(total_vram)} 的 90%（{ratio * 100:.1f}%），"
                    "可能触发 OOM 或 Windows WDDM 共享内存溢出（请调小 --max-total-tokens / --max-reqs / --max-snapshots 或增大 --tp-size）。"
                )
    return "\n".join(lines)
