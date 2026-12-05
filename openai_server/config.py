from dataclasses import dataclass, replace
import argparse
from pathlib import Path
from typing import Optional, Sequence
import torch

from qwen3_8 import Qwen3_8Config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ServerConfig:
    """OpenAI 兼容 HTTP 推理服务配置。"""

    host: str = "127.0.0.1"
    port: int = 8000
    model_path: Optional[str] = None
    config_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    served_model_name: Optional[str] = None
    device: str = "auto"
    dtype: str = "auto"
    max_reqs: int = 8
    max_context_len: int = 256
    max_total_tokens: int = 1024
    max_snapshots: int = 16
    chunked_prefill_size: int = 32
    snapshot_interval: int = 16
    enable_mtp: bool = False
    enable_thinking: bool = False
    default_max_tokens: Optional[int] = None
    startup_timeout: float = 300.0
    api_key: Optional[str] = None
    mock_mini: bool = False
    tp_size: int = 1
    fp8_mode: str = "auto"

    def resolve_device(self) -> str:
        raw = self.device.strip().lower()
        if raw == "auto":
            if self.mock_mini:
                return "cpu"
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def resolve_dtype(self) -> torch.dtype:
        raw = self.dtype.strip().lower()
        if raw == "auto":
            if self.resolve_device().startswith("cuda") or (
                self.model_path is not None and not self.mock_mini
            ):
                return torch.bfloat16
            return torch.float32
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        if raw not in mapping:
            raise ValueError(
                f"不支持的 dtype '{self.dtype}'，可选值：auto, bfloat16/bf16, float16/fp16, float32/fp32"
            )
        return mapping[raw]

    def resolve_config_source(self) -> Path:
        if self.config_path is not None:
            return Path(self.config_path)
        if self.model_path is not None:
            return Path(self.model_path)
        return PROJECT_ROOT / "QWEN 3.5 2B"

    def resolve_model_path(self) -> Optional[str]:
        if self.mock_mini:
            return None
        return self.model_path

    def resolve_tokenizer_path(self) -> Optional[str]:
        if self.tokenizer_path is not None:
            return self.tokenizer_path
        if self.mock_mini:
            return None
        source = self.resolve_config_source()
        cand_dir = source.parent if source.is_file() else source
        cand_tok = cand_dir / "tokenizer.json"
        if cand_tok.is_file():
            return str(cand_tok)
        return None

    def resolve_served_model_name(self) -> str:
        if self.served_model_name:
            return self.served_model_name
        base_source = (
            Path(self.model_path)
            if self.model_path is not None
            else self.resolve_config_source()
        )
        name = base_source.parent.name if base_source.is_file() else base_source.name
        if self.mock_mini:
            if name == "QWEN 3.5 2B":
                return "qwen3.5-2b-mini"
            if name == "qwen3.8 27B":
                return "qwen3.8-27b-mini"
            return f"{name}-mini"
        return name

    def load_model_config(self) -> Qwen3_8Config:
        cfg = Qwen3_8Config.from_json_file(self.resolve_config_source())
        if not self.mock_mini:
            cfg = replace(
                cfg, fp8_mode=self.fp8_mode, tp_size=self.tp_size, tp_rank=0
            )
            cfg.validate_tp(self.tp_size)
            return cfg
        is_1to1 = cfg.linear_num_value_heads == cfg.linear_num_key_heads
        mini_k_heads = max(2, self.tp_size)
        mini_v_heads = mini_k_heads if is_1to1 else mini_k_heads * 3
        mini_attn_heads = max(4, self.tp_size * 2)
        if mini_attn_heads % 2 != 0:
            mini_attn_heads *= 2
        mini_kv_heads = (
            2
            if (
                cfg.num_key_value_heads >= 2
                and (2 % self.tp_size == 0 or self.tp_size % 2 == 0)
            )
            else 1
        )
        mini_intermediate = 256 if 256 % self.tp_size == 0 else self.tp_size * 64
        mini_cfg = replace(
            cfg,
            vocab_size=min(cfg.vocab_size, 2000),
            hidden_size=128,
            intermediate_size=mini_intermediate,
            num_hidden_layers=4,
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            num_attention_heads=mini_attn_heads,
            num_key_value_heads=mini_kv_heads,
            head_dim=32,
            linear_num_key_heads=mini_k_heads,
            linear_key_head_dim=16,
            linear_num_value_heads=mini_v_heads,
            linear_value_head_dim=16,
            max_position_embeddings=max(cfg.max_position_embeddings, self.max_context_len),
            fp8_mode=self.fp8_mode,
            tp_size=self.tp_size,
            tp_rank=0,
        )
        mini_cfg.validate_tp(self.tp_size)
        return mini_cfg


def parse_args(argv: Optional[Sequence[str]] = None) -> ServerConfig:
    parser = argparse.ArgumentParser(
        prog="openai_server",
        description="基于 tokenFactory 混合注意力引擎的 OpenAI 兼容 HTTP API 服务",
    )
    parser.add_argument("--host", default="127.0.0.1", help="监听主机地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument(
        "--model-path",
        default=None,
        help="真实 safetensors 权重目录或文件路径（例如 'QWEN 3.5 2B'）",
    )
    parser.add_argument(
        "--config-path",
        default=None,
        help="模型配置文件或目录（默认优先取 --model-path，否则取 'QWEN 3.5 2B'）",
    )
    parser.add_argument(
        "--tokenizer-path",
        default=None,
        help="HuggingFace tokenizer.json 路径（未指定时自动探测模型目录）",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="/v1/models 返回及请求校验使用的对外模型名称",
    )
    parser.add_argument(
        "--device", default="auto", help="推理设备：auto, cpu 或 cuda"
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        help="权重精度：auto, bfloat16/bf16, float16/fp16, float32/fp32",
    )
    parser.add_argument("--max-reqs", type=int, default=8, help="最大并发请求槽位数")
    parser.add_argument("--max-context-len", type=int, default=256, help="最大上下文长度")
    parser.add_argument(
        "--max-total-tokens", type=int, default=1024, help="KV 池最大总槽位数"
    )
    parser.add_argument(
        "--max-snapshots", type=int, default=16, help="RadixCache 线性状态快照槽位数"
    )
    parser.add_argument(
        "--chunked-prefill-size", type=int, default=32, help="单步分块预填充 Token 预算"
    )
    parser.add_argument(
        "--snapshot-interval", type=int, default=16, help="周期性线性状态快照间隔"
    )
    parser.add_argument(
        "--enable-mtp", action="store_true", help="启用 Multi-Token Prediction 投机解码"
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="默认开启 Qwen 3.5 `<think>` 深度思考推理模式",
    )
    parser.add_argument(
        "--default-max-tokens",
        type=int,
        default=None,
        help="请求未指定 max_tokens/max_output_tokens 时的默认最大生成 Token 数，留空则自动使用剩余上下文上限",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=300.0,
        help="等待引擎子进程与权重加载就绪的超时秒数",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="可选 Bearer API Key（配置后对 /v1/* 请求开启鉴权）",
    )
    parser.add_argument(
        "--mock-mini",
        action="store_true",
        help="使用缩小的 4 层随机权重配置启动，跳过真实磁盘权重加载（便于本地联调）",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="张量并行卡数 / Worker 进程数（默认 1）",
    )
    parser.add_argument(
        "--fp8-mode",
        choices=["auto", "on_the_fly", "inplace", "cache"],
        default="auto",
        help="无 Triton/SM89+ FP8 算子时的回退模式：auto(GPU瞬时反量化), on_the_fly, inplace(原地转BF16), cache",
    )

    ns = parser.parse_args(argv)
    if ns.default_max_tokens is not None and ns.default_max_tokens < 1:
        parser.error("--default-max-tokens must be >= 1")
    if ns.tp_size < 1:
        parser.error("--tp-size must be >= 1")
    return ServerConfig(
        host=ns.host,
        port=ns.port,
        model_path=ns.model_path,
        config_path=ns.config_path,
        tokenizer_path=ns.tokenizer_path,
        served_model_name=ns.served_model_name,
        device=ns.device,
        dtype=ns.dtype,
        max_reqs=ns.max_reqs,
        max_context_len=ns.max_context_len,
        max_total_tokens=ns.max_total_tokens,
        max_snapshots=ns.max_snapshots,
        chunked_prefill_size=ns.chunked_prefill_size,
        snapshot_interval=ns.snapshot_interval,
        enable_mtp=ns.enable_mtp,
        enable_thinking=ns.enable_thinking,
        default_max_tokens=ns.default_max_tokens,
        startup_timeout=ns.startup_timeout,
        api_key=ns.api_key,
        mock_mini=ns.mock_mini,
        tp_size=ns.tp_size,
        fp8_mode=ns.fp8_mode,
    )
