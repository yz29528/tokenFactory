from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Set, Tuple, Union
import torch
import torch.nn as nn

from .fp8_linear import ColumnParallelFP8Linear, RowParallelFP8Linear
from .linear_attention import Qwen3_8LinearAttention
from .rms_norm_gated import Qwen3_8RMSNormGated

if TYPE_CHECKING:
    from .causal_lm import Qwen3_8ForCausalLM


def normalize_hf_key(key: str, enable_mtp: bool = False) -> Optional[str]:
    """
    将 HuggingFace 权重键名规范化为 `Qwen3_8ForCausalLM.state_dict()` 键名：
    - 自动过滤视觉编码器权重 (`model.visual.*`, `visual.*`)；
    - 当未启用 MTP (`enable_mtp=False`) 时忽略 `mtp.*` 权重；
    - 将纯文本前缀 (`model.embed_tokens.*`, `model.layers.*`, `model.norm.*`)
      映射至 `model.language_model.*`。
    """
    if key.startswith("model.visual.") or key.startswith("visual."):
        return None
    if not enable_mtp and key.startswith("mtp."):
        return None

    for prefix in ("model.embed_tokens.", "model.layers.", "model.norm."):
        if key.startswith(prefix):
            return "model.language_model." + key[len("model.") :]
    return key


def normalize_hf_state_dict(
    raw_state_dict: Mapping[str, torch.Tensor], enable_mtp: bool = False
) -> Dict[str, torch.Tensor]:
    """过滤并规范化 HuggingFace 原始状态字典中的键名。"""
    normalized: Dict[str, torch.Tensor] = {}
    for key, tensor in raw_state_dict.items():
        norm_key = normalize_hf_key(key, enable_mtp=enable_mtp)
        if norm_key is not None:
            normalized[norm_key] = tensor
    return normalized


def _slice_tensor_for_model(
    model: "Qwen3_8ForCausalLM",
    key: str,
    tensor: torch.Tensor,
    modules: Optional[Mapping[str, nn.Module]] = None,
) -> torch.Tensor:
    """
    当 `tp_size > 1` 时，将完整单卡 HuggingFace 张量按模型当前 `tp_rank` 的并行策略切分为本地分片。
    """
    if model.config.tp_size == 1:
        return tensor

    if modules is None:
        modules = dict(model.named_modules())

    if "." in key:
        mod_name, param_name = key.rsplit(".", 1)
    else:
        mod_name, param_name = "", key

    mod = modules.get(mod_name)
    if isinstance(mod, ColumnParallelFP8Linear):
        if param_name in ("weight", "bias"):
            return mod.slice_full_tensor(tensor, is_scale=False)
        if param_name == "weight_scale_inv":
            return mod.slice_full_tensor(tensor, is_scale=True)

    if isinstance(mod, RowParallelFP8Linear):
        if param_name == "weight":
            return mod.slice_full_tensor(tensor, is_scale=False)
        if param_name == "weight_scale_inv":
            return mod.slice_full_tensor(tensor, is_scale=True)
        if param_name == "bias":
            return tensor

    if isinstance(mod, Qwen3_8LinearAttention) and param_name in ("A_log", "dt_bias"):
        v_start = mod.tp_rank * mod.num_v_heads
        v_end = v_start + mod.num_v_heads
        return tensor[v_start:v_end].contiguous()

    if "." in mod_name:
        parent_name, child_attr = mod_name.rsplit(".", 1)
        parent_mod = modules.get(parent_name)
        if isinstance(parent_mod, Qwen3_8LinearAttention):
            if child_attr == "conv1d" and param_name == "weight":
                return parent_mod.in_proj_qkv.slice_full_tensor(tensor, is_scale=False)
            if child_attr in ("in_proj_b", "in_proj_a") and param_name == "weight":
                v_start = parent_mod.tp_rank * parent_mod.num_v_heads
                v_end = v_start + parent_mod.num_v_heads
                return tensor[v_start:v_end].contiguous()

    return tensor


def _format_strict_load_error(
    missing_keys: List[str], unexpected_keys: List[str]
) -> str:
    parts: List[str] = []
    if missing_keys:
        parts.append(f"缺失权重键 ({len(missing_keys)} 个): {missing_keys[:10]}")
    if unexpected_keys:
        parts.append(f"多余权重键 ({len(unexpected_keys)} 个): {unexpected_keys[:10]}")
    return "加载 HuggingFace 权重失败：" + "；".join(parts)


def _prepare_loaded_tensor(
    mod: Optional[nn.Module],
    param_name: str,
    tensor: torch.Tensor,
    target_device: Optional[Union[str, torch.device]],
    target_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    """按参数/缓冲区高精度约定规范化张量精度与目标设备（保护 FP8 与 FP32 状态参数）。"""
    is_fp8_tensor = hasattr(torch, "float8_e4m3fn") and (
        tensor.dtype == torch.float8_e4m3fn
    )
    desired_dtype: Optional[torch.dtype] = None
    if param_name == "weight_scale_inv":
        desired_dtype = torch.float32
    elif isinstance(mod, Qwen3_8LinearAttention) and param_name == "A_log":
        desired_dtype = torch.float32
    elif isinstance(mod, Qwen3_8RMSNormGated) and param_name == "weight":
        desired_dtype = torch.float32
    elif not is_fp8_tensor and target_dtype is not None and tensor.is_floating_point():
        desired_dtype = target_dtype

    dev = torch.device(target_device) if target_device is not None else tensor.device
    if desired_dtype is not None and (tensor.dtype != desired_dtype or tensor.device != dev):
        return tensor.to(device=dev, dtype=desired_dtype)
    if tensor.device != dev:
        return tensor.to(device=dev)
    return tensor


def _load_single_tensor_into_module(
    modules: Mapping[str, nn.Module],
    key: str,
    tensor: torch.Tensor,
    assign: bool,
) -> None:
    """O(1) 定位叶子模块并直接加载单个张量，避免全模型递归遍历开销。"""
    if "." in key:
        mod_name, param_name = key.rsplit(".", 1)
    else:
        mod_name, param_name = "", key
    leaf = modules.get(mod_name)
    if leaf is None:
        raise KeyError(f"未找到模块 '{mod_name}'（键名: {key}）")
    leaf.load_state_dict({param_name: tensor}, strict=False, assign=assign)


def _model_has_meta_tensors(model: "Qwen3_8ForCausalLM") -> bool:
    return any(p.is_meta for p in model.parameters()) or any(
        b.is_meta for b in model.buffers()
    )


def _infer_non_meta_device(model: "Qwen3_8ForCausalLM") -> torch.device:
    for p in model.parameters():
        if not p.is_meta:
            return p.device
    return torch.device("cpu")


@torch.no_grad()
def load_hf_state_dict(
    model: "Qwen3_8ForCausalLM",
    raw_state_dict: Mapping[str, torch.Tensor],
    strict: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[List[str], List[str]]:
    """
    将 HuggingFace 权重字典加载到 `Qwen3_8ForCausalLM`：
    - 兼容 Qwen 3.5 2B (BF16, `tie_word_embeddings=True`, 检查点通常省略 `lm_head.weight`)
      与 Qwen 3.8 27B-FP8 (`float8_e4m3fn` + `weight_scale_inv`, `tie_word_embeddings=False`)；
    - 自动过滤视觉权重、按 `enable_mtp` 处理 `mtp.*`，并在 `tp_size > 1` 时自动切片；
    - 若模型处于 `meta` 设备，自动使用 `assign=True` 物化参数并还原非持久化缓冲区。
    """
    enable_mtp = model.mtp is not None
    normalized = normalize_hf_state_dict(raw_state_dict, enable_mtp=enable_mtp)
    expected_keys = set(model.state_dict().keys())
    modules = dict(model.named_modules())
    has_meta = _model_has_meta_tensors(model)

    target_device: Optional[Union[str, torch.device]] = device
    if target_device is None and not has_meta:
        target_device = _infer_non_meta_device(model)
    target_dtype: Optional[torch.dtype] = (
        dtype
        if dtype is not None
        else (None if has_meta else model.embed_tokens.weight.dtype)
    )

    to_load: Dict[str, torch.Tensor] = {}
    unexpected_keys: List[str] = []
    for k, v in normalized.items():
        if k not in expected_keys:
            unexpected_keys.append(k)
        else:
            mod_name, param_name = k.rsplit(".", 1) if "." in k else ("", k)
            sliced = _slice_tensor_for_model(model, k, v, modules=modules)
            prepared = _prepare_loaded_tensor(
                modules.get(mod_name),
                param_name,
                sliced,
                target_device=target_device,
                target_dtype=target_dtype,
            )
            if has_meta and prepared.data_ptr() == v.data_ptr():
                prepared = prepared.clone()
            to_load[k] = prepared
    unexpected_keys.sort()

    satisfied_keys: Set[str] = set(to_load.keys())
    if model.config.tie_word_embeddings:
        if "model.language_model.embed_tokens.weight" in to_load:
            to_load.pop("lm_head.weight", None)
            satisfied_keys.add("lm_head.weight")

    missing_keys = sorted(expected_keys - satisfied_keys)
    if strict and (missing_keys or unexpected_keys):
        raise RuntimeError(_format_strict_load_error(missing_keys, unexpected_keys))

    for k, tensor in to_load.items():
        _load_single_tensor_into_module(modules, k, tensor, assign=has_meta)
    if model.config.tie_word_embeddings and not model.embed_tokens.weight.is_meta:
        model.lm_head.weight = model.model.language_model.embed_tokens.weight
    if has_meta:
        resolved_dev = (
            torch.device(target_device)
            if target_device is not None
            else _infer_non_meta_device(model)
        )
        model.materialize_non_persistent_buffers(resolved_dev)

    return missing_keys, unexpected_keys


def _resolve_safetensors_shards(
    checkpoint_path: Union[str, Path], enable_mtp: bool
) -> List[Path]:
    """解析单文件、分片目录或 `model.safetensors.index.json` 所需加载的分片列表（跳过纯视觉分片）。"""
    path = Path(checkpoint_path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"检查点路径不存在: {path}")

    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = index_data.get("weight_map", {})
        shards: List[Path] = []
        seen: Set[str] = set()
        for raw_key, shard_name in weight_map.items():
            if normalize_hf_key(raw_key, enable_mtp=enable_mtp) is None:
                continue
            if shard_name not in seen:
                seen.add(shard_name)
                shard_path = path / shard_name
                if not shard_path.is_file():
                    raise FileNotFoundError(f"缺少 safetensors 分片文件: {shard_path}")
                shards.append(shard_path)
        return shards

    single_file = path / "model.safetensors"
    if single_file.is_file():
        return [single_file]

    shards = sorted(path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"目录 {path} 中未找到 `.safetensors` 权重文件！")
    return shards


@torch.no_grad()
def load_hf_safetensors(
    model: "Qwen3_8ForCausalLM",
    checkpoint_path: Union[str, Path],
    strict: bool = True,
    device: str = "cpu",
    dtype: Optional[torch.dtype] = None,
) -> Tuple[List[str], List[str]]:
    """
    流式加载单文件或分片 `safetensors` 检查点至 `Qwen3_8ForCausalLM`：
    - 延迟导入 `safetensors`，优先使用 `safe_open` 逐张量零冗余流式读取（完全跳过 `model.visual.*` 与未启用 `mtp.*` 字节）；
    - 使用 `assign=True` + 叶子模块直达加载，兼容 `meta` 设备建图与零额外拷贝物化；
    - 当 `tp_size > 1` 且目标为 GPU 时，先在 CPU 切片后再仅传输 `1/tp_size` 分片至目标 GPU，避免全量张量显存峰值；
    - 跳过仅包含视觉编码器 (`model.visual.*`) 的分片以节省 I/O；
    - 自动处理 `tie_word_embeddings`、块级 FP8 与 `tp_size > 1` 权重切片。
    """
    try:
        import safetensors
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ImportError(
            "加载 safetensors 检查点需要安装 `safetensors` 库（可通过 `pip install safetensors` 安装）。"
        ) from exc

    safe_open = getattr(safetensors, "safe_open", None)
    st_device = "cuda:0" if str(device) == "cuda" else str(device)
    open_device = "cpu" if model.config.tp_size > 1 else st_device
    has_meta = _model_has_meta_tensors(model)
    target_dtype: Optional[torch.dtype] = (
        dtype
        if dtype is not None
        else (None if has_meta else model.embed_tokens.weight.dtype)
    )

    enable_mtp = model.mtp is not None
    shard_files = _resolve_safetensors_shards(checkpoint_path, enable_mtp=enable_mtp)
    expected_keys = set(model.state_dict().keys())
    modules = dict(model.named_modules())

    loaded_keys: Set[str] = set()
    unexpected_keys_set: Set[str] = set()
    deferred_lm_head: Optional[torch.Tensor] = None
    deferred_lm_head_loc: Optional[Tuple[Path, str]] = None

    for shard_path in shard_files:
        if safe_open is not None:
            with safe_open(str(shard_path), framework="pt", device=open_device) as f:
                for raw_key in f.keys():
                    k = normalize_hf_key(raw_key, enable_mtp=enable_mtp)
                    if k is None:
                        continue
                    if k not in expected_keys:
                        unexpected_keys_set.add(k)
                        continue
                    if k == "lm_head.weight" and model.config.tie_word_embeddings:
                        deferred_lm_head_loc = (shard_path, raw_key)
                        continue
                    tensor = f.get_tensor(raw_key)
                    mod_name, param_name = k.rsplit(".", 1) if "." in k else ("", k)
                    sliced = _slice_tensor_for_model(model, k, tensor, modules=modules)
                    prepared = _prepare_loaded_tensor(
                        modules.get(mod_name),
                        param_name,
                        sliced,
                        target_device=st_device,
                        target_dtype=target_dtype,
                    )
                    _load_single_tensor_into_module(modules, k, prepared, assign=True)
                    loaded_keys.add(k)
                    del tensor, sliced, prepared
        else:
            raw_shard = load_file(str(shard_path), device=open_device)
            norm_shard = normalize_hf_state_dict(raw_shard, enable_mtp=enable_mtp)
            for k, v in norm_shard.items():
                if k not in expected_keys:
                    unexpected_keys_set.add(k)
                    continue
                if k == "lm_head.weight" and model.config.tie_word_embeddings:
                    deferred_lm_head = v
                    continue
                mod_name, param_name = k.rsplit(".", 1) if "." in k else ("", k)
                sliced = _slice_tensor_for_model(model, k, v, modules=modules)
                prepared = _prepare_loaded_tensor(
                    modules.get(mod_name),
                    param_name,
                    sliced,
                    target_device=st_device,
                    target_dtype=target_dtype,
                )
                _load_single_tensor_into_module(modules, k, prepared, assign=True)
                loaded_keys.add(k)

    if model.config.tie_word_embeddings:
        if "model.language_model.embed_tokens.weight" in loaded_keys:
            loaded_keys.add("lm_head.weight")
            model.lm_head.weight = model.model.language_model.embed_tokens.weight
        elif deferred_lm_head_loc is not None and safe_open is not None:
            with safe_open(
                str(deferred_lm_head_loc[0]), framework="pt", device=st_device
            ) as f:
                lm_t = _prepare_loaded_tensor(
                    model.lm_head,
                    "weight",
                    f.get_tensor(deferred_lm_head_loc[1]),
                    target_device=st_device,
                    target_dtype=target_dtype,
                )
                _load_single_tensor_into_module(
                    modules, "lm_head.weight", lm_t, assign=True
                )
            loaded_keys.add("lm_head.weight")
        elif deferred_lm_head is not None:
            lm_t = _prepare_loaded_tensor(
                model.lm_head,
                "weight",
                deferred_lm_head,
                target_device=st_device,
                target_dtype=target_dtype,
            )
            _load_single_tensor_into_module(
                modules, "lm_head.weight", lm_t, assign=True
            )
            loaded_keys.add("lm_head.weight")

    model.materialize_non_persistent_buffers(st_device)

    missing_keys = sorted(expected_keys - loaded_keys)
    unexpected_keys = sorted(unexpected_keys_set)
    if strict and (missing_keys or unexpected_keys):
        raise RuntimeError(_format_strict_load_error(missing_keys, unexpected_keys))

    if strict:
        remaining_meta = [
            name
            for name, t in (
                list(model.named_parameters()) + list(model.named_buffers())
            )
            if t.is_meta
        ]
        if remaining_meta:
            raise RuntimeError(
                f"加载 safetensors 检查点后仍有张量停留在 meta 设备: {remaining_meta[:10]}"
            )

    return missing_keys, unexpected_keys
