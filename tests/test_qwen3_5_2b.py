from dataclasses import replace
import json
from pathlib import Path
import sys
import threading
import types
from typing import Dict, List
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine import Request, Scheduler
from qwen3_8 import (
    ForwardBatch,
    Qwen3HybridCachePool,
    Qwen3HybridConfig,
    Qwen3HybridForCausalLM,
    Qwen3_8Config,
    Qwen3_8FP8Linear,
    Qwen3_8ForCausalLM,
    Qwen3_8HybridCachePool,
    normalize_hf_key,
)


def _make_qwen3_5_2b_mini_config() -> Qwen3_8Config:
    cfg = Qwen3_8Config.from_json_file(PROJECT_ROOT / "QWEN 3.5 2B" / "config.json")
    return replace(
        cfg,
        vocab_size=500,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        tp_size=1,
        tp_rank=0,
    )


def _make_qwen3_8_27b_mini_config() -> Qwen3_8Config:
    cfg = Qwen3_8Config.from_json_file(PROJECT_ROOT / "qwen3.8 27B" / "config.json")
    return replace(
        cfg,
        vocab_size=500,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_num_value_heads=6,
        linear_value_head_dim=16,
        tp_size=1,
        tp_rank=0,
    )


def _randomize_norm_weights(model: Qwen3_8ForCausalLM) -> None:
    """为模型中的零初始化 RMSNorm 权重注入非零值，确保前向对比对归一化层参数敏感。"""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.copy_(torch.randn_like(param) * 0.05)


def test_qwen3_5_2b_full_meta_shapes_and_cache_pool() -> None:
    """验证完整 24 层 Qwen 3.5 2B 配置解析、meta 设备模型形状、权重绑定与混合显存池结构。"""
    assert Qwen3HybridConfig is Qwen3_8Config
    assert Qwen3HybridForCausalLM is Qwen3_8ForCausalLM
    assert Qwen3HybridCachePool is Qwen3_8HybridCachePool

    model_dir = PROJECT_ROOT / "QWEN 3.5 2B"
    cfg_file = Qwen3_8Config.from_json_file(model_dir / "config.json")
    cfg_dir = Qwen3_8Config.from_pretrained(model_dir)
    assert cfg_file == cfg_dir

    assert cfg_file.model_type == "qwen3_5_text"
    assert cfg_file.num_hidden_layers == 24
    assert len(cfg_file.linear_attention_layer_indices) == 18
    assert len(cfg_file.full_attention_layer_indices) == 6
    assert cfg_file.hidden_size == 2048
    assert cfg_file.intermediate_size == 6144
    assert cfg_file.num_attention_heads == 8
    assert cfg_file.num_key_value_heads == 2
    assert cfg_file.head_dim == 256
    assert cfg_file.rotary_dim == 64
    assert cfg_file.linear_num_key_heads == 16
    assert cfg_file.linear_num_value_heads == 16
    assert cfg_file.linear_key_head_dim == 128
    assert cfg_file.linear_value_head_dim == 128
    assert cfg_file.tie_word_embeddings is True
    assert cfg_file.quantization_config is None
    assert cfg_file.bos_token_id == 248044
    assert cfg_file.eos_token_id == 248044

    with torch.device("meta"):
        model = Qwen3_8ForCausalLM(cfg_file, enable_mtp=True)
        pool = Qwen3_8HybridCachePool(
            cfg_file, max_reqs=4, max_total_tokens=128, max_snapshots=8, device="meta"
        )

    sd = model.state_dict()
    assert not any(k.endswith("weight_scale_inv") for k in sd)
    assert model.layers[0].linear_attn.in_proj_qkv.is_fp8 is False
    assert model.layers[3].self_attn.q_proj.is_fp8 is False
    assert model.layers[0].mlp.gate_proj.is_fp8 is False
    assert model.lm_head.weight is model.embed_tokens.weight
    assert model.layers[0].linear_attn.num_v_per_k == 1

    assert sd["model.language_model.embed_tokens.weight"].shape == (248320, 2048)
    assert sd["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].shape == (
        6144,
        2048,
    )
    assert sd["model.language_model.layers.0.linear_attn.in_proj_z.weight"].shape == (
        2048,
        2048,
    )
    assert sd["model.language_model.layers.0.linear_attn.in_proj_a.weight"].shape == (
        16,
        2048,
    )
    assert sd["model.language_model.layers.0.linear_attn.in_proj_b.weight"].shape == (
        16,
        2048,
    )
    assert sd["model.language_model.layers.0.linear_attn.conv1d.weight"].shape == (
        6144,
        1,
        4,
    )
    assert sd["model.language_model.layers.0.linear_attn.out_proj.weight"].shape == (
        2048,
        2048,
    )
    assert sd["model.language_model.layers.3.self_attn.q_proj.weight"].shape == (
        4096,
        2048,
    )
    assert sd["model.language_model.layers.3.self_attn.k_proj.weight"].shape == (
        512,
        2048,
    )
    assert sd["model.language_model.layers.3.self_attn.v_proj.weight"].shape == (
        512,
        2048,
    )
    assert sd["model.language_model.layers.3.self_attn.o_proj.weight"].shape == (
        2048,
        2048,
    )
    assert sd["model.language_model.layers.0.mlp.gate_proj.weight"].shape == (
        6144,
        2048,
    )
    assert sd["model.language_model.layers.0.mlp.down_proj.weight"].shape == (
        2048,
        6144,
    )

    assert pool.k_buffer.shape == (6, 128, 2, 256)
    assert pool.conv_state.shape == (18, 12, 6144, 3)
    assert pool.ssm_state.shape == (18, 12, 16, 128, 128)


def test_qwen3_5_2b_full_tp2_and_tp4_meta_shapes() -> None:
    """验证完整 24 层 Qwen 3.5 2B 在 TP=2 与 TP=4（触发 KV 头复制）下的切分形状与显存池形状。"""
    base_cfg = Qwen3_8Config.from_json_file(PROJECT_ROOT / "QWEN 3.5 2B" / "config.json")

    tp2_cfg = replace(base_cfg, tp_size=2, tp_rank=0)
    with torch.device("meta"):
        m2 = Qwen3_8ForCausalLM(tp2_cfg, enable_mtp=True)
        p2 = Qwen3_8HybridCachePool(
            tp2_cfg, max_reqs=4, max_total_tokens=128, max_snapshots=8, device="meta"
        )
    sd2 = m2.state_dict()
    assert m2.layers[3].self_attn.num_heads == 4
    assert m2.layers[3].self_attn.num_kv_heads == 1
    assert sd2["model.language_model.layers.3.self_attn.q_proj.weight"].shape == (
        2048,
        2048,
    )
    assert sd2["model.language_model.layers.3.self_attn.k_proj.weight"].shape == (
        256,
        2048,
    )
    assert sd2["model.language_model.layers.3.self_attn.o_proj.weight"].shape == (
        2048,
        1024,
    )
    assert sd2["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].shape == (
        3072,
        2048,
    )
    assert sd2["model.language_model.layers.0.linear_attn.in_proj_z.weight"].shape == (
        1024,
        2048,
    )
    assert sd2["model.language_model.layers.0.linear_attn.out_proj.weight"].shape == (
        2048,
        1024,
    )
    assert m2.layers[0].linear_attn.num_v_per_k == 1
    assert sd2["model.language_model.layers.0.mlp.gate_proj.weight"].shape == (
        3072,
        2048,
    )
    assert sd2["model.language_model.layers.0.mlp.down_proj.weight"].shape == (
        2048,
        3072,
    )
    assert p2.k_buffer.shape == (6, 128, 1, 256)
    assert p2.conv_state.shape == (18, 12, 3072, 3)
    assert p2.ssm_state.shape == (18, 12, 8, 128, 128)

    tp4_cfg = replace(base_cfg, tp_size=4, tp_rank=0)
    with torch.device("meta"):
        m4 = Qwen3_8ForCausalLM(tp4_cfg, enable_mtp=True)
        p4 = Qwen3_8HybridCachePool(
            tp4_cfg, max_reqs=4, max_total_tokens=128, max_snapshots=8, device="meta"
        )
    sd4 = m4.state_dict()
    assert m4.layers[3].self_attn.num_heads == 2
    assert m4.layers[3].self_attn.num_kv_heads == 1
    assert m4.layers[3].self_attn.num_queries_per_kv == 2
    assert sd4["model.language_model.layers.3.self_attn.q_proj.weight"].shape == (
        1024,
        2048,
    )
    assert sd4["model.language_model.layers.3.self_attn.k_proj.weight"].shape == (
        256,
        2048,
    )
    assert sd4["model.language_model.layers.3.self_attn.v_proj.weight"].shape == (
        256,
        2048,
    )
    assert sd4["model.language_model.layers.3.self_attn.o_proj.weight"].shape == (
        2048,
        512,
    )
    assert sd4["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].shape == (
        1536,
        2048,
    )
    assert sd4["model.language_model.layers.0.linear_attn.in_proj_z.weight"].shape == (
        512,
        2048,
    )
    assert sd4["model.language_model.layers.0.linear_attn.out_proj.weight"].shape == (
        2048,
        512,
    )
    assert m4.layers[0].linear_attn.num_v_per_k == 1
    assert sd4["model.language_model.layers.0.mlp.gate_proj.weight"].shape == (
        1536,
        2048,
    )
    assert sd4["model.language_model.layers.0.mlp.down_proj.weight"].shape == (
        2048,
        1536,
    )
    assert p4.k_buffer.shape == (6, 128, 1, 256)
    assert p4.conv_state.shape == (18, 12, 1536, 3)
    assert p4.ssm_state.shape == (18, 12, 4, 128, 128)


def test_hf_weight_loader_tied_bf16_and_untied_fp8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证统一 HuggingFace 权重加载器同时兼容 Qwen 3.5 2B (tied BF16) 与 Qwen 3.8 27B (untied FP8)。"""
    torch.manual_seed(1234)

    # 1. Qwen 3.5 2B (tie_word_embeddings=True, 无量化配置)
    cfg_2b = _make_qwen3_5_2b_mini_config()
    src = Qwen3_8ForCausalLM(cfg_2b, enable_mtp=True).eval()
    _randomize_norm_weights(src)

    # 构造模拟 HF 检查点：省略 lm_head.weight，并混入视觉权重
    hf_sd: Dict[str, torch.Tensor] = {
        k: v.detach().clone()
        for k, v in src.state_dict().items()
        if k != "lm_head.weight"
    }
    hf_sd["model.visual.blocks.0.attn.qkv.weight"] = torch.randn(4, 4)
    hf_sd["visual.patch_embed.proj.weight"] = torch.randn(4, 4)

    assert normalize_hf_key("model.visual.blocks.0.attn.qkv.weight") is None
    assert normalize_hf_key("visual.patch_embed.proj.weight") is None
    assert normalize_hf_key("mtp.fc.weight", enable_mtp=False) is None
    assert normalize_hf_key("mtp.fc.weight", enable_mtp=True) == "mtp.fc.weight"

    # enable_mtp=False 自动忽略 mtp.* 并保持权重绑定
    dst_no_mtp = Qwen3_8ForCausalLM(cfg_2b, enable_mtp=False).eval()
    missing, unexpected = dst_no_mtp.load_hf_state_dict(hf_sd, strict=True)
    assert missing == [] and unexpected == []
    assert dst_no_mtp.lm_head.weight is dst_no_mtp.embed_tokens.weight

    # enable_mtp=True 完整加载并保持前向 & MTP 数值完全一致
    dst_mtp = Qwen3_8ForCausalLM(cfg_2b, enable_mtp=True).eval()
    missing, unexpected = dst_mtp.load_hf_state_dict(hf_sd, strict=True)
    assert missing == [] and unexpected == []
    assert dst_mtp.lm_head.weight is dst_mtp.embed_tokens.weight

    input_ids = torch.tensor([11, 22, 33, 44], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    req_to_token = torch.full((2, 16), -1, dtype=torch.long)
    req_to_token[0, :4] = torch.tensor([1, 2, 3, 4])
    batch = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([4]),
        prefix_lens=torch.tensor([0]),
        extend_lens=[4],
        out_cache_loc=torch.tensor([1, 2, 3, 4]),
        req_to_token=req_to_token,
        is_prefill=True,
    )
    src_pool = Qwen3_8HybridCachePool(
        cfg_2b, max_reqs=2, max_total_tokens=16, max_snapshots=2, dtype=torch.float32
    )
    dst_pool = Qwen3_8HybridCachePool(
        cfg_2b, max_reqs=2, max_total_tokens=16, max_snapshots=2, dtype=torch.float32
    )
    src_logits = src(input_ids, positions, src_pool, batch)
    dst_logits = dst_mtp(input_ids, positions, dst_pool, batch)
    assert torch.equal(src_logits, dst_logits)

    next_ids = torch.tensor([55], dtype=torch.long)
    next_pos = torch.tensor([3], dtype=torch.long)
    mtp_batch = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([4]),
        prefix_lens=torch.tensor([3]),
        extend_lens=[1],
        out_cache_loc=torch.tensor([4]),
        req_to_token=req_to_token,
        is_prefill=False,
    )
    src_mtp_logits = src.forward_mtp(
        next_ids, next_pos, src_pool.get_mtp_cache_pool(), mtp_batch
    )
    dst_mtp_logits = dst_mtp.forward_mtp(
        next_ids, next_pos, dst_pool.get_mtp_cache_pool(), mtp_batch
    )
    assert torch.equal(src_mtp_logits, dst_mtp_logits)

    # 转换到 BF16 后仍然保持权重绑定
    dst_bf16 = dst_mtp.to(dtype=torch.bfloat16)
    assert dst_bf16.lm_head.weight is dst_bf16.embed_tokens.weight
    assert dst_bf16.lm_head.weight.dtype == torch.bfloat16

    # 纯文本键名前缀 (model.embed_tokens.*, model.layers.*, model.norm.*) 兼容加载
    pure_text_sd: Dict[str, torch.Tensor] = {}
    for k, v in hf_sd.items():
        if k.startswith("mtp.") or k.startswith("model.visual.") or k.startswith("visual."):
            continue
        if k.startswith("model.language_model."):
            pure_text_sd["model." + k[len("model.language_model.") :]] = v
        else:
            pure_text_sd[k] = v
    dst_pure = Qwen3_8ForCausalLM(cfg_2b, enable_mtp=False).eval()
    dst_pure.load_hf_state_dict(pure_text_sd, strict=True)
    pure_pool = Qwen3_8HybridCachePool(
        cfg_2b, max_reqs=2, max_total_tokens=16, max_snapshots=2, dtype=torch.float32
    )
    assert torch.equal(dst_pure(input_ids, positions, pure_pool, batch), src_logits)

    # strict=True 对真正缺失/多余键报错且不污染原模型参数
    dst_guard = Qwen3_8ForCausalLM(cfg_2b, enable_mtp=False).eval()
    before_embed = dst_guard.embed_tokens.weight.detach().clone()
    bad_missing = {
        k: v
        for k, v in hf_sd.items()
        if k != "model.language_model.norm.weight"
    }
    with pytest.raises(RuntimeError, match="缺失权重键"):
        dst_guard.load_hf_state_dict(bad_missing, strict=True)
    assert torch.equal(dst_guard.embed_tokens.weight, before_embed)

    bad_unexpected = dict(hf_sd)
    bad_unexpected["model.language_model.unexpected_weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="多余权重键"):
        dst_guard.load_hf_state_dict(bad_unexpected, strict=True)
    assert torch.equal(dst_guard.embed_tokens.weight, before_embed)

    # 2. Qwen 3.8 27B (tie_word_embeddings=False, 块级 FP8 float8_e4m3fn + weight_scale_inv)
    cfg_27b = _make_qwen3_8_27b_mini_config()
    src_27b = Qwen3_8ForCausalLM(cfg_27b, enable_mtp=True).eval()
    _randomize_norm_weights(src_27b)
    with torch.no_grad():
        for mod in src_27b.modules():
            if isinstance(mod, Qwen3_8FP8Linear) and mod.weight_scale_inv is not None:
                fp8_w = (
                    torch.randn_like(mod.weight) * 16.0
                ).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                mod.weight = torch.nn.Parameter(fp8_w, requires_grad=False)
                mod.weight_scale_inv.copy_(
                    torch.rand_like(mod.weight_scale_inv) * 0.05 + 0.01
                )

    hf_27b_sd = {k: v.detach().clone() for k, v in src_27b.state_dict().items()}
    hf_27b_sd["model.visual.blocks.0.attn.proj.weight"] = torch.randn(4, 4)

    dst_27b = Qwen3_8ForCausalLM(cfg_27b, enable_mtp=True).eval()
    missing_27b, unexpected_27b = dst_27b.load_hf_state_dict(hf_27b_sd, strict=True)
    assert missing_27b == [] and unexpected_27b == []
    assert dst_27b.lm_head.weight is not dst_27b.embed_tokens.weight
    assert (
        dst_27b.layers[0].linear_attn.in_proj_qkv.weight.dtype == torch.float8_e4m3fn
    )
    assert (
        dst_27b.layers[0].linear_attn.in_proj_qkv.weight_scale_inv.dtype
        == torch.float32
    )

    src_27b_pool = Qwen3_8HybridCachePool(
        cfg_27b, max_reqs=2, max_total_tokens=16, max_snapshots=2, dtype=torch.float32
    )
    dst_27b_pool = Qwen3_8HybridCachePool(
        cfg_27b, max_reqs=2, max_total_tokens=16, max_snapshots=2, dtype=torch.float32
    )
    assert torch.equal(
        src_27b(input_ids, positions, src_27b_pool, batch),
        dst_27b(input_ids, positions, dst_27b_pool, batch),
    )

    # 3. 验证通过模拟 safetensors 多分片检查点目录（含纯视觉分片跳过）加载到 Scheduler/ModelRunner
    ckpt_dir = tmp_path / "qwen3_5_2b_ckpt"
    ckpt_dir.mkdir()
    shard_tensors: Dict[str, Dict[str, torch.Tensor]] = {
        "visual.safetensors": {
            "model.visual.blocks.0.attn.qkv.weight": torch.randn(4, 4)
        },
        "text-01.safetensors": {},
        "text-02.safetensors": {},
    }
    text_items = [
        (k, v)
        for k, v in hf_sd.items()
        if not k.startswith("model.visual.") and not k.startswith("visual.")
    ]
    mid = len(text_items) // 2
    for k, v in text_items[:mid]:
        shard_tensors["text-01.safetensors"][k] = v
    for k, v in text_items[mid:]:
        shard_tensors["text-02.safetensors"][k] = v

    weight_map: Dict[str, str] = {}
    for shard_name, tensors in shard_tensors.items():
        (ckpt_dir / shard_name).write_bytes(b"mock")
        for k in tensors:
            weight_map[k] = shard_name
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )

    loaded_shards: List[str] = []

    def _mock_load_file(file_path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
        name = Path(file_path).name
        loaded_shards.append(name)
        return shard_tensors[name]

    fake_st = types.ModuleType("safetensors")
    fake_st_torch = types.ModuleType("safetensors.torch")
    fake_st_torch.load_file = _mock_load_file  # type: ignore[attr-defined]
    fake_st.torch = fake_st_torch  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_torch)

    sched = Scheduler(
        config=cfg_2b,
        max_reqs=2,
        max_context_len=16,
        max_total_tokens=32,
        max_snapshots=2,
        chunked_prefill_size=8,
        device="cpu",
        enable_mtp=True,
        model_path=ckpt_dir,
    )
    assert "visual.safetensors" not in loaded_shards
    assert set(loaded_shards) == {"text-01.safetensors", "text-02.safetensors"}
    assert sched.model_runner.model.lm_head.weight is sched.model_runner.model.embed_tokens.weight
    runner_pool = Qwen3_8HybridCachePool(
        cfg_2b, max_reqs=2, max_total_tokens=16, max_snapshots=2, dtype=torch.float32
    )
    assert torch.equal(
        sched.model_runner.model(input_ids, positions, runner_pool, batch), src_logits
    )


def test_qwen3_5_2b_tp2_and_tp4_direct_hf_load_equivalence() -> None:
    """验证单份 Qwen 3.5 2B HF 状态字典直接切分加载到 TP=2 与 TP=4（含 KV 头复制与 num_v_per_k=1）的数值等价性。"""
    torch.manual_seed(2027)
    base_cfg = _make_qwen3_5_2b_mini_config()

    ref_model = Qwen3_8ForCausalLM(base_cfg, enable_mtp=True).eval()
    _randomize_norm_weights(ref_model)
    hf_sd = {
        k: v.detach().clone()
        for k, v in ref_model.state_dict().items()
        if k != "lm_head.weight"
    }
    hf_sd["model.visual.blocks.0.attn.qkv.weight"] = torch.randn(4, 4)

    input_ids = torch.randint(0, base_cfg.vocab_size, (8,))
    positions = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2])
    req_to_token = torch.full((4, 16), -1, dtype=torch.long)
    req_to_token[0, :5] = torch.tensor([1, 2, 3, 4, 5])
    req_to_token[1, :3] = torch.tensor([6, 7, 8])
    prefill_batch = ForwardBatch(
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1]),
        seq_lens=torch.tensor([5, 3]),
        prefix_lens=torch.tensor([0, 0]),
        extend_lens=[5, 3],
        out_cache_loc=torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]),
        req_to_token=req_to_token,
        is_prefill=True,
    )

    ref_pool = Qwen3_8HybridCachePool(
        base_cfg, max_reqs=4, max_total_tokens=32, max_snapshots=4, dtype=torch.float32
    )
    ref_prefill_logits = ref_model(input_ids, positions, ref_pool, prefill_batch)

    decode_ids = torch.argmax(ref_prefill_logits, dim=-1)
    decode_positions = torch.tensor([5, 3])
    req_to_token[0, 5] = 9
    req_to_token[1, 3] = 10
    decode_batch = ForwardBatch(
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1]),
        seq_lens=torch.tensor([6, 4]),
        prefix_lens=torch.tensor([5, 3]),
        extend_lens=[1, 1],
        out_cache_loc=torch.tensor([9, 10]),
        req_to_token=req_to_token,
        is_prefill=False,
    )
    ref_decode_logits = ref_model(decode_ids, decode_positions, ref_pool, decode_batch)

    for tp_size in (2, 4):
        tp_models: List[Qwen3_8ForCausalLM] = []
        tp_pools: List[Qwen3_8HybridCachePool] = []
        for rank in range(tp_size):
            r_cfg = replace(base_cfg, tp_size=tp_size, tp_rank=rank)
            m = Qwen3_8ForCausalLM(r_cfg, enable_mtp=True).eval()
            missing, unexpected = m.load_hf_state_dict(hf_sd, strict=True)
            assert missing == [] and unexpected == []
            assert m.lm_head.weight is m.embed_tokens.weight
            tp_models.append(m)
            tp_pools.append(
                Qwen3_8HybridCachePool(
                    r_cfg,
                    max_reqs=4,
                    max_total_tokens=32,
                    max_snapshots=4,
                    dtype=torch.float32,
                )
            )

        barrier = threading.Barrier(tp_size)
        shared_buffers: List[torch.Tensor] = [torch.empty(0)] * tp_size
        all_reduce_counts: List[int] = [0] * tp_size

        def make_all_reduce(r: int):
            def _ar(t: torch.Tensor) -> torch.Tensor:
                shared_buffers[r] = t
                all_reduce_counts[r] += 1
                barrier.wait()
                summed = sum(shared_buffers[1:], start=shared_buffers[0])
                barrier.wait()
                return summed

            return _ar

        for r in range(tp_size):
            tp_models[r].set_all_reduce_fn(make_all_reduce(r))

        prefill_outs: List[torch.Tensor] = [torch.empty(0)] * tp_size
        threads = [
            threading.Thread(
                target=lambda r=rank: prefill_outs.__setitem__(
                    r, tp_models[r](input_ids, positions, tp_pools[r], prefill_batch)
                )
            )
            for rank in range(tp_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert all_reduce_counts == [base_cfg.num_hidden_layers * 2] * tp_size
        assert torch.allclose(prefill_outs[0], ref_prefill_logits, atol=1e-5)

        decode_outs: List[torch.Tensor] = [torch.empty(0)] * tp_size
        threads = [
            threading.Thread(
                target=lambda r=rank: decode_outs.__setitem__(
                    r, tp_models[r](decode_ids, decode_positions, tp_pools[r], decode_batch)
                )
            )
            for rank in range(tp_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert torch.allclose(decode_outs[0], ref_decode_logits, atol=1e-5)
        combined_ssm = torch.cat([p.ssm_state for p in tp_pools], dim=2)
        assert torch.allclose(combined_ssm, ref_pool.ssm_state, atol=1e-5)


def test_dual_model_scheduler_end_to_end_qwen3_5_2b_and_qwen3_8_27b() -> None:
    """验证同一个推理引擎主体同时支持 Qwen 3.5 2B（含 Chunked Prefill / RadixCache / MTP）与 Qwen 3.8 27B。"""
    torch.manual_seed(777)
    cfg_2b = _make_qwen3_5_2b_mini_config()
    src_2b = Qwen3_8ForCausalLM(cfg_2b, enable_mtp=True).eval()
    _randomize_norm_weights(src_2b)
    shared_sd = {
        k: v.detach().clone()
        for k, v in src_2b.state_dict().items()
        if k != "lm_head.weight"
    }

    # 1. Qwen 3.5 2B 下验证 enable_mtp=False vs enable_mtp=True 及 RadixCache 前缀命中一致性
    results_by_mode: Dict[bool, Dict[str, List[int]]] = {}
    for use_mtp in (False, True):
        sched = Scheduler(
            config=cfg_2b,
            max_reqs=4,
            max_context_len=64,
            max_total_tokens=128,
            max_snapshots=8,
            chunked_prefill_size=4,
            device="cpu",
            enable_mtp=use_mtp,
            snapshot_interval=4,
        )
        sched.model_runner.model.load_hf_state_dict(shared_sd, strict=True)

        req_a = Request("A", "p", [10, 20, 30, 40, 50, 60], max_new_tokens=4)
        req_b = Request("B", "p", [10, 20, 30, 40, 71, 72, 73], max_new_tokens=4)
        sched.waiting_queue.append(req_a)
        while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
            sched.step()

        sched.waiting_queue.append(req_b)
        first_b_out = sched.step()
        assert first_b_out is not None and first_b_out.cached_prefix_lens == [4]
        while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
            sched.step()

        # 相同 Prompt 二次请求满命中校验
        req_a_cached = Request("A2", "p", [10, 20, 30, 40, 50, 60], max_new_tokens=4)
        sched.waiting_queue.append(req_a_cached)
        first_a2_out = sched.step()
        assert first_a2_out is not None and first_a2_out.cached_prefix_lens == [6]
        while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
            sched.step()
        assert req_a_cached.output_ids == req_a.output_ids

        results_by_mode[use_mtp] = {"A": req_a.output_ids, "B": req_b.output_ids}

    assert results_by_mode[False] == results_by_mode[True]

    # 2. 同一进程内并排运行 Qwen 3.5 2B 与 Qwen 3.8 27B 两个 Scheduler 实例
    cfg_27b = _make_qwen3_8_27b_mini_config()
    sched_2b = Scheduler(
        config=cfg_2b,
        max_reqs=4,
        max_context_len=32,
        max_total_tokens=64,
        max_snapshots=4,
        chunked_prefill_size=4,
        device="cpu",
        enable_mtp=True,
    )
    sched_27b = Scheduler(
        config=cfg_27b,
        max_reqs=4,
        max_context_len=32,
        max_total_tokens=64,
        max_snapshots=4,
        chunked_prefill_size=4,
        device="cpu",
        enable_mtp=True,
    )

    for label, sched in (("2B", sched_2b), ("27B", sched_27b)):
        r1 = Request(f"{label}-1", "p1", [1, 2, 3, 4, 5, 6], max_new_tokens=3)
        r2 = Request(f"{label}-2", "p2", [1, 2, 3, 4, 9, 10], max_new_tokens=3)
        sched.waiting_queue.extend([r1, r2])
        modes: List[str] = []
        while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
            out = sched.step()
            if out is not None:
                modes.append(out.batch_mode)
                assert all(err is None for err in out.errors)
        assert "MIXED" in modes or "DECODE" in modes
        assert r1.is_finished() and len(r1.output_ids) == 3
        assert r2.is_finished() and len(r2.output_ids) == 3


def test_qwen3_5_2b_real_safetensors_header_alignment() -> None:
    """使用 safetensors.safe_open 零内存核对本地真实 Qwen 3.5 2B 权重文件全部键名、形状与精度。"""
    model_dir = PROJECT_ROOT / "QWEN 3.5 2B"
    ckpt_file = model_dir / "model.safetensors-00001-of-00001.safetensors"
    if not ckpt_file.is_file():
        pytest.skip("本地未找到 QWEN 3.5 2B 真实 safetensors 权重文件")

    from safetensors import safe_open

    cfg = Qwen3_8Config.from_pretrained(model_dir)
    with safe_open(str(ckpt_file), framework="pt", device="cpu") as f:
        raw_keys = list(f.keys())
        raw_meta = {
            k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype())
            for k in raw_keys
        }

    assert len(raw_keys) == 632
    assert "lm_head.weight" not in raw_meta

    dtype_map = {"BF16": torch.bfloat16, "F32": torch.float32}

    for enable_mtp, expected_raw_count in ((False, 320), (True, 335)):
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                model = Qwen3_8ForCausalLM(cfg, enable_mtp=enable_mtp)
        finally:
            torch.set_default_dtype(prev_dtype)

        # 确认调用 .to(dtype=torch.bfloat16) 仍保持 A_log 与 linear_attn.norm.weight 为 float32
        model = model.to(dtype=torch.bfloat16)
        sd = model.state_dict()
        expected_shapes = {k: tuple(v.shape) for k, v in sd.items()}
        expected_dtypes = {k: v.dtype for k, v in sd.items()}

        norm_shapes: Dict[str, tuple] = {}
        norm_dtypes: Dict[str, torch.dtype] = {}
        matched_raw = 0
        for raw_k, (shp, dt_str) in raw_meta.items():
            nk = normalize_hf_key(raw_k, enable_mtp=enable_mtp)
            if nk is None:
                continue
            matched_raw += 1
            norm_shapes[nk] = shp
            norm_dtypes[nk] = dtype_map[dt_str]

        assert matched_raw == expected_raw_count
        if cfg.tie_word_embeddings and "model.language_model.embed_tokens.weight" in norm_shapes:
            norm_shapes["lm_head.weight"] = norm_shapes[
                "model.language_model.embed_tokens.weight"
            ]
            norm_dtypes["lm_head.weight"] = norm_dtypes[
                "model.language_model.embed_tokens.weight"
            ]

        assert set(norm_shapes.keys()) == set(expected_shapes.keys())
        for k in expected_shapes:
            assert expected_shapes[k] == norm_shapes[k], (
                f"{k} 形状不匹配: {expected_shapes[k]} vs {norm_shapes[k]}"
            )
            assert expected_dtypes[k] == norm_dtypes[k], (
                f"{k} 精度不匹配: {expected_dtypes[k]} vs {norm_dtypes[k]}"
            )

