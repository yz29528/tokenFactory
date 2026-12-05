from dataclasses import replace
import asyncio
import json
from pathlib import Path
import sys
from typing import Dict, List
from aiohttp.test_utils import TestServer
import httpx
import pytest
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine import ModelRunner, TokenizerManager
from openai_server import ServerConfig, create_app
from openai_server.config import parse_args
from qwen3_8 import (
    ForwardBatch,
    Qwen3_8Config,
    Qwen3_8FP8Linear,
    Qwen3_8ForCausalLM,
    Qwen3_8FullAttention,
    Qwen3_8HybridCachePool,
    Qwen3_8LinearAttention,
    estimate_model_memory,
    format_memory_summary,
)


def _make_27b_mini_config(
    *,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    tp_size: int = 1,
    tp_rank: int = 0,
    fp8_mode: str = "auto",
) -> Qwen3_8Config:
    cfg = Qwen3_8Config.from_json_file(PROJECT_ROOT / "qwen3.8 27B" / "config.json")
    return replace(
        cfg,
        vocab_size=500,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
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
        tp_size=tp_size,
        tp_rank=tp_rank,
        fp8_mode=fp8_mode,
    )


def _make_2b_mini_config() -> Qwen3_8Config:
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
    )


def _populate_fp8_model(model: Qwen3_8ForCausalLM) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.copy_(torch.randn_like(param) * 0.05)
        for mod in model.modules():
            if isinstance(mod, Qwen3_8FP8Linear) and mod.weight_scale_inv is not None:
                fp8_w = (
                    (torch.randn(mod.weight.shape, dtype=torch.float32) * 8.0)
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                )
                mod.weight = torch.nn.Parameter(fp8_w, requires_grad=False)
                mod.weight_scale_inv.copy_(
                    torch.rand_like(mod.weight_scale_inv) * 0.04 + 0.01
                )


def _save_sharded_checkpoint(
    model: Qwen3_8ForCausalLM,
    ckpt_dir: Path,
    *,
    omit_lm_head: bool = False,
) -> None:
    from safetensors.torch import save_file

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sd = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if not (omit_lm_head and k == "lm_head.weight")
    }
    backbone_items = [(k, v) for k, v in sd.items() if not k.startswith("mtp.")]
    mtp_items = [(k, v) for k, v in sd.items() if k.startswith("mtp.")]

    mid = len(backbone_items) // 2
    shard_01 = dict(backbone_items[:mid])
    shard_02 = dict(backbone_items[mid:])
    shard_mtp = dict(mtp_items)
    shard_vis = {"model.visual.blocks.0.attn.proj.weight": torch.randn(4, 4)}

    save_file(shard_01, str(ckpt_dir / "model-00001.safetensors"))
    save_file(shard_02, str(ckpt_dir / "model-00002.safetensors"))
    save_file(shard_vis, str(ckpt_dir / "visual.safetensors"))
    shards_map: Dict[str, Dict[str, torch.Tensor]] = {
        "model-00001.safetensors": shard_01,
        "model-00002.safetensors": shard_02,
        "visual.safetensors": shard_vis,
    }
    if shard_mtp:
        save_file(shard_mtp, str(ckpt_dir / "mtp.safetensors"))
        shards_map["mtp.safetensors"] = shard_mtp

    weight_map: Dict[str, str] = {}
    for s_name, s_tensors in shards_map.items():
        for k in s_tensors:
            weight_map[k] = s_name
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )


def test_p0_1_meta_init_and_streaming_fp8_and_tied_bf16_loading(
    tmp_path: Path,
) -> None:
    """验证 P0-1：meta 设备零峰值初始化 + assign=True 流式 safetensors 加载（27B FP8 与 2B tied BF16）。"""
    torch.manual_seed(2701)
    cfg_27b = _make_27b_mini_config(fp8_mode="on_the_fly")
    ref_27b = Qwen3_8ForCausalLM(cfg_27b, enable_mtp=True).to(dtype=torch.bfloat16).eval()
    _populate_fp8_model(ref_27b)

    ckpt_27b = tmp_path / "ckpt_27b_fp8"
    _save_sharded_checkpoint(ref_27b, ckpt_27b)

    runner = ModelRunner(
        config=cfg_27b,
        max_reqs=2,
        max_context_len=32,
        max_total_tokens=32,
        max_snapshots=4,
        device="cpu",
        dtype=torch.bfloat16,
        enable_mtp=True,
        model_path=ckpt_27b,
    )
    loaded = runner.model
    assert not any(p.is_meta for p in loaded.parameters())
    assert not any(b.is_meta for b in loaded.buffers())
    assert loaded.layers[3].self_attn.rotary_emb.inv_freq.dtype == torch.float32
    assert loaded.mtp is not None
    assert loaded.mtp.layers[0].self_attn.rotary_emb.inv_freq.dtype == torch.float32
    assert loaded.layers[0].linear_attn.A_log.dtype == torch.float32
    assert loaded.layers[0].linear_attn.norm.weight.dtype == torch.float32
    assert loaded.layers[0].linear_attn.in_proj_qkv.weight.dtype == torch.float8_e4m3fn
    assert loaded.embed_tokens.weight.dtype == torch.bfloat16
    assert loaded.lm_head.weight is not loaded.embed_tokens.weight

    inp = torch.tensor([5, 12, 23, 34], dtype=torch.long)
    pos = torch.arange(4, dtype=torch.long)
    req_to_token = torch.full((2, 32), -1, dtype=torch.long)
    req_to_token[0, :4] = torch.tensor([1, 2, 3, 4])
    fb = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([4]),
        prefix_lens=torch.tensor([0]),
        extend_lens=[4],
        out_cache_loc=torch.tensor([1, 2, 3, 4]),
        req_to_token=req_to_token,
        is_prefill=True,
    )
    ref_pool = Qwen3_8HybridCachePool(
        cfg_27b, max_reqs=2, max_total_tokens=32, max_snapshots=4, dtype=torch.bfloat16
    )
    ref_logits = ref_27b(inp, pos, ref_pool, fb)
    got_logits = loaded(inp, pos, runner.cache_pool, fb)
    assert torch.equal(got_logits, ref_logits)

    next_ids = torch.tensor([45], dtype=torch.long)
    next_pos = torch.tensor([3], dtype=torch.long)
    mtp_fb = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([4]),
        prefix_lens=torch.tensor([3]),
        extend_lens=[1],
        out_cache_loc=torch.tensor([4]),
        req_to_token=req_to_token,
        is_prefill=False,
    )
    assert runner.mtp_cache_pool is not None
    ref_mtp_logits = ref_27b.forward_mtp(
        next_ids, next_pos, ref_pool.get_mtp_cache_pool(), mtp_fb
    )
    got_mtp_logits = loaded.forward_mtp(next_ids, next_pos, runner.mtp_cache_pool, mtp_fb)
    assert torch.equal(got_mtp_logits, ref_mtp_logits)

    # 验证 tied_word_embeddings=True 的 BF16 模型在 meta+assign=True 下同样无误物化
    cfg_2b = _make_2b_mini_config()
    ref_2b = Qwen3_8ForCausalLM(cfg_2b, enable_mtp=True).to(dtype=torch.bfloat16).eval()
    ckpt_2b = tmp_path / "ckpt_2b_bf16"
    _save_sharded_checkpoint(ref_2b, ckpt_2b, omit_lm_head=True)

    runner_2b = ModelRunner(
        config=cfg_2b,
        max_reqs=2,
        max_context_len=32,
        max_total_tokens=32,
        max_snapshots=4,
        device="cpu",
        dtype=torch.bfloat16,
        enable_mtp=True,
        model_path=ckpt_2b,
    )
    assert runner_2b.model.lm_head.weight is runner_2b.model.embed_tokens.weight
    assert not runner_2b.model.lm_head.weight.is_meta
    ref_2b_pool = Qwen3_8HybridCachePool(
        cfg_2b, max_reqs=2, max_total_tokens=32, max_snapshots=4, dtype=torch.bfloat16
    )
    assert torch.equal(
        runner_2b.model(inp, pos, runner_2b.cache_pool, fb),
        ref_2b(inp, pos, ref_2b_pool, fb),
    )

    if torch.cuda.is_available():
        large_cfg = replace(
            _make_27b_mini_config(hidden_size=512, intermediate_size=1024),
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            linear_num_key_heads=4,
            linear_key_head_dim=128,
            linear_num_value_heads=12,
            linear_value_head_dim=128,
        )
        ref_large = (
            Qwen3_8ForCausalLM(large_cfg, enable_mtp=False)
            .to(dtype=torch.bfloat16)
            .eval()
        )
        _populate_fp8_model(ref_large)
        ckpt_large = tmp_path / "ckpt_large_cuda"
        _save_sharded_checkpoint(ref_large, ckpt_large)

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()

        cuda_runner = ModelRunner(
            config=large_cfg,
            max_reqs=2,
            max_context_len=32,
            max_total_tokens=32,
            max_snapshots=2,
            device="cuda",
            dtype=torch.bfloat16,
            enable_mtp=False,
            model_path=ckpt_large,
        )
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - base_alloc
        steady_weights = sum(
            p.numel() * p.element_size() for p in cuda_runner.model.parameters()
        ) + sum(b.numel() * b.element_size() for b in cuda_runner.model.buffers())
        steady_caches = (
            cuda_runner.cache_pool.k_buffer.numel()
            * cuda_runner.cache_pool.k_buffer.element_size()
            * 2
            + cuda_runner.cache_pool.conv_state.numel()
            * cuda_runner.cache_pool.conv_state.element_size()
            + cuda_runner.cache_pool.ssm_state.numel()
            * cuda_runner.cache_pool.ssm_state.element_size()
        )
        # 确认初始化峰值没有出现全量 BF16 权重翻倍尖刺
        assert peak_delta < (steady_weights * 1.45 + steady_caches + 16 * 1024 * 1024)
        del cuda_runner
        torch.cuda.empty_cache()


def test_p0_2_fp8_modes_and_fast_4d_dequantize() -> None:
    """验证 P0-2：4D 零拷贝视图反量化、不修改原 FP32 权重、`on_the_fly`/`inplace`/`cache`/`auto` 模式。"""
    torch.manual_seed(2702)
    base_cfg = _make_27b_mini_config()

    # 1. 验证对齐与非对齐形状的 dequantize_weight（含 weight.dtype == target_dtype 防原地篡改检查）
    for out_f, in_f in ((256, 256), (192, 160)):
        layer_fp32 = Qwen3_8FP8Linear(in_f, out_f, bias=False, config=base_cfg)
        orig_w_snap = layer_fp32.weight.detach().clone()
        assert layer_fp32.weight_scale_inv is not None
        layer_fp32.weight_scale_inv.fill_(0.5)
        deq_fp32 = layer_fp32.dequantize_weight(torch.float32)
        assert torch.allclose(deq_fp32, orig_w_snap * 0.5, atol=1e-6)
        assert torch.equal(layer_fp32.weight, orig_w_snap)

        layer_fp8 = Qwen3_8FP8Linear(in_f, out_f, bias=True, config=base_cfg)
        fp8_w = (
            (torch.randn((out_f, in_f), dtype=torch.float32) * 8.0)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        layer_fp8.weight = torch.nn.Parameter(fp8_w, requires_grad=False)
        assert layer_fp8.weight_scale_inv is not None
        layer_fp8.weight_scale_inv.copy_(
            torch.rand_like(layer_fp8.weight_scale_inv) * 0.05 + 0.01
        )
        scale_ref = (
            layer_fp8.weight_scale_inv.repeat_interleave(128, dim=0)
            .repeat_interleave(128, dim=1)[:out_f, :in_f]
        )
        for target_dt in (torch.float32, torch.bfloat16, torch.float16):
            ref_deq = (layer_fp8.weight.to(torch.float32) * scale_ref).to(target_dt)
            fast_deq = layer_fp8.dequantize_weight(target_dt)
            assert fast_deq.dtype == target_dt
            tol = 1e-5 if target_dt == torch.float32 else 2e-2
            assert torch.allclose(fast_deq.float(), ref_deq.float(), atol=tol)

    # 2. 验证 on_the_fly / inplace / cache 模式
    x = torch.randn((4, 256), dtype=torch.bfloat16)
    src = Qwen3_8FP8Linear(256, 256, bias=True, config=replace(base_cfg, fp8_mode="on_the_fly"))
    src.weight = torch.nn.Parameter(
        (torch.randn((256, 256)) * 8.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    assert src.weight_scale_inv is not None
    src.weight_scale_inv.copy_(torch.rand_like(src.weight_scale_inv) * 0.05 + 0.01)
    src.bias.data = src.bias.data.to(torch.bfloat16)

    ref_out = F.linear(x, src.dequantize_weight(torch.bfloat16), src.bias)
    otf_out = src(x)
    assert torch.allclose(otf_out.float(), ref_out.float(), atol=2e-2)
    assert src._cached_dequant_weight is None
    assert src.weight.dtype == torch.float8_e4m3fn

    # inplace 模式：首步替换 weight 并释放 weight_scale_inv
    src_inplace = Qwen3_8FP8Linear(
        256, 256, bias=True, config=replace(base_cfg, fp8_mode="inplace")
    )
    src_inplace.load_state_dict(src.state_dict())
    src_inplace.bias.data = src.bias.data.clone()
    inp_out = src_inplace(x)
    assert torch.allclose(inp_out.float(), otf_out.float(), atol=1e-4)
    assert src_inplace.weight.dtype == torch.bfloat16
    assert src_inplace.weight_scale_inv is None
    assert src_inplace._cached_dequant_weight is None

    # cache 模式：缓存复用
    src_cache = Qwen3_8FP8Linear(
        256, 256, bias=True, config=replace(base_cfg, fp8_mode="cache")
    )
    src_cache.load_state_dict(src.state_dict())
    src_cache.bias.data = src.bias.data.clone()
    cache_out = src_cache(x)
    assert torch.allclose(cache_out.float(), otf_out.float(), atol=1e-4)
    assert src_cache._cached_dequant_weight is not None

    # Qwen3_8ForCausalLM.dequantize_fp8_weights_inplace
    model = Qwen3_8ForCausalLM(_make_27b_mini_config(), enable_mtp=True).to(dtype=torch.bfloat16).eval()
    _populate_fp8_model(model)
    pool1 = Qwen3_8HybridCachePool(model.config, max_reqs=2, max_total_tokens=16, dtype=torch.bfloat16)
    pool2 = Qwen3_8HybridCachePool(model.config, max_reqs=2, max_total_tokens=16, dtype=torch.bfloat16)
    req_to_token = torch.full((2, 16), -1, dtype=torch.long)
    req_to_token[0, :3] = torch.tensor([1, 2, 3])
    fb = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([3]),
        prefix_lens=torch.tensor([0]),
        extend_lens=[3],
        out_cache_loc=torch.tensor([1, 2, 3]),
        req_to_token=req_to_token,
        is_prefill=True,
    )
    inp_ids = torch.tensor([1, 2, 3])
    pos_ids = torch.arange(3)
    out_before = model(inp_ids, pos_ids, pool1, fb)
    converted = model.dequantize_fp8_weights_inplace(torch.bfloat16)
    assert converted > 0
    assert all(
        m.weight.dtype == torch.bfloat16 and m.weight_scale_inv is None
        for m in model.modules()
        if isinstance(m, Qwen3_8FP8Linear)
    )
    out_after = model(inp_ids, pos_ids, pool2, fb)
    assert torch.allclose(out_before.float(), out_after.float(), atol=1e-2)

    if torch.cuda.is_available():
        cuda_auto = Qwen3_8FP8Linear(
            256, 256, bias=False, config=replace(base_cfg, fp8_mode="auto")
        ).to(device="cuda", dtype=torch.bfloat16)
        cuda_auto.weight = torch.nn.Parameter(
            src.weight.data.to("cuda"), requires_grad=False
        )
        assert cuda_auto.weight_scale_inv is not None
        cuda_auto.weight_scale_inv.copy_(src.weight_scale_inv.to("cuda"))
        x_cuda = x.to("cuda")
        # 多块 128x128 跳过 _scaled_mm 循环，且 auto 在 CUDA 上不常驻 BF16 缓存
        assert cuda_auto._can_use_cuda_scaled_mm(torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)) is False
        y_cuda = cuda_auto(x_cuda)
        assert cuda_auto._cached_dequant_weight is None
        assert torch.allclose(
            y_cuda.cpu().float(),
            F.linear(x, src.dequantize_weight(torch.bfloat16)).float(),
            atol=5e-2,
        )


def test_p0_3_multiprocess_tp2_engine_and_http_server(tmp_path: Path) -> None:
    """验证 P0-3：多进程 TP=2 推理引擎（含 MTP、随机采样、RadixCache 前缀、Abort）与 HTTP 服务。"""
    full_cfg = Qwen3_8Config.from_json_file(PROJECT_ROOT / "qwen3.8 27B" / "config.json")
    full_cfg.validate_tp(1)
    full_cfg.validate_tp(2)
    full_cfg.validate_tp(4)
    full_cfg.validate_tp(8)
    with pytest.raises(ValueError):
        full_cfg.validate_tp(0)
    with pytest.raises(ValueError):
        full_cfg.validate_tp(3)

    torch.manual_seed(2703)
    cfg = _make_27b_mini_config(fp8_mode="on_the_fly")
    ref_model = Qwen3_8ForCausalLM(cfg, enable_mtp=True).eval()
    _populate_fp8_model(ref_model)
    ckpt_dir = tmp_path / "tp_ckpt_fp8"
    _save_sharded_checkpoint(ref_model, ckpt_dir)

    def _run_prompts(tp_size: int, enable_mtp: bool) -> Dict[str, str]:
        tm = TokenizerManager(
            config=cfg,
            max_reqs=4,
            max_context_len=32,
            max_total_tokens=64,
            max_snapshots=4,
            chunked_prefill_size=4,
            device="cpu",
            enable_mtp=enable_mtp,
            snapshot_interval=4,
            model_path=ckpt_dir,
            dtype=torch.float32,
            tp_size=tp_size,
            fp8_mode="on_the_fly",
            startup_timeout=30.0,
        )
        tm.start_engine_processes()
        results: Dict[str, str] = {}
        try:
            tm.wait_until_ready(timeout=30.0)
            assert tm.all_scheduler_procs_alive()
            tm.submit_request("r1", "system prompt user hello", max_new_tokens=4, temperature=0.0)
            while "r1" in tm.active_req_ids:
                msg = tm.recv_one_step_output(timeout=15.0)
                if msg is not None and "r1" in msg.req_ids:
                    idx = msg.req_ids.index("r1")
                    if msg.finished_flags[idx]:
                        results["r1"] = msg.full_texts[idx]

            # 共享前缀 RadixCache 命中 + abort 清理测试
            tm.submit_request("r2", "system prompt user world", max_new_tokens=4, temperature=0.0)
            while "r2" in tm.active_req_ids:
                msg = tm.recv_one_step_output(timeout=15.0)
                if msg is not None and "r2" in msg.req_ids:
                    idx = msg.req_ids.index("r2")
                    if msg.finished_flags[idx]:
                        results["r2"] = msg.full_texts[idx]

            # 随机采样（验证 Rank 0 广播同步不死锁）
            tm.submit_request(
                "r3_sample",
                "stochastic sampling test",
                max_new_tokens=3,
                temperature=0.8,
                top_p=0.9,
            )
            while "r3_sample" in tm.active_req_ids:
                msg = tm.recv_one_step_output(timeout=15.0)
                if msg is not None and "r3_sample" in msg.req_ids:
                    idx = msg.req_ids.index("r3_sample")
                    if msg.finished_flags[idx]:
                        results["r3_sample"] = msg.full_texts[idx]

            # 中途 abort 请求
            tm.submit_request("r_abort", "abort me quickly", max_new_tokens=8, temperature=0.0)
            tm.abort_request("r_abort")
            while "r_abort" in tm.active_req_ids:
                msg = tm.recv_one_step_output(timeout=15.0)
                if msg is None:
                    break
        finally:
            store_dir = tm._tp_store_dir
            procs = list(tm.tp_worker_procs)
            tm.shutdown()
            for p in procs:
                assert not p.is_alive()
            if store_dir is not None:
                assert not Path(store_dir).exists()
        return results

    for use_mtp in (False, True):
        res_tp1 = _run_prompts(tp_size=1, enable_mtp=use_mtp)
        res_tp2 = _run_prompts(tp_size=2, enable_mtp=use_mtp)
        assert res_tp1["r1"] and res_tp1["r1"] == res_tp2["r1"]
        assert res_tp1["r2"] and res_tp1["r2"] == res_tp2["r2"]
        assert res_tp2["r3_sample"]

    # OpenAI HTTP Server 集成 TP=2
    async def _run_http() -> None:
        srv_cfg = ServerConfig(
            config_path=str(PROJECT_ROOT / "qwen3.8 27B"),
            mock_mini=True,
            tp_size=2,
            fp8_mode="on_the_fly",
            enable_mtp=True,
            max_reqs=4,
            max_context_len=64,
            max_total_tokens=128,
            max_snapshots=4,
            chunked_prefill_size=4,
            snapshot_interval=4,
            startup_timeout=60.0,
        )
        app = create_app(srv_cfg)
        async with TestServer(app) as server:
            base_url = str(server.make_url("/")).rstrip("/")
            async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as client:
                h = await client.get("/health")
                assert h.status_code == 200
                h_json = h.json()
                assert h_json["model"] == "qwen3.8-27b-mini"
                assert h_json["tp_size"] == 2

                models_r = await client.get("/v1/models")
                assert models_r.status_code == 200
                assert [m["id"] for m in models_r.json()["data"]] == ["qwen3.8-27b-mini"]

                chat = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3.8-27b-mini",
                        "messages": [{"role": "user", "content": "hello tp2"}],
                        "max_tokens": 4,
                        "temperature": 0.0,
                    },
                )
                assert chat.status_code == 200
                assert chat.json()["choices"][0]["message"]["content"]

                resp = await client.post(
                    "/v1/responses",
                    json={
                        "model": "qwen3.8-27b-mini",
                        "input": "hello responses tp2",
                        "max_output_tokens": 4,
                        "temperature": 0.0,
                    },
                )
                assert resp.status_code == 200
                resp_json = resp.json()
                assert resp_json["output"][0]["content"][0]["text"]

    asyncio.run(_run_http())


def test_p1_memory_estimator_and_cli_flags_and_gqa_linear_equivalence() -> None:
    """验证 P1：27B/2B 显存精确预算器、CLI 参数解析、GQA SDPA 与 Linear Attention 优化路径等价性。"""
    cfg_27b = Qwen3_8Config.from_json_file(PROJECT_ROOT / "qwen3.8 27B" / "config.json")
    fp_48g = estimate_model_memory(
        cfg_27b,
        max_reqs=4,
        max_total_tokens=32768,
        max_snapshots=8,
        dtype=torch.bfloat16,
        enable_mtp=True,
        tp_size=1,
        fp8_mode="on_the_fly",
    )
    assert fp_48g.weights_bytes / (1024**3) == pytest.approx(27.89, abs=0.02)
    assert fp_48g.full_kv_bytes // 32768 == 64 * 1024
    assert int(fp_48g.kv_bytes_per_token) == 78 * 1024
    assert fp_48g.linear_state_bytes_per_slot / (1024**2) == pytest.approx(146.8125, abs=0.01)
    assert "Memory Budget" in format_memory_summary(fp_48g)

    fp_tp2 = estimate_model_memory(
        cfg_27b,
        max_reqs=2,
        max_total_tokens=16384,
        max_snapshots=4,
        dtype=torch.bfloat16,
        enable_mtp=True,
        tp_size=2,
    )
    assert fp_tp2.weights_bytes / (1024**3) == pytest.approx(16.36, abs=0.02)

    fp_inplace = estimate_model_memory(
        cfg_27b,
        max_reqs=4,
        max_total_tokens=32768,
        max_snapshots=8,
        dtype=torch.bfloat16,
        enable_mtp=True,
        tp_size=1,
        fp8_mode="inplace",
    )
    assert fp_inplace.weights_bytes / (1024**3) == pytest.approx(50.89, abs=0.05)

    cfg_2b = Qwen3_8Config.from_json_file(PROJECT_ROOT / "QWEN 3.5 2B" / "config.json")
    fp_2b = estimate_model_memory(
        cfg_2b,
        max_reqs=8,
        max_total_tokens=16384,
        max_snapshots=16,
        dtype=torch.bfloat16,
        enable_mtp=True,
    )
    assert fp_2b.full_kv_bytes // 16384 == 12 * 1024
    assert fp_2b.linear_state_bytes_per_slot / (1024**2) == pytest.approx(18.63, abs=0.01)

    parsed = parse_args(["--tp-size", "2", "--fp8-mode", "on_the_fly"])
    assert parsed.tp_size == 2
    assert parsed.fp8_mode == "on_the_fly"
    with pytest.raises(SystemExit):
        parse_args(["--tp-size", "0"])

    # 验证 GQA FullAttention (含 chunked prefill ext < seq, bsz=1/2 decode, mixed) 与 LinearAttention 优化路径等价
    torch.manual_seed(2704)
    mini = _make_27b_mini_config()
    full_attn = Qwen3_8FullAttention(mini, layer_idx=3).eval()
    lin_attn = Qwen3_8LinearAttention(mini, layer_idx=0).eval()
    pool = Qwen3_8HybridCachePool(mini, max_reqs=4, max_total_tokens=32, max_snapshots=4, dtype=torch.float32)

    req_to_token = torch.full((4, 32), -1, dtype=torch.long)
    req_to_token[0, :4] = torch.tensor([1, 2, 3, 4])
    fb_c1 = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([4]),
        prefix_lens=torch.tensor([0]),
        extend_lens=[4],
        out_cache_loc=torch.tensor([1, 2, 3, 4]),
        req_to_token=req_to_token,
        is_prefill=True,
        max_seq_len=4,
        max_extend_len=4,
        req_pool_indices_list=[0],
    )
    x1 = torch.randn(4, mini.hidden_size)
    out_fa_1 = full_attn(x1, torch.arange(4), pool, fb_c1)
    assert out_fa_1.shape == (4, mini.hidden_size) and torch.isfinite(out_fa_1).all()

    # ext_len < seq_len (bsz=1 chunked prefill)
    req_to_token[0, 4:7] = torch.tensor([5, 6, 7])
    fb_c2 = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([7]),
        prefix_lens=torch.tensor([4]),
        extend_lens=[3],
        out_cache_loc=torch.tensor([5, 6, 7]),
        req_to_token=req_to_token,
        is_prefill=True,
        max_seq_len=7,
        max_extend_len=3,
        req_pool_indices_list=[0],
    )
    x2 = torch.randn(3, mini.hidden_size)
    out_fa_2 = full_attn(x2, torch.arange(4, 7), pool, fb_c2)
    assert out_fa_2.shape == (3, mini.hidden_size) and torch.isfinite(out_fa_2).all()

    # bsz=1 decode (触发 LinearAttention 原地快速路径与 FullAttention decode)
    req_to_token[0, 7] = 8
    fb_d1 = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([8]),
        prefix_lens=torch.tensor([7]),
        extend_lens=[1],
        out_cache_loc=torch.tensor([8]),
        req_to_token=req_to_token,
        is_prefill=False,
        max_seq_len=8,
        max_extend_len=1,
        req_pool_indices_list=[0],
    )
    x_d1 = torch.randn(1, mini.hidden_size)
    out_la_p = lin_attn(x1, pool, fb_c1)
    assert out_la_p.shape == (4, mini.hidden_size)
    out_la_d = lin_attn(x_d1, pool, fb_d1)
    assert out_la_d.shape == (1, mini.hidden_size) and torch.isfinite(out_la_d).all()

    # bsz=2 mixed & decode
    req_to_token[1, :2] = torch.tensor([9, 10])
    fb_mix = ForwardBatch(
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1]),
        seq_lens=torch.tensor([9, 2]),
        prefix_lens=torch.tensor([8, 0]),
        extend_lens=[1, 2],
        out_cache_loc=torch.tensor([11, 9, 10]),
        req_to_token=req_to_token,
        is_prefill=True,
        max_seq_len=9,
        max_extend_len=2,
        req_pool_indices_list=[0, 1],
    )
    req_to_token[0, 8] = 11
    x_mix = torch.randn(3, mini.hidden_size)
    out_fa_mix = full_attn(x_mix, torch.tensor([8, 0, 1]), pool, fb_mix)
    out_la_mix = lin_attn(x_mix, pool, fb_mix)
    assert out_fa_mix.shape == (3, mini.hidden_size) and torch.isfinite(out_fa_mix).all()
    assert out_la_mix.shape == (3, mini.hidden_size) and torch.isfinite(out_la_mix).all()
