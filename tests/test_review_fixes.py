from dataclasses import replace
import multiprocessing as mp
from pathlib import Path
import queue
import sys
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.detokenizer_manager import DetokenizerManager
from engine.ipc_messages import BatchTokenIDOut, ShutdownSignal, TokenizedReqInput
from engine.request import Request
from engine.scheduler import Scheduler
from engine.tokenizer_manager import TokenizerManager
from qwen3_8 import (
    ForwardBatch,
    Qwen3_8Config,
    Qwen3_8ForCausalLM,
    Qwen3_8FullAttention,
    Qwen3_8HybridCachePool,
    Qwen3_8LinearAttention,
    Qwen3_8RMSNorm,
)


def _make_mini_config() -> Qwen3_8Config:
    config_path = PROJECT_ROOT / "qwen3.8 27B" / "config.json"
    full_cfg = Qwen3_8Config.from_json_file(config_path)
    return replace(
        full_cfg,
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
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_num_value_heads=6,
        linear_value_head_dim=16,
        tp_size=1,
        tp_rank=0,
    )


def _hf_rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """HF Qwen3Next/Qwen3.5 RMSNorm 参考实现：x_normed * (1.0 + weight)。"""
    orig_dtype = x.dtype
    x_fp32 = x.float()
    x_normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps)
    return (x_normed * (1.0 + weight.float())).to(orig_dtype)


def _hf_full_attn_ref(
    layer: Qwen3_8FullAttention,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    k_hist: list[torch.Tensor],
    v_hist: list[torch.Tensor],
) -> torch.Tensor:
    """独立纯 PyTorch HF Qwen3_5Attention / Qwen3NextAttention 参考实现（sigmoid 门控 + 1+w RMSNorm）。"""
    num_tokens = hidden_states.shape[0]
    qg = F.linear(hidden_states, layer.q_proj.dequantize_weight(hidden_states.dtype)).view(
        num_tokens, layer.num_heads, layer.head_dim * 2
    )
    q, gate = qg.chunk(2, dim=-1)
    gate = gate.reshape(num_tokens, layer.num_heads * layer.head_dim)
    k = F.linear(hidden_states, layer.k_proj.dequantize_weight(hidden_states.dtype)).view(
        num_tokens, layer.num_kv_heads, layer.head_dim
    )
    v = F.linear(hidden_states, layer.v_proj.dequantize_weight(hidden_states.dtype)).view(
        num_tokens, layer.num_kv_heads, layer.head_dim
    )

    q = _hf_rmsnorm_ref(q, layer.q_norm.weight, layer.q_norm.eps)
    k = _hf_rmsnorm_ref(k, layer.k_norm.weight, layer.k_norm.eps)
    q, k = layer.rotary_emb(q, k, positions)

    k_hist.append(k)
    v_hist.append(v)
    k_all = torch.cat(k_hist, dim=0)
    v_all = torch.cat(v_hist, dim=0)
    total_len = k_all.shape[0]

    k_rep = torch.repeat_interleave(k_all, layer.num_queries_per_kv, dim=1)
    v_rep = torch.repeat_interleave(v_all, layer.num_queries_per_kv, dim=1)

    q_sdpa = q.transpose(0, 1).unsqueeze(0)
    k_sdpa = k_rep.transpose(0, 1).unsqueeze(0)
    v_sdpa = v_rep.transpose(0, 1).unsqueeze(0)

    q_pos = torch.arange(total_len - num_tokens, total_len).unsqueeze(1)
    k_pos = torch.arange(total_len).unsqueeze(0)
    attn_mask = torch.zeros((num_tokens, total_len), dtype=q.dtype).masked_fill(
        ~(q_pos >= k_pos), float("-inf")
    )
    out = F.scaled_dot_product_attention(
        q_sdpa, k_sdpa, v_sdpa, attn_mask=attn_mask, scale=layer.scaling
    )
    out = out.squeeze(0).transpose(0, 1).reshape(num_tokens, -1)
    out = out * torch.sigmoid(gate)
    return F.linear(out, layer.o_proj.dequantize_weight(out.dtype))


def _hf_gated_deltanet_ref(
    layer: Qwen3_8LinearAttention,
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
) -> torch.Tensor:
    """独立逐 Token 递推的 HF Qwen3_5GatedDeltaNet / Qwen3NextGatedDeltaNet 参考实现。"""
    qkv = F.linear(
        hidden_states, layer.in_proj_qkv.dequantize_weight(hidden_states.dtype)
    )
    z = F.linear(hidden_states, layer.in_proj_z.dequantize_weight(hidden_states.dtype))
    b = F.linear(hidden_states, layer.in_proj_b.weight)
    a = F.linear(hidden_states, layer.in_proj_a.weight)

    outputs = []
    for t in range(hidden_states.shape[0]):
        padded = torch.cat([conv_state, qkv[t : t + 1].transpose(0, 1)], dim=-1)
        conv_state.copy_(padded[:, -(layer.conv_kernel_size - 1) :])
        conv_out = F.silu(
            F.conv1d(padded.unsqueeze(0), layer.conv1d.weight, groups=layer.conv_dim).squeeze(0).squeeze(-1)
        )
        q_t, k_t, v_t = conv_out.split([layer.key_dim, layer.key_dim, layer.value_dim], dim=-1)
        q_t = F.normalize(q_t.view(layer.num_k_heads, layer.head_k_dim).float(), p=2.0, dim=-1) * (
            layer.head_k_dim**-0.5
        )
        k_t = F.normalize(k_t.view(layer.num_k_heads, layer.head_k_dim).float(), p=2.0, dim=-1)
        v_t = v_t.view(layer.num_v_heads, layer.head_v_dim).float()

        q_exp = torch.repeat_interleave(q_t, layer.num_v_per_k, dim=0)
        k_exp = torch.repeat_interleave(k_t, layer.num_v_per_k, dim=0)

        g_t = -torch.exp(layer.A_log.float()) * F.softplus(a[t].float() + layer.dt_bias.float())
        beta_t = torch.sigmoid(b[t].float())

        ssm_state.mul_(torch.exp(g_t).view(-1, 1, 1))
        v_pred = torch.einsum("hkd,hk->hd", ssm_state, k_exp)
        delta = beta_t.unsqueeze(-1) * (v_t - v_pred)
        ssm_state.add_(torch.einsum("hk,hd->hkd", k_exp, delta))
        o_t = torch.einsum("hkd,hk->hd", ssm_state, q_exp)

        # HF RMSNormGated(head_v_dim) with ones-init weight and silu(gate)
        o_normed = o_t * torch.rsqrt(o_t.pow(2).mean(dim=-1, keepdim=True) + layer.norm.eps)
        z_t = z[t].view(layer.num_v_heads, layer.head_v_dim).float()
        gated = (layer.norm.weight.float() * o_normed * F.silu(z_t)).reshape(-1)
        outputs.append(gated.to(hidden_states.dtype))

    stacked = torch.stack(outputs, dim=0)
    return F.linear(stacked, layer.out_proj.dequantize_weight(stacked.dtype))


def test_hf_reference_layer_alignment() -> None:
    """
    验证 P0-1 / P0-2 / P0-3：
    1. `Qwen3_8RMSNorm` 采用零初始化 + `1.0 + weight` 约定；
    2. `Qwen3_8FullAttention` 使用 `sigmoid` 输出门控，与 HF 参考实现数值对齐；
    3. `Qwen3_8LinearAttention.norm.weight` 形状为 `[head_v_dim]`（跨 Head 共享），TP 加载不切片，且与逐 Token HF Gated DeltaNet 参考实现数值对齐。
    """
    torch.manual_seed(123)
    cfg = _make_mini_config()

    # 1. RMSNorm 1 + weight 对齐
    norm = Qwen3_8RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    assert torch.all(norm.weight == 0)
    with torch.no_grad():
        norm.weight.normal_(std=0.2)
    x = torch.randn(3, cfg.hidden_size)
    assert torch.allclose(
        norm(x), _hf_rmsnorm_ref(x, norm.weight, cfg.rms_norm_eps), atol=1e-6
    )

    # 2. Full Attention (layer 3) 数值对齐
    full_layer = Qwen3_8FullAttention(cfg, layer_idx=3).eval()
    with torch.no_grad():
        full_layer.q_norm.weight.normal_(std=0.2)
        full_layer.k_norm.weight.normal_(std=0.2)
    pool = Qwen3_8HybridCachePool(cfg, max_reqs=2, max_total_tokens=16, dtype=torch.float32)
    req_to_token = torch.full((2, 16), -1, dtype=torch.long)

    x_prefill = torch.randn(4, cfg.hidden_size)
    req_to_token[0, :4] = torch.tensor([1, 2, 3, 4])
    fb_p = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([4]),
        prefix_lens=torch.tensor([0]),
        extend_lens=[4],
        out_cache_loc=torch.tensor([1, 2, 3, 4]),
        req_to_token=req_to_token,
        is_prefill=True,
    )
    k_hist: list[torch.Tensor] = []
    v_hist: list[torch.Tensor] = []
    out_p = full_layer(x_prefill, torch.arange(4), pool, fb_p)
    ref_p = _hf_full_attn_ref(full_layer, x_prefill, torch.arange(4), k_hist, v_hist)
    assert torch.allclose(out_p, ref_p, atol=1e-5)

    x_decode = torch.randn(1, cfg.hidden_size)
    req_to_token[0, 4] = 5
    fb_d = ForwardBatch(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([5]),
        prefix_lens=torch.tensor([4]),
        extend_lens=[1],
        out_cache_loc=torch.tensor([5]),
        req_to_token=req_to_token,
        is_prefill=False,
    )
    out_d = full_layer(x_decode, torch.tensor([4]), pool, fb_d)
    ref_d = _hf_full_attn_ref(full_layer, x_decode, torch.tensor([4]), k_hist, v_hist)
    assert torch.allclose(out_d, ref_d, atol=1e-5)

    # 3. Linear Attention (layer 0): norm.weight 形状、TP 加载与数值对齐
    lin_layer = Qwen3_8LinearAttention(cfg, layer_idx=0).eval()
    assert lin_layer.norm.weight.shape == (cfg.linear_value_head_dim,)
    assert torch.all(lin_layer.norm.weight == 1)
    with torch.no_grad():
        lin_layer.norm.weight.uniform_(0.5, 1.5)
        lin_layer.A_log.uniform_(-1.0, 0.5)
        lin_layer.dt_bias.uniform_(-0.5, 0.5)

    tp2_cfg = replace(cfg, tp_size=2, tp_rank=1)
    tp_lin = Qwen3_8LinearAttention(tp2_cfg, layer_idx=0).eval()
    tp_lin.load_tp_from_full_layer(lin_layer)
    assert tp_lin.norm.weight.shape == (cfg.linear_value_head_dim,)
    assert torch.equal(tp_lin.norm.weight, lin_layer.norm.weight)

    ref_conv = torch.zeros(lin_layer.conv_dim, lin_layer.conv_kernel_size - 1)
    ref_ssm = torch.zeros(
        lin_layer.num_v_heads, lin_layer.head_k_dim, lin_layer.head_v_dim
    )
    out_lin_p = lin_layer(x_prefill, pool, fb_p)
    ref_lin_p = _hf_gated_deltanet_ref(lin_layer, x_prefill, ref_conv, ref_ssm)
    assert torch.allclose(out_lin_p, ref_lin_p, atol=1e-5)

    out_lin_d = lin_layer(x_decode, pool, fb_d)
    ref_lin_d = _hf_gated_deltanet_ref(lin_layer, x_decode, ref_conv, ref_ssm)
    assert torch.allclose(out_lin_d, ref_lin_d, atol=1e-5)


def test_catchup_interval_preserves_shared_tree_kv_bit_exact() -> None:
    """
    验证 P1-5：
    线性状态追赶区间 `[state_anchor_len, prefix_len_at_start)` 重算期间，
    1. `out_cache_loc` 重定向到槽位 0，树上共享 KV 物理槽位内容在重算前后 **bit-exact 不变**；
    2. `req_to_token_tensor` 仍保留树上真实槽位，MTP 路径传入真实槽位而非 0 号槽。
    """
    torch.manual_seed(99)
    cfg = _make_mini_config()
    scheduler = Scheduler(
        config=cfg,
        max_reqs=4,
        max_context_len=32,
        max_total_tokens=64,
        max_snapshots=4,
        chunked_prefill_size=8,
        device="cpu",
        enable_mtp=True,
    )

    # 1. 运行请求 1，在 RadixCache 中建立 [10, 20, 30, 40] 的树节点及 KV
    req1 = Request("r1", "p1", [10, 20, 30, 40, 50], max_new_tokens=1, temperature=0.0)
    scheduler.waiting_queue.append(req1)
    while scheduler.waiting_queue or scheduler.inflight_prefill_queue or scheduler.running_batch:
        scheduler.step()

    # 剥离 [10, 20, 30, 40, 50] 的线性快照，使后续共享前缀请求进入 [0, 4) 追赶重算区间
    match_before = scheduler.radix_cache.match_prefix_hybrid([10, 20, 30, 40])
    shared_slots = list(match_before.matched_kv_slots)
    assert len(shared_slots) == 4
    if match_before.last_kv_node.linear_state_slot is not None:
        s_slot = match_before.last_kv_node.linear_state_slot
        match_before.last_kv_node.linear_state_slot = None
        scheduler.req_to_state_pool.free_snapshots([s_slot])

    k_before = scheduler.model_runner.cache_pool.k_buffer[:, shared_slots].clone()
    v_before = scheduler.model_runner.cache_pool.v_buffer[:, shared_slots].clone()
    pad0_k_before = scheduler.model_runner.cache_pool.k_buffer[:, 0].clone()

    # 2. 请求 2 共享 [10, 20, 30, 40]，但分支后缀为 [99, 100]，state_anchor_len=0 < prefix_len_at_start=4
    req2 = Request("r2", "p2", [10, 20, 30, 40, 99, 100], max_new_tokens=1, temperature=0.0)
    scheduler.waiting_queue.append(req2)
    scheduler.step()  # 执行追赶区间 [0:4]
    assert req2.prefilled_len == 4
    assert req2.out_cache_loc == [0, 0, 0, 0]
    assert req2.req_pool_idx is not None
    assert (
        scheduler.model_runner.req_to_token_tensor[req2.req_pool_idx, :4].tolist()
        == shared_slots
    )

    # 树上共享槽位内容必须 bit-exact 不变！
    assert torch.equal(
        scheduler.model_runner.cache_pool.k_buffer[:, shared_slots], k_before
    )
    assert torch.equal(
        scheduler.model_runner.cache_pool.v_buffer[:, shared_slots], v_before
    )
    # 0 号保留槽位吸收了重定向写入，而未被写入的 MTP 共享槽位也获得了真实槽位更新
    assert not torch.equal(
        scheduler.model_runner.cache_pool.k_buffer[:, 0], pad0_k_before
    )
    for s in shared_slots:
        assert s in scheduler.model_runner._mtp_slot_hidden
    assert 0 not in scheduler.model_runner._mtp_slot_hidden


def test_decode_preemption_greedy_equivalence_and_kv_reuse() -> None:
    """
    验证 P1-7：
    Decode 阶段请求在产出部分 Token 后被抢占，重新准入时：
    1. 与无抢占独立运行时的贪心输出序列完全一致；
    2. 抢占前已归档入树的 Decode Token 可被重新准入直接复用，且全程无槽位泄漏。
    """
    torch.manual_seed(77)
    cfg = _make_mini_config()

    # Baseline：无抢占单独运行 target_req
    base_sched = Scheduler(
        config=cfg,
        max_reqs=4,
        max_context_len=32,
        max_total_tokens=32,
        max_snapshots=8,
        chunked_prefill_size=8,
        device="cpu",
    )
    target_prompt = [1, 2, 3, 4]
    base_req = Request("base", "p", target_prompt, max_new_tokens=5, temperature=0.0)
    base_sched.waiting_queue.append(base_req)
    while base_sched.waiting_queue or base_sched.inflight_prefill_queue or base_sched.running_batch:
        base_sched.step()
    expected_full_tokens = list(base_req.full_token_ids)

    # 抢占场景：max_total_tokens=14 (13 可用槽位)。
    # r_hi (prompt 4 + gen 4 -> 7 KV) 与 r_lo (prompt 4 + gen 5 -> 8 KV) 并发：
    # 第 4 步 r_hi 抢走最后 1 个槽位后完成，r_lo 在 Decode 产出 3 个 Token（6 KV）后被抢占并归档至 RadixCache，
    # 且未被 r_hi 驱逐；第 5 步 r_lo 重新准入时直接命中 6 Token 前缀！
    sched = Scheduler(
        config=cfg,
        max_reqs=4,
        max_context_len=32,
        max_total_tokens=14,
        max_snapshots=8,
        chunked_prefill_size=8,
        device="cpu",
    )
    sched.model_runner.model.load_state_dict(base_sched.model_runner.model.state_dict())

    r_hi = Request("hi", "hi", [21, 22, 23, 24], max_new_tokens=4, temperature=0.0)
    r_lo = Request("lo", "lo", target_prompt, max_new_tokens=5, temperature=0.0)
    sched.waiting_queue.extend([r_hi, r_lo])

    saw_decode_preempt = False
    saw_readmit_reuse = False
    steps = 0
    while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
        out = sched.step()
        steps += 1
        assert steps < 40
        if r_lo in sched.waiting_queue and len(r_lo.prompt_ids) > len(target_prompt):
            saw_decode_preempt = True
        if out is not None and "lo" in out.req_ids:
            idx = out.req_ids.index("lo")
            if saw_decode_preempt and out.cached_prefix_lens[idx] > len(target_prompt):
                saw_readmit_reuse = True

    assert saw_decode_preempt, "预期 r_lo 在 Decode 产出部分 Token 后被抢占"
    assert saw_readmit_reuse, "预期 r_lo 重新准入时复用抢占前归档入树的 Decode 前缀"
    assert r_lo.full_token_ids == expected_full_tokens
    sched.radix_cache.evict(64)
    assert sched.token_to_kv_pool.available_size() == 13


def test_kv_pool_oom_aborts_single_request_without_crash() -> None:
    """
    验证 P1-6 & P1-8：
    1. KV 池极小时（Decode OOM 与 Prefill OOM），单请求被 abort 并回传带错误标记的 finished 消息，Scheduler 不崩溃且槽位无泄漏；
    2. `DetokenizerManager` 正确处理中止消息（不输出 `[chunk_only]`）；
    3. `drain_pending_requests` 在停机前排空所有在途请求并回传 aborted finished 消息。
    """
    cfg = _make_mini_config()

    # 1. Decode OOM: max_total_tokens=4 (3 可用槽位), prompt 3 token 占满后 Decode 无法分配
    sched_dec = Scheduler(
        config=cfg,
        max_reqs=2,
        max_context_len=16,
        max_total_tokens=4,
        max_snapshots=2,
        chunked_prefill_size=4,
        device="cpu",
    )
    r_dec = Request("oom-dec", "d", [1, 2, 3], max_new_tokens=3, temperature=0.0)
    sched_dec.waiting_queue.append(r_dec)
    out1 = sched_dec.step()  # prefill 占 3 槽位，生成第 1 个 token
    assert out1 is not None and out1.finished_flags == [False]
    out2 = sched_dec.step()  # decode 需要第 4 个槽位 -> OOM abort
    assert out2 is not None
    assert out2.req_ids == ["oom-dec"]
    assert out2.finished_flags == [True]
    assert out2.new_token_ids == [None]
    assert out2.errors == ["kv_cache_oom"]
    assert not sched_dec.running_batch
    sched_dec.radix_cache.evict(16)
    assert sched_dec.token_to_kv_pool.available_size() == 3

    detok = DetokenizerManager(id_to_piece={})
    str_out = detok.handle_batch_token_out(out2)
    assert str_out.finished_flags == [True]
    assert str_out.delta_texts == [""]
    assert str_out.errors == ["kv_cache_oom"]

    # 2. Prefill OOM: max_total_tokens=4 (3 可用槽位), chunked_prefill_size=2, prompt 5 token
    sched_pre = Scheduler(
        config=cfg,
        max_reqs=2,
        max_context_len=16,
        max_total_tokens=4,
        max_snapshots=2,
        chunked_prefill_size=2,
        device="cpu",
    )
    r_pre = Request("oom-pre", "p", [1, 2, 3, 4, 5], max_new_tokens=2, temperature=0.0)
    sched_pre.waiting_queue.append(r_pre)
    assert sched_pre.step() is not None  # chunk 1: 2 槽位
    assert sched_pre.step() is not None  # chunk 2: 1 槽位 (共 3 槽位满)
    out_pre_oom = sched_pre.step()       # chunk 3: 0 槽位 -> OOM abort
    assert out_pre_oom is not None
    assert out_pre_oom.req_ids == ["oom-pre"]
    assert out_pre_oom.finished_flags == [True]
    assert out_pre_oom.errors == ["kv_cache_oom"]
    assert not sched_pre.inflight_prefill_queue
    sched_pre.radix_cache.evict(16)
    assert sched_pre.token_to_kv_pool.available_size() == 3

    # 3. ShutdownSignal drain
    in_q: mp.Queue = mp.Queue()
    out_q: mp.Queue = mp.Queue()
    in_q.put(TokenizedReqInput(req_id="pending-1", prompt_text="a", prompt_ids=[1, 2], max_new_tokens=2))
    in_q.put(ShutdownSignal())
    Scheduler.run_process_loop(
        config=cfg,
        in_queue=in_q,
        out_queue=out_q,
        max_reqs=2,
        max_context_len=16,
        max_total_tokens=16,
        max_snapshots=2,
        chunked_prefill_size=4,
        device="cpu",
    )
    msg1 = out_q.get(timeout=5.0)
    msg2 = out_q.get(timeout=5.0)
    assert isinstance(msg1, BatchTokenIDOut)
    assert msg1.req_ids == ["pending-1"]
    assert msg1.finished_flags == [True]
    assert msg1.errors == ["shutdown"]
    assert isinstance(msg2, ShutdownSignal)


def test_mtp_boundaries_logits_indices_tail_trunc_and_periodic_snapshot() -> None:
    """
    验证 P1-8 / P2-9 / P2-10 / P2-11：
    1. MTP verify 拒绝 / EOS / max_new_tokens 奇数与偶数边界下槽位零泄漏；
    2. `Qwen3_8ForCausalLM.forward(..., logits_indices=...)` 仅计算选中位置 Logits，空索引返回 `(0, vocab_size)`；
    3. 超长 Prompt 截断保留尾部最新内容；
    4. `snapshot_interval` 周期性快照使第二个共享前缀请求直接命中周期锚点。
    """
    torch.manual_seed(314)
    cfg = _make_mini_config()

    # 1. logits_indices 与空索引测试
    model = Qwen3_8ForCausalLM(cfg, enable_mtp=False).eval()
    pool = Qwen3_8HybridCachePool(cfg, max_reqs=2, max_total_tokens=16, dtype=torch.float32)
    req_to_token = torch.full((2, 16), -1, dtype=torch.long)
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
    inp = torch.tensor([10, 11, 12, 13])
    pos = torch.arange(4)
    all_logits = model(inp, pos, pool, fb, return_all_logits=True)
    pool2 = Qwen3_8HybridCachePool(cfg, max_reqs=2, max_total_tokens=16, dtype=torch.float32)
    sel_logits = model(inp, pos, pool2, fb, logits_indices=torch.tensor([1, 3]))
    assert sel_logits.shape == (2, cfg.vocab_size)
    assert torch.allclose(sel_logits, all_logits[[1, 3]], atol=1e-6)
    pool3 = Qwen3_8HybridCachePool(cfg, max_reqs=2, max_total_tokens=16, dtype=torch.float32)
    empty_logits = model(inp, pos, pool3, fb, logits_indices=torch.tensor([], dtype=torch.long))
    assert empty_logits.shape == (0, cfg.vocab_size)

    # 2. 超长 Prompt 保留尾部
    tok_mgr = TokenizerManager(config=cfg, max_context_len=5)
    sub = tok_mgr.submit_request("tail", "t1 t2 t3 t4 t5 t6", max_new_tokens=2)
    assert len(sub.prompt_ids) == 4
    assert sub.prompt_ids == [tok_mgr.piece_to_id[w] for w in ("t3", "t4", "t5", "t6")]

    # 3. MTP 奇数/偶数 max_new_tokens 边界零泄漏 + 周期性快照
    for max_new in (1, 2, 3, 4):
        sched = Scheduler(
            config=cfg,
            max_reqs=4,
            max_context_len=32,
            max_total_tokens=64,
            max_snapshots=8,
            chunked_prefill_size=4,
            device="cpu",
            enable_mtp=True,
            snapshot_interval=4,
        )
        req_a = Request(
            f"a-{max_new}",
            "a",
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            max_new_tokens=max_new,
            temperature=0.0,
        )
        sched.waiting_queue.append(req_a)
        while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
            sched.step()
        assert len(req_a.output_ids) == max_new

        # 验证周期性快照：第 2 个请求共享前 8 个 Token 时，首个复用即可命中长度 8 的线性状态锚点！
        req_b = Request(
            f"b-{max_new}",
            "b",
            [1, 2, 3, 4, 5, 6, 7, 8, 99, 100],
            max_new_tokens=2,
            temperature=0.0,
        )
        sched.waiting_queue.append(req_b)
        out_b = sched.step()
        assert out_b is not None
        assert out_b.cached_prefix_lens == [8]
        while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
            sched.step()

        sched.radix_cache.evict(64)
        assert sched.token_to_kv_pool.available_size() == 63


def test_fp8_state_dict_tp_scale_rope_dtype_and_scheduler_edge_cases() -> None:
    """
    回归验证第二轮 Review 修复项：
    1. `Qwen3_8FP8Linear` 通过 `load_state_dict` 加载 `float8_e4m3fn` 权重时自动保留 FP8 dtype 并应用 `weight_scale_inv`；
       调用 `.to(dtype=torch.bfloat16)` 时不破坏 `float8_e4m3fn` 权重与 `float32` `weight_scale_inv`。
    2. 当 TP 分片粒度小于 128 时，`ColumnParallelFP8Linear` / `RowParallelFP8Linear` 自动缩减块粒度，
       加载 `float8_e4m3fn` 权重与非均匀 `weight_scale_inv` 后，双卡 TP 输出与单卡 FP8 模型 100% 数值一致。
    3. `PartialRotaryEmbedding.inv_freq` 在 `model.to(dtype=torch.bfloat16)` 后仍保持 `float32` 精度。
    4. `_admit_waiting_requests` 在 `planned_chunk > max_avail_kv > 0` 时自动收缩首块准入（不挂起），
       在 `max_avail_kv == 0` 且无在途请求时立即触发 `kv_cache_oom` 中止（不死锁）。
    5. MTP 验证在 `stops_on_first=True` 时仍填充 `out_cache_loc[0]` 的 MTP KV 与 `_mtp_slot_hidden`，
       且直接调用 `radix_cache.evict()` 会触发 `on_kv_free` 清理 `_mtp_slot_hidden`；
       `_split_node` 不会刷新未命中后缀节点的 `last_access_time`。
    """
    torch.manual_seed(2027)
    cfg = _make_mini_config()

    # 1. FP8 load_state_dict + .to(bfloat16) 保持精度与反量化缩放
    from qwen3_8.fp8_linear import ColumnParallelFP8Linear, Qwen3_8FP8Linear

    fp8_src = Qwen3_8FP8Linear(128, 128, bias=False, config=cfg)
    fp8_src.weight = torch.nn.Parameter(
        torch.ones((128, 128), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    assert fp8_src.weight_scale_inv is not None
    fp8_src.weight_scale_inv.fill_(0.25)

    fp8_dst = Qwen3_8FP8Linear(128, 128, bias=False, config=cfg).to(dtype=torch.bfloat16)
    assert fp8_dst.weight_scale_inv is not None
    assert fp8_dst.weight_scale_inv.dtype == torch.float32
    fp8_dst.load_state_dict(fp8_src.state_dict())
    assert fp8_dst.weight.dtype == torch.float8_e4m3fn
    fp8_dst = fp8_dst.to(dtype=torch.bfloat16)
    assert fp8_dst.weight.dtype == torch.float8_e4m3fn
    assert fp8_dst.weight_scale_inv.dtype == torch.float32

    x_in = torch.ones((2, 128), dtype=torch.float32)
    out_dst = fp8_dst(x_in)
    assert torch.allclose(out_dst, torch.full((2, 128), 128 * 0.25), atol=1e-4)

    # 2. TP 分片下非均匀 FP8 块缩放与 float8_e4m3fn 切片等价性 (partition_sizes=[64, 64, 128], tp_size=2)
    full_qkv = ColumnParallelFP8Linear(
        in_features=128,
        global_out_features=256,
        bias=False,
        config=cfg,
        partition_sizes=[64, 64, 128],
    )
    full_qkv.weight = torch.nn.Parameter(
        torch.ones((256, 128), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    assert full_qkv.weight_scale_inv is not None
    full_qkv.weight_scale_inv[0, 0] = 0.5   # 前 128 行 (Q=64, K=64) 缩放为 0.5
    full_qkv.weight_scale_inv[1, 0] = 2.0   # 后 128 行 (V=128) 缩放为 2.0
    ref_qkv_out = full_qkv(x_in)

    tp_shards = []
    for r in range(2):
        tp_c = replace(cfg, tp_size=2, tp_rank=r)
        shard = ColumnParallelFP8Linear(
            in_features=128,
            global_out_features=256,
            bias=False,
            config=tp_c,
            partition_sizes=[64, 64, 128],
        )
        shard.load_from_full_linear(full_qkv)
        assert shard.weight.dtype == torch.float8_e4m3fn
        tp_shards.append(shard(x_in))

    # 重组两个 Rank 的 [Q_r(32), K_r(32), V_r(64)] 输出并与单卡 FP8 输出对比
    q_cat = torch.cat([tp_shards[0][:, :32], tp_shards[1][:, :32]], dim=-1)
    k_cat = torch.cat([tp_shards[0][:, 32:64], tp_shards[1][:, 32:64]], dim=-1)
    v_cat = torch.cat([tp_shards[0][:, 64:], tp_shards[1][:, 64:]], dim=-1)
    reconstructed = torch.cat([q_cat, k_cat, v_cat], dim=-1)
    assert torch.allclose(reconstructed, ref_qkv_out, atol=1e-4)

    # 3. PartialRotaryEmbedding.inv_freq 在 .to(bfloat16) 后保持 float32
    bf16_model = Qwen3_8ForCausalLM(cfg, enable_mtp=False).to(dtype=torch.bfloat16)
    rot_emb = bf16_model.layers[3].self_attn.rotary_emb
    assert rot_emb.inv_freq.dtype == torch.float32

    # 4. _admit_waiting_requests 首块收缩准入（chunked_prefill_size=4 > max_avail_kv=3）与 0 槽位直接 OOM
    sched_shrink = Scheduler(
        config=cfg,
        max_reqs=2,
        max_context_len=16,
        max_total_tokens=4,   # 3 个可用 KV 槽位
        max_snapshots=2,
        chunked_prefill_size=4,
        device="cpu",
    )
    req_shrink = Request("shrink", "s", [1, 2, 3, 4], max_new_tokens=1, temperature=0.0)
    sched_shrink.waiting_queue.append(req_shrink)
    out_s1 = sched_shrink.step()  # 首块自动从 4 收缩为 3 准入执行（不挂起）
    assert out_s1 is not None and req_shrink.prefilled_len == 3
    out_s2 = sched_shrink.step()  # 第二块无可用槽位，正常触发 kv_cache_oom 中止
    assert out_s2 is not None and out_s2.errors == ["kv_cache_oom"]

    sched_zero = Scheduler(
        config=cfg,
        max_reqs=2,
        max_context_len=16,
        max_total_tokens=1,   # 0 个可用 KV 槽位
        max_snapshots=2,
        chunked_prefill_size=4,
        device="cpu",
    )
    req_zero = Request("zero", "z", [1, 2], max_new_tokens=1, temperature=0.0)
    sched_zero.waiting_queue.append(req_zero)
    out_z = sched_zero.step()
    assert out_z is not None
    assert out_z.req_ids == ["zero"]
    assert out_z.finished_flags == [True]
    assert out_z.errors == ["kv_cache_oom"]
    assert not sched_zero.waiting_queue

    # 5. MTP stops_on_first 填充 out_cache_loc[0] + radix_cache.evict 触发 on_kv_free + _split_node LRU 保护
    mtp_sched = Scheduler(
        config=cfg,
        max_reqs=4,
        max_context_len=32,
        max_total_tokens=64,
        max_snapshots=4,
        chunked_prefill_size=8,
        device="cpu",
        enable_mtp=True,
    )
    probe = Request("p", "p", [10, 20, 30], max_new_tokens=3, temperature=0.0)
    mtp_sched.waiting_queue.append(probe)
    while mtp_sched.waiting_queue or mtp_sched.inflight_prefill_queue or mtp_sched.running_batch:
        mtp_sched.step()
    tok1, tok2 = probe.output_ids[0], probe.output_ids[1]
    mtp_sched.radix_cache.evict(64)
    assert len(mtp_sched.model_runner._mtp_slot_hidden) == 0

    r_eos = Request("eos", "e", [10, 20, 30], max_new_tokens=5, eos_token_id=tok2, temperature=0.0)
    mtp_sched.waiting_queue.append(r_eos)
    mtp_sched.step()
    r_eos.pending_draft_token = tok2
    mtp_sched.step()
    assert r_eos.is_finished()
    matched_slots, node_4 = mtp_sched.radix_cache.match_prefix([10, 20, 30, tok1])
    assert len(matched_slots) == 4
    assert matched_slots[-1] in mtp_sched.model_runner._mtp_slot_hidden

    node_3 = node_4.parent
    assert node_3 is not None and node_3.key == [10, 20, 30]
    old_tick = node_3.last_access_time
    mtp_sched.radix_cache.match_prefix([10, 20])
    # 分裂后未命中的后半段节点 [30] 保持原 last_access_time 不变
    assert node_3.key == [30]
    assert node_3.last_access_time == old_tick


def test_identical_prompt_hit_and_snapshot_alignment_and_preempt_state() -> None:
    """
    回归验证第三轮 Review 修复项：
    1. 相同 Prompt 二次请求 100% 满命中线性状态锚点 (`cached_prefix_lens == [len(prompt)]`)，不分裂 Prompt 节点且输出与从头计算完全一致（含 MTP 与非 MTP 模式）。
    2. `snapshot_interval` 在非整除 `chunked_prefill_size` 下精确对齐周期边界切块，且在追赶区间 `[state_anchor_len, prefix_len_at_start)` 内同样挂载周期快照。
    3. `cache_finished_req` 在 `max_snapshots=1` 时先释放自身 `last_locked_node` 锁，使终点节点成功复用该快照槽位。
    4. Decode 抢占恢复进入 Decode 后自动还原 `req.prompt_ids`、`req.output_ids` 与 `req.max_new_tokens`。
    5. `Scheduler(max_context_len=1)` 抛出 `ValueError`；非交错 3D M-RoPE 在缩小 `head_dim` 下正常前向计算。
    """
    torch.manual_seed(4096)
    cfg = _make_mini_config()

    # 1. 相同 Prompt 100% 满命中复用（非 MTP 与 MTP）
    for use_mtp in (False, True):
        sched = Scheduler(
            config=cfg,
            max_reqs=4,
            max_context_len=32,
            max_total_tokens=64,
            max_snapshots=4,
            chunked_prefill_size=8,
            device="cpu",
            enable_mtp=use_mtp,
        )
        prompt = [10, 20, 30, 40, 50, 60]
        r1 = Request("r1", "p", prompt, max_new_tokens=3, temperature=0.0)
        sched.waiting_queue.append(r1)
        while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
            sched.step()

        r2 = Request("r2", "p", prompt, max_new_tokens=3, temperature=0.0)
        sched.waiting_queue.append(r2)
        first_out = sched.step()
        assert first_out is not None
        assert first_out.cached_prefix_lens == [6], (
            f"相同 Prompt 二次请求应 100% 命中长度 6 的状态锚点，实际为 {first_out.cached_prefix_lens}"
        )
        while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
            sched.step()
        assert r2.output_ids == r1.output_ids

    # 2. 非整除步长 (chunked_prefill_size=6, snapshot_interval=4) 对齐周期边界 4 与追赶区间周期快照
    sched_align = Scheduler(
        config=cfg,
        max_reqs=4,
        max_context_len=32,
        max_total_tokens=64,
        max_snapshots=4,
        chunked_prefill_size=6,
        device="cpu",
        snapshot_interval=4,
    )
    r_long = Request("long", "l", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], max_new_tokens=1)
    sched_align.waiting_queue.append(r_long)
    sched_align.step()
    assert r_long.prefilled_len == 4, "首块应在 snapshot_interval=4 边界处对齐切块"
    _, node_at_4 = sched_align.radix_cache.match_prefix([1, 2, 3, 4])
    assert node_at_4.linear_state_slot is not None
    while sched_align.waiting_queue or sched_align.inflight_prefill_queue or sched_align.running_batch:
        sched_align.step()

    # 剥离所有现有线性快照，验证追赶区间 [0, 8) 内跨越 snapshot_interval=4 时仍能自愈周期节点 4
    sched_align.radix_cache.evict_linear_state(10)
    assert sched_align.req_to_state_pool.available_snapshot_size() == 4
    r_catchup = Request("catchup", "c", [1, 2, 3, 4, 5, 6, 7, 8, 99, 100], max_new_tokens=1)
    sched_align.waiting_queue.append(r_catchup)
    sched_align.step()  # 追赶区间首块在 4 处对齐并挂载周期快照
    assert r_catchup.prefilled_len == 4
    _, healed_4 = sched_align.radix_cache.match_prefix([1, 2, 3, 4])
    assert healed_4.linear_state_slot is not None

    # 3. max_snapshots=1 时 cache_finished_req 先解锁 last_locked_node 再为终点节点挂载快照
    sched_one_snap = Scheduler(
        config=cfg,
        max_reqs=2,
        max_context_len=32,
        max_total_tokens=32,
        max_snapshots=1,
        chunked_prefill_size=8,
        device="cpu",
    )
    r_one = Request("one", "o", [1, 2, 3, 4], max_new_tokens=2, temperature=0.0)
    sched_one_snap.waiting_queue.append(r_one)
    while sched_one_snap.waiting_queue or sched_one_snap.inflight_prefill_queue or sched_one_snap.running_batch:
        sched_one_snap.step()
    _, end_node = sched_one_snap.radix_cache.match_prefix(r_one.full_token_ids[:-1])
    assert end_node.linear_state_slot is not None, "max_snapshots=1 时终点节点应成功复用已解锁的快照槽位"

    # 4. Decode 抢占恢复后还原 prompt_ids、output_ids 与 max_new_tokens
    sched_pre = Scheduler(
        config=cfg,
        max_reqs=4,
        max_context_len=32,
        max_total_tokens=14,
        max_snapshots=8,
        chunked_prefill_size=8,
        device="cpu",
    )
    r_hi = Request("hi", "hi", [21, 22, 23, 24], max_new_tokens=4, temperature=0.0)
    r_lo = Request("lo", "lo", [1, 2, 3, 4], max_new_tokens=5, temperature=0.0)
    sched_pre.waiting_queue.extend([r_hi, r_lo])
    while sched_pre.waiting_queue or sched_pre.inflight_prefill_queue or sched_pre.running_batch:
        sched_pre.step()
    assert r_lo.prompt_ids == [1, 2, 3, 4]
    assert len(r_lo.output_ids) == 5
    assert r_lo.max_new_tokens == 5

    # 5. Scheduler max_context_len=1 校验与非交错 3D M-RoPE
    try:
        Scheduler(config=cfg, max_context_len=1)
        raise AssertionError("max_context_len=1 应抛出 ValueError")
    except ValueError:
        pass

    from qwen3_8.rotary_embedding import PartialRotaryEmbedding

    rot_non_interleaved = PartialRotaryEmbedding(
        head_dim=32,
        partial_rotary_factor=0.25,
        mrope_section=[11, 11, 10],
        mrope_interleaved=False,
    )
    q_t = torch.randn(4, 2, 32)
    k_t = torch.randn(4, 1, 32)
    pos_3d = torch.arange(4).unsqueeze(0).expand(3, 4)
    q_rot, k_rot = rot_non_interleaved(q_t, k_t, pos_3d)
    assert q_rot.shape == q_t.shape and k_rot.shape == k_t.shape
