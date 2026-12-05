from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.distributed as dist

from qwen3_8 import (
    ForwardBatch,
    Qwen3_8Config,
    Qwen3_8ForCausalLM,
    Qwen3_8HybridCachePool,
)
from req_to_state_pool import ReqToStatePool
from req_to_token_pool import ReqToTokenPool
from token_to_kv_pool import TokenToKVPool
from .request import Request


class ModelRunner:
    """
    对应 SGLang 中的 `ModelRunner` (位于 Scheduler 进程内，独占管理 GPU 模型权重与物理缓存张量)：
    1. 持有 `Qwen3_8ForCausalLM` 模型实例与 `Qwen3_8HybridCachePool` 混合显存池（内部集成双区 `ReqToStatePool`）。
    2. 支持 Chunked Prefill 与 Mixed Batching：将同一批次内的 Decode 请求 (`extend_len=1`)
       与 Prefill 分块请求 (`extend_len=chunk_size`) 统一拍平为一维无 Padding 张量。
    3. 执行模型前向推理 (`forward`) 与 Token 采样 (`sample`)，返回生成的 `next_token_ids`。
    """

    def __init__(
        self,
        config: Qwen3_8Config,
        max_reqs: int,
        max_context_len: int,
        max_total_tokens: int,
        max_snapshots: int = 16,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        state_pool: Optional[ReqToStatePool] = None,
        enable_mtp: bool = False,
        model_path: Optional[Union[str, Path]] = None,
        fp8_mode: Optional[str] = None,
        tp_group: Optional[Any] = None,
        tp_backend: Optional[str] = None,
    ):
        resolved_fp8_mode = fp8_mode if fp8_mode is not None else config.fp8_mode
        if resolved_fp8_mode != config.fp8_mode:
            config = replace(config, fp8_mode=resolved_fp8_mode)
        self.config = config
        self.fp8_mode = resolved_fp8_mode
        self.max_reqs = max_reqs
        self.max_context_len = max_context_len
        self.max_total_tokens = max_total_tokens
        self.max_snapshots = max_snapshots
        self.device = device
        self.dtype = dtype
        self.enable_mtp = enable_mtp
        self.model_path = model_path
        self.tp_size = config.tp_size
        self.tp_rank = config.tp_rank
        self.tp_group = tp_group
        self.tp_backend = tp_backend

        prev_default_dtype = torch.get_default_dtype()
        set_default = (
            dtype.is_floating_point
            if hasattr(dtype, "is_floating_point")
            else False
        )
        if set_default:
            torch.set_default_dtype(dtype)
        try:
            if model_path is not None:
                # 使用 meta 设备零显存建图，跳过 27B Kaiming 随机初始化与 BF16 瞬时双倍显存峰值
                with torch.device("meta"):
                    self.model = Qwen3_8ForCausalLM(config, enable_mtp=enable_mtp)
            else:
                with torch.device(device):
                    self.model = Qwen3_8ForCausalLM(config, enable_mtp=enable_mtp)
        finally:
            if set_default:
                torch.set_default_dtype(prev_default_dtype)

        if model_path is not None:
            self.model.load_hf_safetensors(
                model_path, strict=True, device=device, dtype=dtype
            )
        else:
            self.model = self.model.to(device=device, dtype=dtype)
        if config.tie_word_embeddings:
            self.model.lm_head.weight = self.model.model.language_model.embed_tokens.weight
        if self.fp8_mode == "inplace":
            self.model.dequantize_fp8_weights_inplace(dtype)
        self.model.eval()
        self.model.requires_grad_(False)
        if self.tp_size > 1:
            if self.tp_backend == "gloo" and str(self.device).startswith("cuda"):
                tp_group_ref = self.tp_group
                target_dev = self.device

                def _gloo_cuda_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
                    cpu_t = tensor.detach().cpu()
                    dist.all_reduce(cpu_t, op=dist.ReduceOp.SUM, group=tp_group_ref)
                    return cpu_t.to(device=target_dev, dtype=tensor.dtype)

                self.model.set_all_reduce_fn(_gloo_cuda_all_reduce)
            elif self.tp_group is not None:
                self.model.set_tp_group(self.tp_group)

        self.cache_pool = Qwen3_8HybridCachePool(
            config=config,
            max_reqs=max_reqs,
            max_total_tokens=max_total_tokens,
            max_snapshots=max_snapshots,
            device=device,
            dtype=dtype,
            state_pool=state_pool,
        )
        self.mtp_cache_pool: Optional[Qwen3_8HybridCachePool] = (
            self.cache_pool.get_mtp_cache_pool()
            if (enable_mtp and self.model.mtp is not None)
            else None
        )

        # 常驻设备的 req_to_token 映射张量 [max_reqs, max_context_len]，每步仅增量更新变动切片
        self.req_to_token_tensor = torch.full(
            (max_reqs, max_context_len),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        self._req_synced_lens: List[int] = [0] * max_reqs
        self.last_mtp_draft_tokens: List[int] = []
        # 记录每个物理 KV 槽位在 MTP 层对应的主模型隐状态及当时使用的 next_token，用于前缀复用边界校准
        self._mtp_hidden_buffer: Optional[torch.Tensor] = (
            torch.empty(
                (max_total_tokens, config.hidden_size),
                dtype=dtype,
                device=self.device,
            )
            if (enable_mtp and self.model.mtp is not None)
            else None
        )
        self._mtp_slot_hidden: Dict[int, torch.Tensor] = {}
        self._mtp_slot_next_tok: Dict[int, int] = {}
        # 写入版本号与每请求已校验前缀长度，避免无覆写时每步全前缀 O(seq_len) 扫描
        self._mtp_global_write_epoch: int = 0
        self._mtp_req_checked_epoch: List[int] = [-1] * max_reqs
        self._mtp_req_verified_len: List[int] = [0] * max_reqs

    @property
    def state_pool(self) -> ReqToStatePool:
        """返回底层 48 层线性注意力的 ReqToStatePool（含活跃工作区与 RadixCache 快照区）。"""
        return self.cache_pool.state_pool

    @torch.inference_mode()
    def reset_req_linear_state(self, req_idx: int) -> None:
        """清空已完成或新准入请求在 48 层 Gated DeltaNet 线性注意力中的工作区状态及映射同步游标。"""
        self.cache_pool.reset_req_linear_state(req_idx)
        self._req_synced_lens[req_idx] = 0
        self._mtp_req_checked_epoch[req_idx] = -1
        self._mtp_req_verified_len[req_idx] = 0

    @torch.inference_mode()
    def restore_req_linear_state(self, snapshot_slot: int, req_idx: int) -> None:
        """将 RadixCache 状态锚点的快照 (`snapshot_slot`) 深拷贝恢复至请求工作区 (`req_idx`)。"""
        self.cache_pool.restore_req_snapshot(snapshot_slot, req_idx)
        self._req_synced_lens[req_idx] = 0
        self._mtp_req_checked_epoch[req_idx] = -1
        self._mtp_req_verified_len[req_idx] = 0

    def invalidate_req_synced_len(self, req_idx: int, pos: int = 0) -> None:
        """当 CPU 侧 `req_to_token` 表发生前缀去重覆写时，回退设备端同步游标以强制刷新。"""
        if pos < self._req_synced_lens[req_idx]:
            self._req_synced_lens[req_idx] = pos
            self._mtp_req_checked_epoch[req_idx] = -1
            self._mtp_req_verified_len[req_idx] = min(
                self._mtp_req_verified_len[req_idx], pos
            )

    def free_mtp_slots(self, slots: List[int]) -> None:
        """当物理 KV 槽位被释放回收时，同步清理其关联的 MTP 隐状态与边界 Token 缓存。"""
        removed = False
        for s in slots:
            self._mtp_slot_hidden.pop(s, None)
            if s in self._mtp_slot_next_tok:
                self._mtp_slot_next_tok.pop(s, None)
                removed = True
        if removed:
            self._mtp_global_write_epoch += 1

    def _prepare_forward_batch(
        self,
        batch_reqs: List[Request],
        req_to_token_table: List[List[int]],
        dirty_from: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, ForwardBatch]:
        """拍平批次请求并增量同步设备端 `req_to_token_tensor`，构造 `ForwardBatch`。"""
        flat_input_ids: List[int] = []
        flat_positions: List[int] = []
        flat_out_cache_loc: List[int] = []
        extend_lens: List[int] = []
        req_pool_indices: List[int] = []
        seq_lens: List[int] = []
        prefix_lens: List[int] = []

        for req in batch_reqs:
            assert req.req_pool_idx is not None
            ext_len = len(req.cur_chunk_tokens)
            assert ext_len == len(req.out_cache_loc)
            if ext_len == 0:
                continue

            req_pool_indices.append(req.req_pool_idx)
            seq_lens.append(req.cur_seq_len)
            prefix_lens.append(req.cur_start_pos)
            extend_lens.append(ext_len)

            flat_input_ids.extend(req.cur_chunk_tokens)
            flat_positions.extend(range(req.cur_start_pos, req.cur_seq_len))
            flat_out_cache_loc.extend(req.out_cache_loc)

        input_ids_tensor = torch.tensor(
            flat_input_ids, dtype=torch.long, device=self.device
        )
        positions_tensor = torch.tensor(
            flat_positions, dtype=torch.long, device=self.device
        )
        out_cache_loc_tensor = torch.tensor(
            flat_out_cache_loc, dtype=torch.long, device=self.device
        )

        # 增量同步常驻设备的 req_to_token_tensor，避免每步全量重建 [max_reqs, max_context_len]
        for req in batch_reqs:
            assert req.req_pool_idx is not None
            r_idx = req.req_pool_idx
            synced_len = self._req_synced_lens[r_idx]
            if dirty_from is not None and dirty_from[r_idx] < synced_len:
                synced_len = dirty_from[r_idx]
                self._mtp_req_checked_epoch[r_idx] = -1
                self._mtp_req_verified_len[r_idx] = min(
                    self._mtp_req_verified_len[r_idx], synced_len
                )
            if synced_len < req.cur_start_pos:
                prefix_slice = req_to_token_table[r_idx][synced_len : req.cur_start_pos]
                self.req_to_token_tensor[r_idx, synced_len : req.cur_start_pos] = (
                    torch.tensor(prefix_slice, dtype=torch.long, device=self.device)
                )
            self.req_to_token_tensor[r_idx, req.cur_start_pos : req.cur_seq_len] = (
                torch.tensor(
                    req_to_token_table[r_idx][req.cur_start_pos : req.cur_seq_len],
                    dtype=torch.long,
                    device=self.device,
                )
            )
            self._req_synced_lens[r_idx] = req.cur_seq_len
            if dirty_from is not None:
                dirty_from[r_idx] = req.cur_seq_len

        extend_lens_tensor = torch.tensor(
            extend_lens, dtype=torch.long, device=self.device
        )
        forward_batch = ForwardBatch(
            batch_size=len(req_pool_indices),
            req_pool_indices=torch.tensor(
                req_pool_indices, dtype=torch.long, device=self.device
            ),
            seq_lens=torch.tensor(seq_lens, dtype=torch.long, device=self.device),
            prefix_lens=torch.tensor(prefix_lens, dtype=torch.long, device=self.device),
            extend_lens=extend_lens,
            out_cache_loc=out_cache_loc_tensor,
            req_to_token=self.req_to_token_tensor,
            is_prefill=any(
                not r.is_prefilled and len(r.cur_chunk_tokens) > 0 for r in batch_reqs
            ),
            max_seq_len=max(seq_lens) if seq_lens else 0,
            max_extend_len=max(extend_lens) if extend_lens else 0,
            extend_lens_tensor=extend_lens_tensor,
            req_pool_indices_list=req_pool_indices,
        )
        return input_ids_tensor, positions_tensor, forward_batch

    @torch.inference_mode()
    def execute_batch(
        self,
        batch_reqs: List[Request],
        req_to_token_table: List[List[int]],
        dirty_from: Optional[List[int]] = None,
    ) -> List[int]:
        """
        将一批任意混合了 Decode 与 Chunked Prefill 的 Request 拍平为一维张量，
        构造 `ForwardBatch` 执行前向计算并采样出每个请求对应位置的输出 Token ID。
        """
        input_ids_tensor, positions_tensor, forward_batch = self._prepare_forward_batch(
            batch_reqs, req_to_token_table, dirty_from
        )

        # 仅对真正需要采样的请求（已完成 Prefill 或本步完成末段 Prefill）计算 Logits，跳过中间 Prefill 分块
        logits_indices_list: List[int] = []
        req_logit_slices: List[Tuple[int, int]] = []
        tok_offset = 0
        for req in batch_reqs:
            ext_len = len(req.cur_chunk_tokens)
            start_l = len(logits_indices_list)
            if ext_len == 0 or (not req.is_prefilled and not req.is_prefill_complete):
                req_logit_slices.append((start_l, start_l))
            else:
                logits_indices_list.append(tok_offset + ext_len - 1)
                req_logit_slices.append((start_l, start_l + 1))
            tok_offset += ext_len

        if forward_batch.batch_size > 0:
            logits_indices_tensor = torch.tensor(
                logits_indices_list, dtype=torch.long, device=self.device
            )
            selected_logits = self.model(
                input_ids=input_ids_tensor,
                positions=positions_tensor,
                cache_pool=self.cache_pool,
                forward_batch=forward_batch,
                logits_indices=logits_indices_tensor,
            )
            main_all_hidden = self.model._last_hidden_states
            assert main_all_hidden is not None
        else:
            selected_logits = torch.empty(
                (0, self.config.vocab_size), dtype=self.dtype, device=self.device
            )
            main_all_hidden = torch.empty(
                (0, self.config.hidden_size), dtype=self.dtype, device=self.device
            )

        sampled_tokens: List[int] = []
        offset = 0
        for req, (l_start, l_end) in zip(batch_reqs, req_logit_slices):
            assert req.req_pool_idx is not None
            r_idx = req.req_pool_idx
            ext_len = len(req.cur_chunk_tokens)
            if ext_len == 0:
                saved_hid = self.state_pool.working_last_hidden[r_idx]
                assert saved_hid is not None
                cached_logits = self.model.lm_head(self.model.norm(saved_hid))
                sampled_tokens.append(self._sample_one(cached_logits[0], req))
                continue

            req_hidden = main_all_hidden[offset : offset + ext_len]
            offset += ext_len
            self.state_pool.working_last_hidden[r_idx] = (
                req_hidden[-1:].detach().clone()
            )
            if l_start == l_end:
                sampled_tokens.append(-1)
            else:
                sampled_tokens.append(self._sample_one(selected_logits[l_start], req))

        # 若启用了 MTP，仅对已完成 Prefill（真正产出采样 Token）的请求生成投机草稿 Token
        if self.enable_mtp and self.mtp_cache_pool is not None:
            self.last_mtp_draft_tokens = self.propose_mtp_draft_tokens(
                batch_reqs=batch_reqs,
                sampled_token_ids=sampled_tokens,
                forward_batch=forward_batch,
                req_to_token_table=req_to_token_table,
            )

        return sampled_tokens

    @torch.inference_mode()
    def execute_batch_speculative(
        self,
        batch_reqs: List[Request],
        req_to_token_table: List[List[int]],
        dirty_from: Optional[List[int]],
        token_to_kv_pool: TokenToKVPool,
        req_to_token_pool: ReqToTokenPool,
    ) -> List[List[int]]:
        """
        带 MTP 投机验证与状态回滚的混合批次执行：
        - 对带有 `cur_is_mtp_verify=True` 的请求（`[last_tok, draft_tok]`），一次性前向计算 2 个位置并校验草稿是否命中：
          - 命中：单步产出 `[target_1, bonus_2]` 两个 Token，并继续用 MTP 预测下一草稿；
          - 未命中：释放拒绝槽位 `out_cache_loc[1]`，恢复线性注意力状态并重算 `last_tok`（1 Token）保证状态 bit-exact，产出 `[target_1]`。
        - 对 Prefill 分块与普通 Decode 请求，同步填充 `mtp_cache_pool` 并在 Prefill 完成或 Decode 后提出下一个草稿 Token。
        """
        assert self.mtp_cache_pool is not None and self.model.mtp is not None

        # 1. 对待验证的请求保存其线性注意力工作区快照，以备草稿被拒绝时精确回滚
        saved_linear_states: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for req in batch_reqs:
            if req.cur_is_mtp_verify:
                assert req.req_pool_idx is not None
                r_idx = req.req_pool_idx
                saved_linear_states[r_idx] = (
                    self.cache_pool.conv_state[:, r_idx].clone(),
                    self.cache_pool.ssm_state[:, r_idx].clone(),
                )

        input_ids_tensor, positions_tensor, forward_batch = self._prepare_forward_batch(
            batch_reqs, req_to_token_table, dirty_from
        )

        # 2. 仅对需要采样的位置计算 Logits（避免全量 num_tokens * vocab_size 开销）：
        #    - MTP verify 请求：2 个位置
        #    - 中间 Prefill 分块：0 个位置（无需采样）
        #    - 末段 Prefill / 普通 Decode：最后 1 个位置
        logits_indices_list: List[int] = []
        req_logit_slices: List[Tuple[int, int]] = []
        tok_offset = 0
        for req in batch_reqs:
            ext_len = len(req.cur_chunk_tokens)
            start_l = len(logits_indices_list)
            if ext_len == 0:
                req_logit_slices.append((start_l, start_l))
            elif req.cur_is_mtp_verify:
                logits_indices_list.extend([tok_offset, tok_offset + 1])
                req_logit_slices.append((start_l, start_l + 2))
            elif not req.is_prefilled and not req.is_prefill_complete:
                req_logit_slices.append((start_l, start_l))
            else:
                logits_indices_list.append(tok_offset + ext_len - 1)
                req_logit_slices.append((start_l, start_l + 1))
            tok_offset += ext_len

        if forward_batch.batch_size > 0:
            logits_indices_tensor = torch.tensor(
                logits_indices_list, dtype=torch.long, device=self.device
            )
            selected_logits = self.model(
                input_ids=input_ids_tensor,
                positions=positions_tensor,
                cache_pool=self.cache_pool,
                forward_batch=forward_batch,
                logits_indices=logits_indices_tensor,
            )
            main_all_hidden = self.model._last_hidden_states
            assert main_all_hidden is not None
        else:
            selected_logits = torch.empty(
                (0, self.config.vocab_size), dtype=self.dtype, device=self.device
            )
            main_all_hidden = torch.empty(
                (0, self.config.hidden_size), dtype=self.dtype, device=self.device
            )

        accepted_per_req: List[List[int]] = []
        mtp_drafts: List[int] = []
        offset = 0

        for req, (l_start, l_end) in zip(batch_reqs, req_logit_slices):
            assert req.req_pool_idx is not None
            r_idx = req.req_pool_idx
            ext_len = len(req.cur_chunk_tokens)
            if ext_len == 0:
                saved_hid = self.state_pool.working_last_hidden[r_idx]
                assert saved_hid is not None
                cached_logits = self.model.lm_head(self.model.norm(saved_hid))
                tok_0 = self._sample_one(cached_logits[0], req)
                accepted_per_req.append([tok_0])
                last_pos = req.cur_seq_len - 1
                next_draft = self._run_mtp_for_req(
                    req_idx=r_idx,
                    req=req,
                    main_hidden=saved_hid,
                    next_tokens=[tok_0],
                    start_pos=last_pos,
                    out_locs=[req_to_token_table[r_idx][last_pos]],
                    propose_draft=True,
                    req_to_token_table=req_to_token_table,
                )
                assert next_draft is not None
                req.pending_draft_token = next_draft
                mtp_drafts.append(next_draft)
                continue

            req_logits = selected_logits[l_start:l_end]
            req_hidden = main_all_hidden[offset : offset + ext_len]
            offset += ext_len

            if req.cur_is_mtp_verify:
                assert ext_len == 2 and req.pending_draft_token is not None
                draft_tok = req.pending_draft_token
                target_1 = self._sample_one(req_logits[0], req)
                stops_on_first = req.is_stop_token(target_1) or (
                    len(req.output_ids) + 1 >= req.max_new_tokens
                )

                if target_1 == draft_tok and not stops_on_first:
                    saved_linear_states.pop(r_idx, None)
                    self.state_pool.working_last_hidden[r_idx] = (
                        req_hidden[-1:].detach().clone()
                    )
                    bonus_2 = self._sample_one(req_logits[1], req)
                    accepted_per_req.append([target_1, bonus_2])
                    # 两个 Token 均有效：将 [draft_tok, bonus_2] 喂给 MTP 填充缓冲并生成下一草稿
                    next_draft = self._run_mtp_for_req(
                        req_idx=r_idx,
                        req=req,
                        main_hidden=req_hidden,
                        next_tokens=[draft_tok, bonus_2],
                        start_pos=req.cur_start_pos,
                        out_locs=req_to_token_table[r_idx][
                            req.cur_start_pos : req.cur_seq_len
                        ],
                        propose_draft=True,
                        req_to_token_table=req_to_token_table,
                    )
                    assert next_draft is not None
                    req.pending_draft_token = next_draft
                    mtp_drafts.append(next_draft)
                else:
                    # 草稿被拒绝，或第 1 个 Token 即触发停止条件（如 EOS）：
                    # 释放第 2 个 KV 槽位并精确回滚线性状态至单步，防止多算的第 2 步状态污染 RadixCache 快照
                    accepted_per_req.append([target_1])
                    rejected_slot = req.out_cache_loc[1]
                    token_to_kv_pool.free([rejected_slot])
                    self.free_mtp_slots([rejected_slot])
                    req_to_token_pool.write(r_idx, req.cur_start_pos + 1, [-1])
                    self.invalidate_req_synced_len(r_idx, req.cur_start_pos + 1)
                    self.req_to_token_tensor[r_idx, req.cur_start_pos + 1] = -1

                    saved_conv, saved_ssm = saved_linear_states.pop(r_idx)
                    self.cache_pool.conv_state[:, r_idx].copy_(saved_conv)
                    self.cache_pool.ssm_state[:, r_idx].copy_(saved_ssm)
                    del saved_conv, saved_ssm

                    # 用真实有效的第 1 个 Token 重算 1 步以恢复准确的线性状态与隐状态
                    single_batch = ForwardBatch(
                        batch_size=1,
                        req_pool_indices=torch.tensor(
                            [r_idx], dtype=torch.long, device=self.device
                        ),
                        seq_lens=torch.tensor(
                            [req.cur_start_pos + 1], dtype=torch.long, device=self.device
                        ),
                        prefix_lens=torch.tensor(
                            [req.cur_start_pos], dtype=torch.long, device=self.device
                        ),
                        extend_lens=[1],
                        out_cache_loc=torch.tensor(
                            [req.out_cache_loc[0]], dtype=torch.long, device=self.device
                        ),
                        req_to_token=self.req_to_token_tensor,
                        is_prefill=False,
                        max_seq_len=req.cur_start_pos + 1,
                        max_extend_len=1,
                        extend_lens_tensor=torch.ones(
                            1, dtype=torch.long, device=self.device
                        ),
                        req_pool_indices_list=[r_idx],
                    )
                    self.model(
                        input_ids=torch.tensor(
                            [req.cur_chunk_tokens[0]],
                            dtype=torch.long,
                            device=self.device,
                        ),
                        positions=torch.tensor(
                            [req.cur_start_pos], dtype=torch.long, device=self.device
                        ),
                        cache_pool=self.cache_pool,
                        forward_batch=single_batch,
                        logits_indices=torch.empty(
                            0, dtype=torch.long, device=self.device
                        ),
                    )
                    assert self.model._last_token_hidden_states is not None
                    self.state_pool.working_last_hidden[r_idx] = (
                        self.model._last_token_hidden_states.detach().clone()
                    )
                    if stops_on_first:
                        self._run_mtp_for_req(
                            req_idx=r_idx,
                            req=req,
                            main_hidden=self.model._last_token_hidden_states,
                            next_tokens=[target_1],
                            start_pos=req.cur_start_pos,
                            out_locs=[req.out_cache_loc[0]],
                            propose_draft=False,
                            req_to_token_table=req_to_token_table,
                        )
                        req.pending_draft_token = None
                    else:
                        next_draft = self._run_mtp_for_req(
                            req_idx=r_idx,
                            req=req,
                            main_hidden=self.model._last_token_hidden_states,
                            next_tokens=[target_1],
                            start_pos=req.cur_start_pos,
                            out_locs=[req.out_cache_loc[0]],
                            propose_draft=True,
                            req_to_token_table=req_to_token_table,
                        )
                        assert next_draft is not None
                        req.pending_draft_token = next_draft
                        mtp_drafts.append(next_draft)
            elif not req.is_prefilled and not req.is_prefill_complete:
                # 中间 Prefill 分块：无需采样 Logits，使用已知的下一分块 Prompt Token 预填充 mtp_cache_pool
                self.state_pool.working_last_hidden[r_idx] = (
                    req_hidden[-1:].detach().clone()
                )
                accepted_per_req.append([])
                shifted_next = req.prompt_ids[
                    req.cur_start_pos + 1 : req.cur_seq_len + 1
                ]
                self._run_mtp_for_req(
                    req_idx=r_idx,
                    req=req,
                    main_hidden=req_hidden,
                    next_tokens=shifted_next,
                    start_pos=req.cur_start_pos,
                    out_locs=req_to_token_table[r_idx][
                        req.cur_start_pos : req.cur_seq_len
                    ],
                    propose_draft=False,
                    req_to_token_table=req_to_token_table,
                )
                req.pending_draft_token = None
            else:
                self.state_pool.working_last_hidden[r_idx] = (
                    req_hidden[-1:].detach().clone()
                )
                tok_0 = self._sample_one(req_logits[0], req)
                accepted_per_req.append([tok_0])
                if not req.is_prefilled:
                    shifted_next = (
                        req.prompt_ids[req.cur_start_pos + 1 : req.cur_seq_len]
                        + [tok_0]
                    )
                else:
                    shifted_next = [tok_0]
                next_draft = self._run_mtp_for_req(
                    req_idx=r_idx,
                    req=req,
                    main_hidden=req_hidden,
                    next_tokens=shifted_next,
                    start_pos=req.cur_start_pos,
                    out_locs=req_to_token_table[r_idx][
                        req.cur_start_pos : req.cur_seq_len
                    ],
                    propose_draft=True,
                    req_to_token_table=req_to_token_table,
                )
                assert next_draft is not None
                req.pending_draft_token = next_draft
                mtp_drafts.append(next_draft)

        self.last_mtp_draft_tokens = mtp_drafts
        return accepted_per_req

    def _run_mtp_for_req(
        self,
        req_idx: int,
        req: Request,
        main_hidden: torch.Tensor,
        next_tokens: List[int],
        start_pos: int,
        out_locs: List[int],
        propose_draft: bool,
        req_to_token_table: List[List[int]],
    ) -> Optional[int]:
        """在专属 `mtp_cache_pool` 中为单个请求前向填充位置 KV 并可选采样下一草稿 Token。"""
        assert self.mtp_cache_pool is not None
        # 仅当本请求上次校验后存在其它请求对共享槽位的覆写（写入版本号变化）或前缀推进时，
        # 从 CPU 侧 req_to_token_table 扫描 [0, start_pos) 校准分叉槽位（零 GPU->CPU 同步）
        need_prefix_scan = (
            start_pos > 0
            and bool(req.cur_chunk_tokens)
            and (
                self._mtp_req_checked_epoch[req_idx] != self._mtp_global_write_epoch
                or self._mtp_req_verified_len[req_idx] < start_pos
            )
        )
        if need_prefix_scan:
            full_seq = req.full_token_ids
            prefix_slots = req_to_token_table[req_idx][:start_pos]
            for prev_pos, prev_slot in enumerate(prefix_slots):
                actual_next = full_seq[prev_pos + 1]
                if (
                    prev_slot > 0
                    and prev_slot in self._mtp_slot_hidden
                    and self._mtp_slot_next_tok.get(prev_slot) != actual_next
                ):
                    fix_batch = ForwardBatch(
                        batch_size=1,
                        req_pool_indices=torch.tensor(
                            [req_idx], dtype=torch.long, device=self.device
                        ),
                        seq_lens=torch.tensor(
                            [prev_pos + 1], dtype=torch.long, device=self.device
                        ),
                        prefix_lens=torch.tensor(
                            [prev_pos], dtype=torch.long, device=self.device
                        ),
                        extend_lens=[1],
                        out_cache_loc=torch.tensor(
                            [prev_slot], dtype=torch.long, device=self.device
                        ),
                        req_to_token=self.req_to_token_tensor,
                        is_prefill=False,
                        max_seq_len=prev_pos + 1,
                        max_extend_len=1,
                        extend_lens_tensor=torch.ones(
                            1, dtype=torch.long, device=self.device
                        ),
                        req_pool_indices_list=[req_idx],
                    )
                    self.model.forward_mtp(
                        next_token_ids=torch.tensor(
                            [actual_next], dtype=torch.long, device=self.device
                        ),
                        positions=torch.tensor(
                            [prev_pos], dtype=torch.long, device=self.device
                        ),
                        mtp_cache_pool=self.mtp_cache_pool,
                        forward_batch=fix_batch,
                        main_hidden_states=self._mtp_slot_hidden[prev_slot],
                        return_logits=False,
                    )
                    self._mtp_slot_next_tok[prev_slot] = actual_next
                    self._mtp_global_write_epoch += 1

        ext_len = len(next_tokens)
        for i, (slot, n_tok) in enumerate(zip(out_locs, next_tokens)):
            prev_tok = self._mtp_slot_next_tok.get(slot)
            if prev_tok is not None and prev_tok != n_tok:
                self._mtp_global_write_epoch += 1
            if (
                self._mtp_hidden_buffer is not None
                and 0 <= slot < self._mtp_hidden_buffer.shape[0]
            ):
                self._mtp_hidden_buffer[slot].copy_(main_hidden[i])
                self._mtp_slot_hidden[slot] = self._mtp_hidden_buffer[slot : slot + 1]
            else:
                self._mtp_slot_hidden[slot] = main_hidden[i : i + 1].detach().clone()
            self._mtp_slot_next_tok[slot] = n_tok

        end_pos = start_pos + ext_len
        self._mtp_req_checked_epoch[req_idx] = self._mtp_global_write_epoch
        self._mtp_req_verified_len[req_idx] = end_pos

        mtp_batch = ForwardBatch(
            batch_size=1,
            req_pool_indices=torch.tensor(
                [req_idx], dtype=torch.long, device=self.device
            ),
            seq_lens=torch.tensor([end_pos], dtype=torch.long, device=self.device),
            prefix_lens=torch.tensor(
                [start_pos], dtype=torch.long, device=self.device
            ),
            extend_lens=[ext_len],
            out_cache_loc=torch.tensor(out_locs, dtype=torch.long, device=self.device),
            req_to_token=self.req_to_token_tensor,
            is_prefill=ext_len > 1,
            max_seq_len=end_pos,
            max_extend_len=ext_len,
            extend_lens_tensor=torch.tensor(
                [ext_len], dtype=torch.long, device=self.device
            ),
            req_pool_indices_list=[req_idx],
        )
        mtp_logits = self.model.forward_mtp(
            next_token_ids=torch.tensor(
                next_tokens, dtype=torch.long, device=self.device
            ),
            positions=torch.arange(
                start_pos, end_pos, dtype=torch.long, device=self.device
            ),
            mtp_cache_pool=self.mtp_cache_pool,
            forward_batch=mtp_batch,
            main_hidden_states=main_hidden,
            return_logits=propose_draft,
        )
        if not propose_draft:
            return None
        return self._sample_one(mtp_logits[0], req)

    @torch.inference_mode()
    def propose_mtp_draft_tokens(
        self,
        batch_reqs: List[Request],
        sampled_token_ids: List[int],
        forward_batch: ForwardBatch,
        req_to_token_table: List[List[int]],
    ) -> List[int]:
        """使用 MTP 预测头与专属 `mtp_cache_pool` 填充每个请求当前片段的 MTP KV，并对已完成 Prefill 的请求预测投机草稿 Token。"""
        assert self.mtp_cache_pool is not None
        main_all_hidden = (
            self.model._last_hidden_states
            if forward_batch.batch_size > 0
            else torch.empty(
                (0, self.config.hidden_size), dtype=self.dtype, device=self.device
            )
        )
        assert main_all_hidden is not None

        drafts: List[int] = []
        offset = 0
        for req, tok_0 in zip(batch_reqs, sampled_token_ids):
            assert req.req_pool_idx is not None
            r_idx = req.req_pool_idx
            ext_len = len(req.cur_chunk_tokens)
            if ext_len == 0:
                saved_hid = self.state_pool.working_last_hidden[r_idx]
                assert saved_hid is not None
                last_pos = req.cur_seq_len - 1
                next_draft = self._run_mtp_for_req(
                    req_idx=r_idx,
                    req=req,
                    main_hidden=saved_hid,
                    next_tokens=[tok_0],
                    start_pos=last_pos,
                    out_locs=[req_to_token_table[r_idx][last_pos]],
                    propose_draft=True,
                    req_to_token_table=req_to_token_table,
                )
                assert next_draft is not None
                req.pending_draft_token = next_draft
                drafts.append(next_draft)
                continue
            req_hidden = main_all_hidden[offset : offset + ext_len]
            offset += ext_len
            real_out_locs = req_to_token_table[r_idx][
                req.cur_start_pos : req.cur_seq_len
            ]

            if not req.is_prefilled and not req.is_prefill_complete:
                shifted_next = req.prompt_ids[
                    req.cur_start_pos + 1 : req.cur_seq_len + 1
                ]
                self._run_mtp_for_req(
                    req_idx=r_idx,
                    req=req,
                    main_hidden=req_hidden,
                    next_tokens=shifted_next,
                    start_pos=req.cur_start_pos,
                    out_locs=real_out_locs,
                    propose_draft=False,
                    req_to_token_table=req_to_token_table,
                )
                req.pending_draft_token = None
            else:
                if not req.is_prefilled:
                    shifted_next = (
                        req.prompt_ids[req.cur_start_pos + 1 : req.cur_seq_len]
                        + [tok_0]
                    )
                else:
                    shifted_next = [tok_0]
                next_draft = self._run_mtp_for_req(
                    req_idx=r_idx,
                    req=req,
                    main_hidden=req_hidden,
                    next_tokens=shifted_next,
                    start_pos=req.cur_start_pos,
                    out_locs=real_out_locs,
                    propose_draft=True,
                    req_to_token_table=req_to_token_table,
                )
                assert next_draft is not None
                req.pending_draft_token = next_draft
                drafts.append(next_draft)
        return drafts

    def _broadcast_token_id(self, token_id: int) -> int:
        if self.tp_size <= 1 or not (dist.is_available() and dist.is_initialized()):
            return token_id
        bcast_dev = (
            self.device
            if (self.tp_backend == "nccl" and str(self.device).startswith("cuda"))
            else "cpu"
        )
        tok_tensor = torch.tensor([token_id], dtype=torch.long, device=bcast_dev)
        dist.broadcast(tok_tensor, src=0, group=self.tp_group)
        return int(tok_tensor.item())

    def _sample_one_local(self, req_logits: torch.Tensor, req: Request) -> int:
        if req.temperature <= 1e-5:
            return int(torch.argmax(req_logits, dim=-1).item())
        scaled = req_logits.float() / req.temperature
        if 0.0 < req.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_remove = (cumulative_probs - sorted_probs) >= req.top_p
            sorted_probs = sorted_probs.masked_fill(sorted_remove, 0.0)
            sampled_pos = int(torch.multinomial(sorted_probs, num_samples=1).item())
            return int(sorted_indices[sampled_pos].item())
        probs = torch.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def _sample_one(self, req_logits: torch.Tensor, req: Request) -> int:
        if self.tp_size > 1 and dist.is_available() and dist.is_initialized():
            tok = self._sample_one_local(req_logits, req) if self.tp_rank == 0 else 0
            return self._broadcast_token_id(tok)
        return self._sample_one_local(req_logits, req)

    def _sample(self, logits: torch.Tensor, batch_reqs: List[Request]) -> List[int]:
        return [self._sample_one(logits[i], req) for i, req in enumerate(batch_reqs)]
