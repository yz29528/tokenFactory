import multiprocessing as mp
from pathlib import Path
import queue
import shutil
import tempfile
import time
from typing import Any, Dict, List, Optional, Union
import torch

from qwen3_8 import Qwen3_8Config
from qwen3_8.fp8_linear import VALID_FP8_MODES
from .detokenizer_manager import DetokenizerManager
from .ipc_messages import (
    AbortReqInput,
    BatchStrOut,
    ShutdownSignal,
    TokenizedReqInput,
)
from .scheduler import Scheduler


class TokenizerManager:
    """
    进程 1 (主进程 TokenizerManager)：
    负责分词、启动 `Scheduler` (带 `chunked_prefill_size` 预算控制) 与 `DetokenizerManager` 子进程，
    并流式接收每个 Step 的混合批次结果。
    """

    def __init__(
        self,
        config: Qwen3_8Config,
        max_reqs: int = 8,
        max_context_len: int = 128,
        max_total_tokens: int = 256,
        max_snapshots: int = 16,
        chunked_prefill_size: int = 4,
        tokenizer_path: Optional[str] = None,
        device: str = "cpu",
        enable_mtp: bool = False,
        snapshot_interval: int = 16,
        model_path: Optional[Union[str, Path]] = None,
        dtype: Optional[torch.dtype] = None,
        tp_size: Optional[int] = None,
        fp8_mode: Optional[str] = None,
        startup_timeout: float = 600.0,
    ):
        if max_context_len < 2:
            raise ValueError(
                f"max_context_len 必须至少为 2（至少容纳 1 个 prompt token + 1 个生成 token），当前为 {max_context_len}"
            )
        resolved_tp_size = tp_size if tp_size is not None else config.tp_size
        resolved_fp8_mode = fp8_mode if fp8_mode is not None else config.fp8_mode
        if resolved_fp8_mode not in VALID_FP8_MODES:
            raise ValueError(
                f"不支持的 fp8_mode='{resolved_fp8_mode}'，可选值: {VALID_FP8_MODES}"
            )
        config.validate_tp(resolved_tp_size)
        if resolved_tp_size > 1 and str(device).startswith("cuda"):
            if str(device) != "cuda":
                raise ValueError(
                    f"tp_size={resolved_tp_size} 多卡并行时 device 必须为 'cuda'，当前为 '{device}'"
                )
            avail_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
            if avail_gpus < resolved_tp_size:
                raise RuntimeError(
                    f"请求 tp_size={resolved_tp_size}，但当前仅检测到 {avail_gpus} 块可用 CUDA GPU！"
                )

        self.config = config
        self.max_reqs = max_reqs
        self.max_context_len = max_context_len
        self.max_total_tokens = max_total_tokens
        self.max_snapshots = max_snapshots
        self.chunked_prefill_size = chunked_prefill_size
        self.tokenizer_path = tokenizer_path
        self.device = device
        self.enable_mtp = enable_mtp
        self.snapshot_interval = snapshot_interval
        self.model_path = model_path
        self.dtype = dtype
        self.tp_size = resolved_tp_size
        self.fp8_mode = resolved_fp8_mode
        self.startup_timeout = startup_timeout

        self._hf_tokenizer: Optional[Any] = None
        self.chat_stop_token_ids: List[int] = []
        self.special_token_ids: Dict[str, Optional[int]] = {}
        self.supports_thinking: bool = False
        if tokenizer_path is not None:
            try:
                from tokenizers import Tokenizer

                self._hf_tokenizer = Tokenizer.from_file(tokenizer_path)
            except ImportError:
                self._hf_tokenizer = None

        if self._hf_tokenizer is not None:
            for tok_name in (
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<tool_call>",
                "</tool_call>",
                "<tool_response>",
                "</tool_response>",
                "<think>",
                "</think>",
            ):
                tid = self._hf_tokenizer.token_to_id(tok_name)
                self.special_token_ids[tok_name] = int(tid) if tid is not None else None

            seen_stops: set[int] = set()
            for tok_str in ("<|im_end|>", "<|endoftext|>", "<eos>"):
                tid = self._hf_tokenizer.token_to_id(tok_str)
                if tid is not None and tid not in seen_stops:
                    seen_stops.add(int(tid))
                    self.chat_stop_token_ids.append(int(tid))
            if (
                config.eos_token_id is not None
                and config.eos_token_id not in seen_stops
            ):
                self.chat_stop_token_ids.append(int(config.eos_token_id))
            self.supports_thinking = (
                self.special_token_ids.get("<think>") is not None
                and self.special_token_ids.get("</think>") is not None
            )

        self.piece_to_id: Dict[str, int] = {}
        self.id_to_piece: Dict[int, str] = {}
        self._pending_vocab_updates: Dict[int, str] = {}
        self._next_vocab_id: int = 100

        self.ctx = mp.get_context("spawn")
        self.queue_to_scheduler: mp.Queue = self.ctx.Queue()
        self.queue_to_detokenizer: mp.Queue = self.ctx.Queue()
        self.queue_from_detokenizer: mp.Queue = self.ctx.Queue()

        self.scheduler_proc: Optional[mp.Process] = None
        self.tp_worker_procs: List[mp.Process] = []
        self._tp_ctrl_queues: List[mp.Queue] = []
        self._tp_store_dir: Optional[str] = None
        self.detokenizer_proc: Optional[mp.Process] = None
        self.ready_event = self.ctx.Event()
        self.active_req_ids: set[str] = set()

    def encode(self, text: str) -> List[int]:
        if self._hf_tokenizer is not None:
            return list(self._hf_tokenizer.encode(text, add_special_tokens=False).ids)
        tokens: List[int] = []
        reserved_ids = {self.config.bos_token_id, self.config.eos_token_id}
        if self.config.pad_token_id is not None:
            reserved_ids.add(self.config.pad_token_id)
        for word in text.strip().split():
            if word not in self.piece_to_id:
                attempts = 0
                while (
                    self._next_vocab_id in self.id_to_piece
                    or self._next_vocab_id in reserved_ids
                ) and attempts < self.config.vocab_size:
                    self._next_vocab_id = (
                        self._next_vocab_id + 1
                    ) % self.config.vocab_size
                    attempts += 1
                tok_id = self._next_vocab_id
                self._next_vocab_id = (self._next_vocab_id + 1) % self.config.vocab_size
                piece = word + " "
                self.piece_to_id[word] = tok_id
                self.id_to_piece[tok_id] = piece
                self._pending_vocab_updates[tok_id] = piece
            tokens.append(self.piece_to_id[word])
        return tokens

    def all_scheduler_procs_alive(self) -> bool:
        """检查全部 Scheduler / TP Worker 子进程是否均处于存活状态。"""
        if self.tp_worker_procs:
            return all(p.is_alive() for p in self.tp_worker_procs)
        if self.scheduler_proc is not None:
            return self.scheduler_proc.is_alive()
        return True

    def _dead_scheduler_proc_name(self) -> Optional[str]:
        if self.tp_worker_procs:
            for p in self.tp_worker_procs:
                if not p.is_alive():
                    return p.name
            return None
        if self.scheduler_proc is not None and not self.scheduler_proc.is_alive():
            return self.scheduler_proc.name
        return None

    def start_engine_processes(self) -> None:
        self.ready_event.clear()
        if self._tp_store_dir is not None:
            shutil.rmtree(self._tp_store_dir, ignore_errors=True)
            self._tp_store_dir = None
        self.tp_worker_procs = []
        self._tp_ctrl_queues = []

        if self.tp_size <= 1:
            self.scheduler_proc = self.ctx.Process(
                target=Scheduler.run_process_loop,
                kwargs={
                    "config": self.config,
                    "in_queue": self.queue_to_scheduler,
                    "out_queue": self.queue_to_detokenizer,
                    "max_reqs": self.max_reqs,
                    "max_context_len": self.max_context_len,
                    "max_total_tokens": self.max_total_tokens,
                    "max_snapshots": self.max_snapshots,
                    "chunked_prefill_size": self.chunked_prefill_size,
                    "device": self.device,
                    "enable_mtp": self.enable_mtp,
                    "snapshot_interval": self.snapshot_interval,
                    "model_path": self.model_path,
                    "dtype": self.dtype,
                    "ready_event": self.ready_event,
                    "fp8_mode": self.fp8_mode,
                    "tp_size": 1,
                    "tp_rank": 0,
                    "startup_timeout": self.startup_timeout,
                },
                name="SGLang-Scheduler-Process",
            )
            self.tp_worker_procs = [self.scheduler_proc]
        else:
            self._tp_store_dir = tempfile.mkdtemp(prefix="tokenfactory_tp_")
            tp_store_path = str(Path(self._tp_store_dir) / "dist_store")
            self._tp_ctrl_queues = [self.ctx.Queue() for _ in range(self.tp_size - 1)]
            for rank in range(self.tp_size):
                proc = self.ctx.Process(
                    target=Scheduler.run_process_loop,
                    kwargs={
                        "config": self.config,
                        "in_queue": self.queue_to_scheduler if rank == 0 else None,
                        "out_queue": self.queue_to_detokenizer if rank == 0 else None,
                        "max_reqs": self.max_reqs,
                        "max_context_len": self.max_context_len,
                        "max_total_tokens": self.max_total_tokens,
                        "max_snapshots": self.max_snapshots,
                        "chunked_prefill_size": self.chunked_prefill_size,
                        "device": self.device,
                        "enable_mtp": self.enable_mtp,
                        "snapshot_interval": self.snapshot_interval,
                        "model_path": self.model_path,
                        "dtype": self.dtype,
                        "ready_event": self.ready_event if rank == 0 else None,
                        "fp8_mode": self.fp8_mode,
                        "tp_size": self.tp_size,
                        "tp_rank": rank,
                        "tp_store_path": tp_store_path,
                        "tp_ctrl_queues": self._tp_ctrl_queues if rank == 0 else None,
                        "tp_ctrl_in_queue": (
                            self._tp_ctrl_queues[rank - 1] if rank > 0 else None
                        ),
                        "startup_timeout": self.startup_timeout,
                    },
                    name=f"SGLang-Scheduler-TP-Rank-{rank}",
                )
                self.tp_worker_procs.append(proc)
            self.scheduler_proc = self.tp_worker_procs[0]

        self.detokenizer_proc = self.ctx.Process(
            target=DetokenizerManager.run_process_loop,
            kwargs={
                "in_queue": self.queue_to_detokenizer,
                "out_queue": self.queue_from_detokenizer,
                "id_to_piece": dict(self.id_to_piece),
                "tokenizer_path": self.tokenizer_path,
            },
            name="SGLang-Detokenizer-Process",
        )
        self._pending_vocab_updates.clear()
        for proc in self.tp_worker_procs:
            proc.start()
        self.detokenizer_proc.start()

    def wait_until_ready(self, timeout: float = 300.0) -> None:
        """阻塞等待 Scheduler 权重加载完成且双子进程（含所有 TP Rank）处于存活就绪状态。"""
        deadline = time.monotonic() + timeout
        while True:
            if self.ready_event.wait(timeout=0.1):
                dead_name = self._dead_scheduler_proc_name()
                if dead_name is not None:
                    raise RuntimeError(
                        f"Scheduler 子进程 ({dead_name}) 在启动/加载模型阶段异常退出！"
                    )
                if (
                    self.detokenizer_proc is not None
                    and not self.detokenizer_proc.is_alive()
                ):
                    raise RuntimeError("DetokenizerManager 子进程在启动阶段异常退出！")
                return
            dead_name = self._dead_scheduler_proc_name()
            if dead_name is not None:
                raise RuntimeError(
                    f"Scheduler 子进程 ({dead_name}) 在启动/加载模型阶段异常退出！"
                )
            if (
                self.detokenizer_proc is not None
                and not self.detokenizer_proc.is_alive()
            ):
                raise RuntimeError("DetokenizerManager 子进程在启动阶段异常退出！")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"等待推理引擎就绪超时（>{timeout:.1f}s）！")

    def submit_request(
        self,
        req_id: str,
        prompt: str,
        max_new_tokens: int = 8,
        temperature: float = 0.0,
        top_p: float = 1.0,
        prompt_ids: Optional[List[int]] = None,
        eos_token_id: Optional[int] = None,
        stop_token_ids: Optional[List[int]] = None,
    ) -> TokenizedReqInput:
        if req_id in self.active_req_ids:
            raise ValueError(f"请求 ID '{req_id}' 当前仍在运行中，请勿重复提交相同的 req_id！")
        resolved_prompt_ids = (
            list(prompt_ids) if prompt_ids is not None else self.encode(prompt)
        )
        if not resolved_prompt_ids:
            raise ValueError(f"请求 {req_id} 分词后为空，无法提交推理！")
        if len(resolved_prompt_ids) >= self.max_context_len:
            resolved_prompt_ids = resolved_prompt_ids[-(self.max_context_len - 1) :]
        if not resolved_prompt_ids:
            raise ValueError(f"请求 {req_id} 截断后为空，无法提交推理！")
        max_allowed_new = max(1, self.max_context_len - len(resolved_prompt_ids))
        clamped_new_tokens = max(1, min(max_new_tokens, max_allowed_new))

        vocab_updates = dict(self._pending_vocab_updates)
        self._pending_vocab_updates.clear()
        req_msg = TokenizedReqInput(
            req_id=req_id,
            prompt_text=prompt,
            prompt_ids=resolved_prompt_ids,
            max_new_tokens=clamped_new_tokens,
            eos_token_id=(
                eos_token_id
                if eos_token_id is not None
                else self.config.eos_token_id
            ),
            temperature=temperature,
            top_p=top_p,
            stop_token_ids=list(stop_token_ids) if stop_token_ids else None,
            vocab_updates=vocab_updates,
        )
        self.active_req_ids.add(req_id)
        self.queue_to_scheduler.put(req_msg)
        return req_msg

    def abort_request(self, req_id: str) -> None:
        """向 Scheduler 异步发送请求中止信号以释放物理槽位。"""
        self.queue_to_scheduler.put(AbortReqInput(req_id=req_id))

    def recv_one_step_output(self, timeout: float = 30.0) -> Optional[BatchStrOut]:
        if not self.active_req_ids:
            return None

        elapsed = 0.0
        poll_interval = 0.1
        msg = None
        while elapsed < timeout:
            try:
                msg = self.queue_from_detokenizer.get(timeout=poll_interval)
                break
            except queue.Empty:
                elapsed += poll_interval
                dead_name = self._dead_scheduler_proc_name()
                if (
                    dead_name is not None
                    and self.queue_from_detokenizer.empty()
                ):
                    raise RuntimeError(f"Scheduler 子进程 ({dead_name}) 已异常退出！")
                if (
                    self.detokenizer_proc is not None
                    and not self.detokenizer_proc.is_alive()
                    and self.queue_from_detokenizer.empty()
                ):
                    raise RuntimeError("DetokenizerManager 子进程已异常退出！")

        if msg is None or isinstance(msg, ShutdownSignal):
            return None

        if isinstance(msg, BatchStrOut):
            for req_id, finished in zip(msg.req_ids, msg.finished_flags):
                if finished and req_id in self.active_req_ids:
                    self.active_req_ids.remove(req_id)
            return msg
        return None

    def shutdown(self) -> None:
        self.queue_to_scheduler.put(ShutdownSignal())
        procs = (
            list(self.tp_worker_procs)
            if self.tp_worker_procs
            else ([self.scheduler_proc] if self.scheduler_proc is not None else [])
        )
        for idx, proc in enumerate(procs):
            if proc.is_alive():
                proc.join(timeout=5.0)
                if proc.is_alive() and idx > 0 and idx - 1 < len(self._tp_ctrl_queues):
                    # 若 Rank 0 未能转发关闭信号，兜底唤醒阻塞在控制队列的 Worker
                    try:
                        self._tp_ctrl_queues[idx - 1].put(ShutdownSignal())
                    except Exception:
                        pass
                    proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=1.0)
        if self.detokenizer_proc is not None and self.detokenizer_proc.is_alive():
            # 若 Scheduler 异常退出未能转发 ShutdownSignal，直接向 Detokenizer 队列补发关闭信号并兜底终止
            self.queue_to_detokenizer.put(ShutdownSignal())
            self.detokenizer_proc.join(timeout=5.0)
            if self.detokenizer_proc.is_alive():
                self.detokenizer_proc.terminate()
                self.detokenizer_proc.join(timeout=1.0)
        if self._tp_store_dir is not None:
            shutil.rmtree(self._tp_store_dir, ignore_errors=True)
            self._tp_store_dir = None
        self.tp_worker_procs.clear()
        self._tp_ctrl_queues.clear()
        self.active_req_ids.clear()
