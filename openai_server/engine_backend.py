import asyncio
from dataclasses import dataclass
import queue
import threading
from typing import Dict, List, Optional, Sequence
import uuid
import torch

from engine import BatchStrOut, ShutdownSignal, TokenizerManager
from qwen3_8 import estimate_model_memory, format_memory_summary
from .config import ServerConfig
from .protocol import RequestValidationError


@dataclass
class StreamEvent:
    """从引擎后台推送至对应 HTTP 请求协程的增量生成事件。"""

    delta_text: str
    new_token_count: int
    finished: bool
    finish_reason: Optional[str] = None
    error: Optional[str] = None


@dataclass
class RequestHandle:
    """已提交到推理引擎的单个请求句柄。"""

    req_id: str
    prompt_tokens: int
    queue: "asyncio.Queue[StreamEvent]"


class AsyncEngineBackend:
    """
    连接 `aiohttp` 事件循环与三进程 `TokenizerManager` 推理引擎的异步桥接层：
    - 后台守护线程阻塞拉取 `queue_from_detokenizer`；
    - 通过 `loop.call_soon_threadsafe` 将 `BatchStrOut` 路由回各个请求的 `asyncio.Queue`；
    - 自动过滤中间分块占位符 `[chunk_only]`，并支持客户端断开或命中使用者 `stop` 词时异步发送 `AbortReqInput`。
    """

    def __init__(
        self,
        server_config: ServerConfig,
        tokenizer_manager: Optional[TokenizerManager] = None,
    ):
        self.server_config = server_config
        if tokenizer_manager is not None:
            self.tokenizer_manager = tokenizer_manager
        else:
            model_cfg = server_config.load_model_config()
            self.tokenizer_manager = TokenizerManager(
                config=model_cfg,
                max_reqs=server_config.max_reqs,
                max_context_len=server_config.max_context_len,
                max_total_tokens=server_config.max_total_tokens,
                max_snapshots=server_config.max_snapshots,
                chunked_prefill_size=server_config.chunked_prefill_size,
                tokenizer_path=server_config.resolve_tokenizer_path(),
                device=server_config.resolve_device(),
                enable_mtp=server_config.enable_mtp,
                snapshot_interval=server_config.snapshot_interval,
                model_path=server_config.resolve_model_path(),
                dtype=server_config.resolve_dtype(),
                tp_size=server_config.tp_size,
                fp8_mode=server_config.fp8_mode,
                startup_timeout=server_config.startup_timeout,
            )

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._pending: Dict[str, "asyncio.Queue[StreamEvent]"] = {}
        self._stop_event = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._started = False
        self._closing = False

    @property
    def is_ready(self) -> bool:
        return self._started and not self._closing and self._children_alive()

    @property
    def supports_thinking(self) -> bool:
        return self.tokenizer_manager.supports_thinking

    @property
    def chat_stop_token_ids(self) -> List[int]:
        return list(self.tokenizer_manager.chat_stop_token_ids)

    def _children_alive(self) -> bool:
        if not self.tokenizer_manager.all_scheduler_procs_alive():
            return False
        detok = self.tokenizer_manager.detokenizer_proc
        if detok is not None and not detok.is_alive():
            return False
        return True

    def _start_and_wait_sync(self) -> None:
        if hasattr(self.tokenizer_manager, "config"):
            footprint = estimate_model_memory(
                config=self.tokenizer_manager.config,
                max_reqs=self.tokenizer_manager.max_reqs,
                max_total_tokens=self.tokenizer_manager.max_total_tokens,
                max_snapshots=self.tokenizer_manager.max_snapshots,
                dtype=self.tokenizer_manager.dtype or torch.bfloat16,
                enable_mtp=self.tokenizer_manager.enable_mtp,
                tp_size=self.tokenizer_manager.tp_size,
                fp8_mode=self.tokenizer_manager.fp8_mode,
            )
            print(
                format_memory_summary(
                    footprint, device=self.tokenizer_manager.device
                ),
                flush=True,
            )
        special_toks = getattr(self.tokenizer_manager, "special_token_ids", None)
        if special_toks:
            missing_toks = [k for k, v in special_toks.items() if v is None]
            if missing_toks:
                print(
                    f"[Tokenizer Warning] 未在 tokenizer.json 中找到控制标记: {missing_toks}",
                    flush=True,
                )
        self.tokenizer_manager.start_engine_processes()
        self.tokenizer_manager.wait_until_ready(
            timeout=self.server_config.startup_timeout
        )

    async def start(self) -> None:
        if self._started:
            return
        self._closing = False
        self._stop_event.clear()
        self._loop = asyncio.get_running_loop()

        try:
            await asyncio.to_thread(self._start_and_wait_sync)
        except Exception:
            await asyncio.to_thread(self.tokenizer_manager.shutdown)
            raise

        self._started = True
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="OpenAI-Engine-Reader",
            daemon=True,
        )
        self._reader_thread.start()

    def _schedule_fail_all(self, reason: str) -> None:
        if self._loop is not None:
            try:
                self._loop.call_soon_threadsafe(self._fail_all_pending, reason)
            except RuntimeError:
                pass

    def _fail_all_pending(self, reason: str) -> None:
        for req_id, req_queue in list(self._pending.items()):
            req_queue.put_nowait(
                StreamEvent(
                    delta_text="",
                    new_token_count=0,
                    finished=True,
                    finish_reason="abort",
                    error=reason,
                )
            )
            self._pending.pop(req_id, None)
            self.tokenizer_manager.active_req_ids.discard(req_id)

    def _reader_loop(self) -> None:
        q = self.tokenizer_manager.queue_from_detokenizer
        while not self._stop_event.is_set():
            try:
                msg = q.get(timeout=0.05)
            except queue.Empty:
                if not self._stop_event.is_set() and not self._children_alive():
                    self._schedule_fail_all(
                        "Inference engine subprocess exited unexpectedly."
                    )
                    break
                continue
            except (EOFError, OSError):
                if not self._stop_event.is_set():
                    self._schedule_fail_all("Inference engine IPC channel closed.")
                break

            if isinstance(msg, ShutdownSignal):
                break
            if isinstance(msg, BatchStrOut) and self._loop is not None:
                try:
                    self._loop.call_soon_threadsafe(self._dispatch_batch_out, msg)
                except RuntimeError:
                    break

    def _dispatch_batch_out(self, msg: BatchStrOut) -> None:
        n = len(msg.req_ids)
        errors: List[Optional[str]] = (
            msg.errors if len(msg.errors) == n else [None] * n
        )
        tok_counts: List[int] = (
            msg.new_token_counts
            if len(msg.new_token_counts) == n
            else [
                0 if (d == "[chunk_only]" or d == "") else 1
                for d in msg.delta_texts
            ]
        )
        finish_reasons: List[Optional[str]] = (
            msg.finish_reasons if len(msg.finish_reasons) == n else [None] * n
        )

        for req_id, delta, finished, err, tok_count, f_reason in zip(
            msg.req_ids,
            msg.delta_texts,
            msg.finished_flags,
            errors,
            tok_counts,
            finish_reasons,
        ):
            if finished:
                self.tokenizer_manager.active_req_ids.discard(req_id)

            req_queue = self._pending.get(req_id)
            if req_queue is None:
                continue

            clean_delta = delta if tok_count > 0 else ""
            req_queue.put_nowait(
                StreamEvent(
                    delta_text=clean_delta,
                    new_token_count=tok_count,
                    finished=finished,
                    finish_reason=f_reason,
                    error=err,
                )
            )
            if finished:
                self._pending.pop(req_id, None)

    def decode_token_ids(self, token_ids: Sequence[int]) -> str:
        hf_tok = self.tokenizer_manager._hf_tokenizer
        if hf_tok is not None:
            return hf_tok.decode(list(token_ids), skip_special_tokens=False)
        return "".join(
            self.tokenizer_manager.id_to_piece.get(tid, f"<tok_{tid}>")
            for tid in token_ids
        )

    async def submit(
        self,
        prompt_text: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        prompt_ids: Optional[List[int]] = None,
        stop_token_ids: Optional[List[int]] = None,
    ) -> RequestHandle:
        if not self._started or self._closing:
            raise RequestValidationError(
                503,
                "Inference engine is not ready.",
                err_type="server_error",
                code="engine_not_ready",
            )

        req_id = f"req-{uuid.uuid4().hex}"
        req_queue: "asyncio.Queue[StreamEvent]" = asyncio.Queue()
        self._pending[req_id] = req_queue

        try:
            req_msg = self.tokenizer_manager.submit_request(
                req_id=req_id,
                prompt=prompt_text,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                prompt_ids=prompt_ids,
                stop_token_ids=stop_token_ids,
            )
        except Exception as exc:
            self._pending.pop(req_id, None)
            self.tokenizer_manager.active_req_ids.discard(req_id)
            raise RequestValidationError(400, str(exc), param="prompt") from exc

        return RequestHandle(
            req_id=req_id,
            prompt_tokens=len(req_msg.prompt_ids),
            queue=req_queue,
        )

    def abort(self, req_id: str) -> None:
        removed = self._pending.pop(req_id, None)
        if removed is not None and self._started and not self._closing:
            self.tokenizer_manager.abort_request(req_id)

    async def shutdown(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._stop_event.set()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            await asyncio.to_thread(self._reader_thread.join, 2.0)
        self._fail_all_pending("Server is shutting down.")
        if self._started:
            await asyncio.to_thread(self.tokenizer_manager.shutdown)
            self._started = False
