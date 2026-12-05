from dataclasses import dataclass, field
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .tool_parser import (
    RequestValidationError,
    format_qwen3_5_chat_prompt,
    parse_tool_choice,
    parse_tools,
)

SPECIAL_EOS_STRINGS: Tuple[str, ...] = ("<|im_end|>", "<|endoftext|>")


def openai_error(
    message: str,
    err_type: str = "invalid_request_error",
    param: Optional[str] = None,
    code: Optional[str] = None,
) -> Dict[str, Any]:
    """构造标准 OpenAI 错误 JSON 响应体。"""
    return {
        "error": {
            "message": message,
            "type": err_type,
            "param": param,
            "code": code,
        }
    }


def format_chat_messages(
    messages: Any,
    tools: Sequence[Dict[str, Any]] = (),
    tool_choice: Union[str, Dict[str, Any]] = "auto",
    enable_thinking: Optional[bool] = None,
) -> str:
    """将 OpenAI Chat `messages`（及可选 `tools` / `enable_thinking`）格式化为 Qwen ChatML 提示词。"""
    prompt_text, _ = format_qwen3_5_chat_prompt(
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        enable_thinking=enable_thinking,
    )
    return prompt_text


def parse_stop_sequences(raw_stop: Any) -> List[str]:
    """解析 OpenAI `stop` 参数（支持 None、单个字符串或字符串列表）。"""
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        stops: List[str] = []
        seen = set()
        for item in raw_stop:
            if not isinstance(item, str):
                raise RequestValidationError(
                    400, "'stop' array elements must be strings.", param="stop"
                )
            if item and item not in seen:
                seen.add(item)
                stops.append(item)
        return stops
    raise RequestValidationError(
        400, "'stop' must be a string or a list of strings.", param="stop"
    )


class StopSequenceFilter:
    """
    流式与非流式通用的停止词裁剪器：
    通过保留 `max_stop_len - 1` 长度的尾部前瞻缓冲，保证跨 Token 拆分的停用词不会提前泄漏到输出中。
    """

    def __init__(
        self,
        user_stops: Sequence[str] = (),
        special_stops: Sequence[str] = SPECIAL_EOS_STRINGS,
    ):
        self._user_stops = tuple(s for s in user_stops if s)
        self._special_stops = tuple(s for s in special_stops if s)
        all_stops: List[str] = []
        seen = set()
        for s in (*self._user_stops, *self._special_stops):
            if s not in seen:
                seen.add(s)
                all_stops.append(s)
        self._all_stops = tuple(all_stops)
        self._holdback = max((len(s) for s in self._all_stops), default=1) - 1
        self._buffer = ""
        self._stopped = False
        self.matched_stop: Optional[str] = None
        self.matched_user_stop: bool = False

    def feed(self, delta: str) -> Tuple[str, bool]:
        if self._stopped:
            return "", True
        if delta:
            self._buffer += delta

        earliest_idx: Optional[int] = None
        earliest_seq: Optional[str] = None
        for seq in self._all_stops:
            idx = self._buffer.find(seq)
            if idx != -1 and (
                earliest_idx is None
                or idx < earliest_idx
                or (idx == earliest_idx and len(seq) > len(earliest_seq or ""))
            ):
                earliest_idx = idx
                earliest_seq = seq

        if earliest_idx is not None and earliest_seq is not None:
            emit = self._buffer[:earliest_idx]
            self._buffer = ""
            self._stopped = True
            self.matched_stop = earliest_seq
            self.matched_user_stop = earliest_seq in self._user_stops
            return emit, True

        if self._holdback == 0:
            emit = self._buffer
            self._buffer = ""
            return emit, False

        if len(self._buffer) > self._holdback:
            cut = len(self._buffer) - self._holdback
            emit = self._buffer[:cut]
            self._buffer = self._buffer[cut:]
            return emit, False

        return "", False

    def flush(self, strip_special_eos: bool = False) -> str:
        if self._stopped:
            return ""
        out = self._buffer
        self._buffer = ""
        if strip_special_eos and out:
            changed = True
            while changed:
                changed = False
                for seq in self._special_stops:
                    if out.endswith(seq):
                        out = out[: -len(seq)]
                        changed = True
        return out


@dataclass
class ChatCompletionParams:
    model: str
    prompt_text: str
    max_tokens: int
    temperature: float
    top_p: float
    stream: bool
    include_usage: bool
    stop: List[str] = field(default_factory=list)
    tools: List[Dict[str, Any]] = field(default_factory=list)
    tool_choice: Union[str, Dict[str, Any]] = "none"
    enable_thinking: Optional[bool] = None
    prefill_prefix: str = ""


@dataclass
class CompletionParams:
    model: str
    prompt_text: str
    prompt_ids: Optional[List[int]]
    max_tokens: int
    temperature: float
    top_p: float
    stream: bool
    include_usage: bool
    echo: bool
    stop: List[str] = field(default_factory=list)


def _validate_model_name(body: Dict[str, Any], served_model_name: str) -> str:
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise RequestValidationError(
            400, "'model' is required and must be a non-empty string.", param="model"
        )
    if model != served_model_name:
        raise RequestValidationError(
            404,
            f"The model '{model}' does not exist.",
            param="model",
            code="model_not_found",
        )
    return model


def _validate_common_sampling(
    body: Dict[str, Any], default_max_tokens: int, allow_max_completion_tokens: bool
) -> Tuple[int, float, float, bool, bool, List[str]]:
    n = body.get("n", 1)
    if isinstance(n, bool) or not isinstance(n, int) or n != 1:
        raise RequestValidationError(
            400, "Only 'n=1' is supported.", param="n"
        )

    raw_max = None
    max_param_name = "max_tokens"
    if allow_max_completion_tokens and body.get("max_completion_tokens") is not None:
        raw_max = body.get("max_completion_tokens")
        max_param_name = "max_completion_tokens"
    elif body.get("max_tokens") is not None:
        raw_max = body.get("max_tokens")
        max_param_name = "max_tokens"

    if raw_max is None:
        max_tokens = default_max_tokens
    else:
        if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 1:
            raise RequestValidationError(
                400,
                f"'{max_param_name}' must be an integer >= 1.",
                param=max_param_name,
            )
        max_tokens = raw_max

    raw_temp = body.get("temperature", 1.0)
    if (
        isinstance(raw_temp, bool)
        or not isinstance(raw_temp, (int, float))
        or not (0.0 <= float(raw_temp) <= 2.0)
    ):
        raise RequestValidationError(
            400, "'temperature' must be a number in [0.0, 2.0].", param="temperature"
        )
    temperature = float(raw_temp)

    raw_top_p = body.get("top_p", 1.0)
    if (
        isinstance(raw_top_p, bool)
        or not isinstance(raw_top_p, (int, float))
        or not (0.0 < float(raw_top_p) <= 1.0)
    ):
        raise RequestValidationError(
            400, "'top_p' must be a number in (0.0, 1.0].", param="top_p"
        )
    top_p = float(raw_top_p)

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise RequestValidationError(
            400, "'stream' must be a boolean.", param="stream"
        )

    include_usage = False
    raw_stream_opts = body.get("stream_options")
    if raw_stream_opts is not None:
        if not isinstance(raw_stream_opts, dict):
            raise RequestValidationError(
                400, "'stream_options' must be an object.", param="stream_options"
            )
        raw_inc = raw_stream_opts.get("include_usage", False)
        if not isinstance(raw_inc, bool):
            raise RequestValidationError(
                400,
                "'stream_options.include_usage' must be a boolean.",
                param="stream_options",
            )
        include_usage = raw_inc

    stop = parse_stop_sequences(body.get("stop"))
    return max_tokens, temperature, top_p, stream, include_usage, stop


def parse_chat_completion_request(
    body: Any,
    served_model_name: str,
    default_max_tokens: int,
    default_enable_thinking: Optional[bool] = None,
) -> ChatCompletionParams:
    if not isinstance(body, dict):
        raise RequestValidationError(400, "Request body must be a JSON object.")
    model = _validate_model_name(body, served_model_name)

    parallel_tool_calls = body.get("parallel_tool_calls")
    if parallel_tool_calls is not None and not isinstance(parallel_tool_calls, bool):
        raise RequestValidationError(
            400, "'parallel_tool_calls' must be a boolean.", param="parallel_tool_calls"
        )

    req_thinking: Optional[bool] = None
    if "enable_thinking" in body and body["enable_thinking"] is not None:
        if not isinstance(body["enable_thinking"], bool):
            raise RequestValidationError(
                400, "'enable_thinking' must be a boolean.", param="enable_thinking"
            )
        req_thinking = body["enable_thinking"]

    chat_kwargs = body.get("chat_template_kwargs")
    if chat_kwargs is not None:
        if not isinstance(chat_kwargs, dict):
            raise RequestValidationError(
                400,
                "'chat_template_kwargs' must be an object.",
                param="chat_template_kwargs",
            )
        if "enable_thinking" in chat_kwargs and chat_kwargs["enable_thinking"] is not None:
            if not isinstance(chat_kwargs["enable_thinking"], bool):
                raise RequestValidationError(
                    400,
                    "'chat_template_kwargs.enable_thinking' must be a boolean.",
                    param="chat_template_kwargs",
                )
            if req_thinking is None:
                req_thinking = chat_kwargs["enable_thinking"]

    effective_thinking = (
        req_thinking if req_thinking is not None else default_enable_thinking
    )

    tools = parse_tools(body.get("tools"))
    tool_choice = parse_tool_choice(body.get("tool_choice"), tools)
    prompt_text, prefill_prefix = format_qwen3_5_chat_prompt(
        messages=body.get("messages"),
        tools=tools,
        tool_choice=tool_choice,
        enable_thinking=effective_thinking,
    )
    max_tokens, temperature, top_p, stream, include_usage, stop = (
        _validate_common_sampling(
            body, default_max_tokens=default_max_tokens, allow_max_completion_tokens=True
        )
    )
    return ChatCompletionParams(
        model=model,
        prompt_text=prompt_text,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=stream,
        include_usage=include_usage,
        stop=stop,
        tools=tools,
        tool_choice=tool_choice,
        enable_thinking=effective_thinking,
        prefill_prefix=prefill_prefix,
    )


def parse_completion_request(
    body: Any, served_model_name: str, default_max_tokens: int
) -> CompletionParams:
    if not isinstance(body, dict):
        raise RequestValidationError(400, "Request body must be a JSON object.")
    model = _validate_model_name(body, served_model_name)

    raw_prompt = body.get("prompt")
    prompt_text = ""
    prompt_ids: Optional[List[int]] = None
    if isinstance(raw_prompt, str):
        if not raw_prompt:
            raise RequestValidationError(
                400, "'prompt' must not be empty.", param="prompt"
            )
        prompt_text = raw_prompt
    elif isinstance(raw_prompt, list):
        if not raw_prompt:
            raise RequestValidationError(
                400, "'prompt' must not be empty.", param="prompt"
            )
        if all(isinstance(x, str) for x in raw_prompt):
            if len(raw_prompt) != 1 or not raw_prompt[0]:
                raise RequestValidationError(
                    400,
                    "Only a single non-empty string prompt is supported.",
                    param="prompt",
                )
            prompt_text = raw_prompt[0]
        elif all(isinstance(x, int) and not isinstance(x, bool) for x in raw_prompt):
            prompt_ids = list(raw_prompt)
        else:
            raise RequestValidationError(
                400,
                "'prompt' must be a string, a single-element list of strings, or a list of token IDs.",
                param="prompt",
            )
    else:
        raise RequestValidationError(
            400,
            "'prompt' is required and must be a string or a list of token IDs.",
            param="prompt",
        )

    echo = body.get("echo", False)
    if not isinstance(echo, bool):
        raise RequestValidationError(400, "'echo' must be a boolean.", param="echo")

    max_tokens, temperature, top_p, stream, include_usage, stop = (
        _validate_common_sampling(
            body,
            default_max_tokens=default_max_tokens,
            allow_max_completion_tokens=False,
        )
    )
    return CompletionParams(
        model=model,
        prompt_text=prompt_text,
        prompt_ids=prompt_ids,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=stream,
        include_usage=include_usage,
        echo=echo,
        stop=stop,
    )


def build_model_object(model_id: str, created: int, max_model_len: int) -> Dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "created": created,
        "owned_by": "tokenFactory",
        "root": model_id,
        "max_model_len": max_model_len,
    }


def build_models_list_response(
    model_id: str, created: int, max_model_len: int
) -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [build_model_object(model_id, created, max_model_len)],
    }


def build_chat_completion_response(
    completion_id: str,
    model: str,
    content: Optional[str],
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
    created: Optional[int] = None,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    reasoning_content: Optional[str] = None,
) -> Dict[str, Any]:
    message: Dict[str, Any] = {
        "role": "assistant",
        "content": None if (tool_calls and not content) else content,
    }
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    if tool_calls:
        message["tool_calls"] = tool_calls

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created if created is not None else int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def build_chat_completion_chunk(
    completion_id: str,
    model: str,
    created: int,
    delta: Optional[Dict[str, Any]] = None,
    finish_reason: Optional[str] = None,
    choices_override: Optional[List[Dict[str, Any]]] = None,
    usage: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    choices = (
        choices_override
        if choices_override is not None
        else [
            {
                "index": 0,
                "delta": delta if delta is not None else {},
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ]
    )
    payload: Dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": choices,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def build_completion_response(
    completion_id: str,
    model: str,
    text: str,
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
    created: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created if created is not None else int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def build_completion_chunk(
    completion_id: str,
    model: str,
    created: int,
    text: str = "",
    finish_reason: Optional[str] = None,
    choices_override: Optional[List[Dict[str, Any]]] = None,
    usage: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    choices = (
        choices_override
        if choices_override is not None
        else [
            {
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ]
    )
    payload: Dict[str, Any] = {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": choices,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def format_sse_data(payload: Union[Dict[str, Any], str]) -> bytes:
    if isinstance(payload, str):
        return f"data: {payload}\n\n".encode("utf-8")
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
