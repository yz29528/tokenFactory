from collections import OrderedDict
import copy
from dataclasses import dataclass, field
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid

from aiohttp import web

from .engine_backend import AsyncEngineBackend, RequestHandle
from .protocol import (
    StopSequenceFilter,
    _validate_model_name,
    openai_error,
    parse_stop_sequences,
)
from .tool_parser import (
    RequestValidationError,
    StreamDelta,
    StreamingChatOutputParser,
    format_qwen3_5_chat_prompt,
    parse_assistant_output,
)

VALID_RESPONSES_ROLES = {"user", "assistant", "system", "developer"}
VALID_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh"}


@dataclass
class StoredResponse:
    """持久化于内存 `ResponseStore` 中的单次 Response 记录及累加上下文。"""

    response: Dict[str, Any]
    input_items: List[Dict[str, Any]]
    history_items: List[Dict[str, Any]]


class ResponseStore:
    """有界内存 Response 存储，支持 `previous_response_id` 状态链、`GET/DELETE` 与 `item_reference` 解析。"""

    def __init__(self, max_entries: int = 500):
        self._max_entries = max(1, int(max_entries))
        self._responses: "OrderedDict[str, StoredResponse]" = OrderedDict()
        self._item_by_id: Dict[str, Dict[str, Any]] = {}

    def _index_stored_items(self, stored: StoredResponse) -> None:
        for group in (
            stored.history_items,
            stored.input_items,
            stored.response.get("output", []),
        ):
            for item in group:
                if isinstance(item, dict):
                    item_id = item.get("id")
                    if isinstance(item_id, str) and item_id:
                        self._item_by_id[item_id] = item

    def _rebuild_item_index(self) -> None:
        self._item_by_id.clear()
        for stored in self._responses.values():
            self._index_stored_items(stored)

    def save(self, response_id: str, stored: StoredResponse) -> None:
        stored_copy = StoredResponse(
            response=copy.deepcopy(stored.response),
            input_items=copy.deepcopy(stored.input_items),
            history_items=copy.deepcopy(stored.history_items),
        )
        existed = response_id in self._responses
        self._responses[response_id] = stored_copy
        self._responses.move_to_end(response_id)

        evicted = False
        while len(self._responses) > self._max_entries:
            self._responses.popitem(last=False)
            evicted = True

        if existed or evicted:
            self._rebuild_item_index()
        else:
            self._index_stored_items(stored_copy)

    def get(self, response_id: str) -> Optional[StoredResponse]:
        stored = self._responses.get(response_id)
        if stored is None:
            return None
        return StoredResponse(
            response=copy.deepcopy(stored.response),
            input_items=copy.deepcopy(stored.input_items),
            history_items=copy.deepcopy(stored.history_items),
        )

    def delete(self, response_id: str) -> bool:
        removed = self._responses.pop(response_id, None)
        if removed is None:
            return False
        self._rebuild_item_index()
        return True

    def get_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        item = self._item_by_id.get(item_id)
        return copy.deepcopy(item) if item is not None else None


def parse_responses_tools(
    raw_tools: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    校验并解析 OpenAI Responses API `tools` 定义，返回 `(chat_tools, echo_tools)`。
    主格式为 Responses API 扁平 `function` 工具，同时防御性兼容 Chat Completions 嵌套写法。
    """
    if raw_tools is None:
        return [], []
    if not isinstance(raw_tools, list):
        raise RequestValidationError(400, "'tools' must be a list.", param="tools")

    chat_tools: List[Dict[str, Any]] = []
    echo_tools: List[Dict[str, Any]] = []

    for idx, tool in enumerate(raw_tools):
        if not isinstance(tool, dict):
            raise RequestValidationError(
                400, f"tools[{idx}] must be an object.", param="tools"
            )
        tool_type = tool.get("type")
        if tool_type != "function":
            raise RequestValidationError(
                400,
                f"Unsupported tool type '{tool_type}' at tools[{idx}]; only 'function' tools are supported.",
                param="tools",
            )

        # 优先按扁平 Responses 格式读取，必要时回退到 nested `function` 对象
        source = tool
        if tool.get("name") is None and isinstance(tool.get("function"), dict):
            source = tool["function"]

        name = source.get("name")
        if not isinstance(name, str) or not name.strip():
            raise RequestValidationError(
                400, f"tools[{idx}].name must be a non-empty string.", param="tools"
            )
        description = source.get("description")
        if description is not None and not isinstance(description, str):
            raise RequestValidationError(
                400, f"tools[{idx}].description must be a string.", param="tools"
            )
        parameters = source.get("parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise RequestValidationError(
                400, f"tools[{idx}].parameters must be an object.", param="tools"
            )
        strict = source.get("strict")
        if strict is not None and not isinstance(strict, bool):
            raise RequestValidationError(
                400, f"tools[{idx}].strict must be a boolean.", param="tools"
            )

        fn_copy: Dict[str, Any] = {"name": name}
        if description is not None:
            fn_copy["description"] = description
        if parameters is not None:
            fn_copy["parameters"] = copy.deepcopy(parameters)
        chat_tools.append({"type": "function", "function": fn_copy})

        echo_tool: Dict[str, Any] = {
            "type": "function",
            "name": name,
            "description": description,
            "parameters": (
                copy.deepcopy(parameters)
                if parameters is not None
                else {"type": "object", "properties": {}}
            ),
            "strict": strict,
        }
        echo_tools.append(echo_tool)

    return chat_tools, echo_tools


def parse_responses_tool_choice(
    raw_choice: Any, chat_tools: Sequence[Dict[str, Any]]
) -> Tuple[Union[str, Dict[str, Any]], Union[str, Dict[str, Any]]]:
    """校验 Responses API `tool_choice`，返回 `(chat_tool_choice, echo_tool_choice)`。"""
    if raw_choice is None:
        return ("auto" if chat_tools else "none"), "auto"

    if isinstance(raw_choice, str):
        if raw_choice not in {"auto", "none", "required"}:
            raise RequestValidationError(
                400,
                "'tool_choice' must be one of 'auto', 'none', 'required', or a function object.",
                param="tool_choice",
            )
        if raw_choice == "required" and not chat_tools:
            raise RequestValidationError(
                400,
                "'tool_choice=required' requires non-empty 'tools'.",
                param="tool_choice",
            )
        return raw_choice, raw_choice

    if isinstance(raw_choice, dict):
        if raw_choice.get("type") != "function":
            raise RequestValidationError(
                400,
                "'tool_choice' object must have type='function'.",
                param="tool_choice",
            )
        fn_name = raw_choice.get("name")
        if fn_name is None and isinstance(raw_choice.get("function"), dict):
            fn_name = raw_choice["function"].get("name")
        if not isinstance(fn_name, str) or not fn_name.strip():
            raise RequestValidationError(
                400,
                "'tool_choice.name' must be a non-empty string.",
                param="tool_choice",
            )
        known_names = {t["function"]["name"] for t in chat_tools}
        if fn_name not in known_names:
            raise RequestValidationError(
                400,
                f"Function '{fn_name}' in 'tool_choice' was not found in 'tools'.",
                param="tool_choice",
            )
        return (
            {"type": "function", "function": {"name": fn_name}},
            {"type": "function", "name": fn_name},
        )

    raise RequestValidationError(
        400,
        "'tool_choice' must be a string or a function selection object.",
        param="tool_choice",
    )


def _normalize_message_content_parts(
    content: Any, role: str, idx: int
) -> List[Dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        part_type = "output_text" if role == "assistant" else "input_text"
        return [{"type": part_type, "text": content}]
    if isinstance(content, list):
        parts: List[Dict[str, Any]] = []
        for p_idx, part in enumerate(content):
            if not isinstance(part, dict):
                raise RequestValidationError(
                    400,
                    f"input[{idx}].content[{p_idx}] must be an object.",
                    param="input",
                )
            pt = part.get("type")
            if pt in {"input_text", "output_text", "text"}:
                text_val = part.get("text")
                if not isinstance(text_val, str):
                    raise RequestValidationError(
                        400,
                        f"input[{idx}].content[{p_idx}].text must be a string.",
                        param="input",
                    )
                parts.append({"type": pt, "text": text_val})
            elif pt == "refusal":
                ref_val = part.get("refusal")
                if not isinstance(ref_val, str):
                    raise RequestValidationError(
                        400,
                        f"input[{idx}].content[{p_idx}].refusal must be a string.",
                        param="input",
                    )
                parts.append({"type": "refusal", "refusal": ref_val})
            else:
                raise RequestValidationError(
                    400,
                    f"Unsupported content part type '{pt}' at input[{idx}].content[{p_idx}].",
                    param="input",
                )
        return parts
    raise RequestValidationError(
        400,
        f"input[{idx}].content must be a string or an array of content parts.",
        param="input",
    )


def normalize_responses_input(
    raw_input: Any, store: Optional[ResponseStore] = None
) -> List[Dict[str, Any]]:
    """校验并将 Responses API `input`（字符串或 Item 列表）规范化为结构化 Item 列表。"""
    if isinstance(raw_input, str):
        if not raw_input:
            raise RequestValidationError(
                400, "'input' must not be empty.", param="input"
            )
        return [
            {
                "id": f"msg_{uuid.uuid4().hex[:24]}",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": raw_input}],
            }
        ]

    if not isinstance(raw_input, list) or not raw_input:
        raise RequestValidationError(
            400,
            "'input' must be a non-empty string or a non-empty list of input items.",
            param="input",
        )

    normalized: List[Dict[str, Any]] = []
    for idx, raw_item in enumerate(raw_input):
        if not isinstance(raw_item, dict):
            raise RequestValidationError(
                400, f"input[{idx}] must be an object.", param="input"
            )
        item_type = raw_item.get("type")

        if item_type == "item_reference":
            ref_id = raw_item.get("id")
            if not isinstance(ref_id, str) or not ref_id.strip():
                raise RequestValidationError(
                    400,
                    f"input[{idx}].id must be a non-empty string for 'item_reference'.",
                    param="input",
                )
            resolved = store.get_item(ref_id) if store is not None else None
            if resolved is None:
                raise RequestValidationError(
                    400,
                    f"Referenced item '{ref_id}' at input[{idx}] was not found.",
                    param="input",
                    code="item_not_found",
                )
            normalized.append(resolved)
            continue

        if item_type == "message" or (item_type is None and "role" in raw_item):
            role = raw_item.get("role")
            if not isinstance(role, str) or role not in VALID_RESPONSES_ROLES:
                raise RequestValidationError(
                    400,
                    f"input[{idx}].role must be one of {sorted(VALID_RESPONSES_ROLES)}.",
                    param="input",
                )
            parts = _normalize_message_content_parts(raw_item.get("content"), role, idx)
            raw_id = raw_item.get("id")
            item_id = (
                raw_id
                if isinstance(raw_id, str) and raw_id.strip()
                else f"msg_{uuid.uuid4().hex[:24]}"
            )
            normalized.append(
                {
                    "id": item_id,
                    "type": "message",
                    "role": role,
                    "content": parts,
                }
            )
            continue

        if item_type == "function_call":
            name = raw_item.get("name")
            if not isinstance(name, str) or not name.strip():
                raise RequestValidationError(
                    400,
                    f"input[{idx}].name must be a non-empty string.",
                    param="input",
                )
            call_id = raw_item.get("call_id") or raw_item.get("id")
            if not isinstance(call_id, str) or not call_id.strip():
                raise RequestValidationError(
                    400,
                    f"input[{idx}].call_id must be a non-empty string.",
                    param="input",
                )
            raw_args = raw_item.get("arguments")
            if raw_args is None:
                args_str = "{}"
            elif isinstance(raw_args, str):
                args_str = raw_args
            elif isinstance(raw_args, dict):
                args_str = json.dumps(raw_args, ensure_ascii=False)
            else:
                raise RequestValidationError(
                    400,
                    f"input[{idx}].arguments must be a string or object.",
                    param="input",
                )
            raw_id = raw_item.get("id")
            item_id = (
                raw_id
                if isinstance(raw_id, str) and raw_id.strip()
                else f"fc_{uuid.uuid4().hex[:24]}"
            )
            normalized.append(
                {
                    "id": item_id,
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": args_str,
                }
            )
            continue

        if item_type == "function_call_output":
            call_id = raw_item.get("call_id")
            if not isinstance(call_id, str) or not call_id.strip():
                raise RequestValidationError(
                    400,
                    f"input[{idx}].call_id must be a non-empty string.",
                    param="input",
                )
            raw_out = raw_item.get("output")
            if raw_out is None:
                out_str = ""
            elif isinstance(raw_out, str):
                out_str = raw_out
            elif isinstance(raw_out, list):
                text_parts: List[str] = []
                all_text = True
                for elem in raw_out:
                    if (
                        isinstance(elem, dict)
                        and elem.get("type") in {"input_text", "output_text", "text"}
                        and isinstance(elem.get("text"), str)
                    ):
                        text_parts.append(elem["text"])
                    else:
                        all_text = False
                        break
                if all_text:
                    out_str = "".join(text_parts)
                else:
                    try:
                        out_str = json.dumps(raw_out, ensure_ascii=False)
                    except TypeError as exc:
                        raise RequestValidationError(
                            400,
                            f"input[{idx}].output must be JSON-serializable: {exc}",
                            param="input",
                        ) from exc
            else:
                try:
                    out_str = json.dumps(raw_out, ensure_ascii=False)
                except TypeError as exc:
                    raise RequestValidationError(
                        400,
                        f"input[{idx}].output must be JSON-serializable: {exc}",
                        param="input",
                    ) from exc

            raw_id = raw_item.get("id")
            item_id = (
                raw_id
                if isinstance(raw_id, str) and raw_id.strip()
                else f"fco_{uuid.uuid4().hex[:24]}"
            )
            normalized.append(
                {
                    "id": item_id,
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": out_str,
                }
            )
            continue

        if item_type == "reasoning":
            rs_copy = copy.deepcopy(raw_item)
            raw_id = rs_copy.get("id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                rs_copy["id"] = f"rs_{uuid.uuid4().hex[:24]}"
            normalized.append(rs_copy)
            continue

        raise RequestValidationError(
            400,
            f"Unsupported input item type '{item_type}' at input[{idx}].",
            param="input",
        )

    return normalized


def _extract_normalized_message_text(item: Dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    texts: List[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        pt = part.get("type")
        if pt in {"input_text", "output_text", "text"} and isinstance(
            part.get("text"), str
        ):
            texts.append(part["text"])
        elif pt == "refusal" and isinstance(part.get("refusal"), str):
            texts.append(part["refusal"])
    return "".join(texts)


def convert_responses_items_to_messages(
    items: Sequence[Dict[str, Any]],
    instructions: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    将 Responses API 的扁平 Item 历史序列与当轮 `instructions` 转换为适配
    `format_qwen3_5_chat_prompt` 的 Chat `messages` 列表。
    """
    messages: List[Dict[str, Any]] = []
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})

    seen_non_system = False
    for item in items:
        itype = item.get("type")
        if itype == "reasoning":
            continue

        if itype == "message":
            raw_role = item.get("role", "user")
            role = "system" if raw_role == "developer" else raw_role
            text = _extract_normalized_message_text(item)
            if role == "system" and not seen_non_system and messages:
                prev_text = messages[0].get("content") or ""
                if prev_text and text:
                    messages[0]["content"] = f"{prev_text}\n\n{text}"
                elif text:
                    messages[0]["content"] = text
            else:
                if role != "system":
                    seen_non_system = True
                messages.append({"role": role, "content": text})
            continue

        if itype == "function_call":
            seen_non_system = True
            tc = {
                "id": item["call_id"],
                "type": "function",
                "function": {
                    "name": item["name"],
                    "arguments": item["arguments"],
                },
            }
            if messages and messages[-1].get("role") == "assistant":
                messages[-1].setdefault("tool_calls", []).append(tc)
            else:
                messages.append(
                    {"role": "assistant", "content": None, "tool_calls": [tc]}
                )
            continue

        if itype == "function_call_output":
            seen_non_system = True
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["call_id"],
                    "content": item["output"],
                }
            )
            continue

    if not messages:
        raise RequestValidationError(
            400, "'input' produced no convertible messages.", param="input"
        )
    return messages


@dataclass
class ResponsesRequestParams:
    model: str
    prompt_text: str
    prefill_prefix: str
    input_items: List[Dict[str, Any]]
    history_prefix_items: List[Dict[str, Any]]
    instructions: Optional[str]
    previous_response_id: Optional[str]
    chat_tools: List[Dict[str, Any]]
    echo_tools: List[Dict[str, Any]]
    chat_tool_choice: Union[str, Dict[str, Any]]
    echo_tool_choice: Union[str, Dict[str, Any]]
    parallel_tool_calls: bool
    requested_max_output_tokens: Optional[int]
    effective_max_tokens: int
    temperature: float
    top_p: float
    stream: bool
    store: bool
    metadata: Dict[str, Any]
    user: Optional[str]
    truncation: str
    text: Dict[str, Any]
    reasoning: Dict[str, Any]
    enable_thinking: Optional[bool]
    stop: List[str] = field(default_factory=list)


def _parse_reasoning_param(raw_reasoning: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    if raw_reasoning is None:
        return {"effort": None, "summary": None}, None
    if not isinstance(raw_reasoning, dict):
        raise RequestValidationError(
            400, "'reasoning' must be an object.", param="reasoning"
        )
    effort = raw_reasoning.get("effort")
    if effort is not None:
        if not isinstance(effort, str) or effort not in VALID_REASONING_EFFORTS:
            raise RequestValidationError(
                400,
                f"'reasoning.effort' must be one of {sorted(VALID_REASONING_EFFORTS)}.",
                param="reasoning",
            )
    summary = raw_reasoning.get("summary")
    if summary is None and "generate_summary" in raw_reasoning:
        summary = raw_reasoning.get("generate_summary")
    if summary is not None and not isinstance(summary, str):
        raise RequestValidationError(
            400, "'reasoning.summary' must be a string or null.", param="reasoning"
        )
    return {"effort": effort, "summary": summary}, effort


def parse_responses_request(
    body: Any,
    served_model_name: str,
    default_max_output_tokens: int,
    store: ResponseStore,
    supports_thinking: bool = False,
    default_enable_thinking: Optional[bool] = None,
) -> ResponsesRequestParams:
    if not isinstance(body, dict):
        raise RequestValidationError(400, "Request body must be a JSON object.")

    model = _validate_model_name(body, served_model_name)

    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise RequestValidationError(
            400, "'instructions' must be a string or null.", param="instructions"
        )

    previous_response_id = body.get("previous_response_id")
    history_prefix_items: List[Dict[str, Any]] = []
    if previous_response_id is not None:
        if not isinstance(previous_response_id, str) or not previous_response_id.strip():
            raise RequestValidationError(
                400,
                "'previous_response_id' must be a non-empty string.",
                param="previous_response_id",
            )
        prev_stored = store.get(previous_response_id)
        if prev_stored is None:
            raise RequestValidationError(
                404,
                f"Previous response '{previous_response_id}' not found.",
                param="previous_response_id",
                code="previous_response_not_found",
            )
        history_prefix_items = prev_stored.history_items

    background = body.get("background")
    if background is not None:
        if not isinstance(background, bool):
            raise RequestValidationError(
                400, "'background' must be a boolean.", param="background"
            )
        if background:
            raise RequestValidationError(
                400, "Background mode is not supported.", param="background"
            )

    parallel_tool_calls = body.get("parallel_tool_calls", True)
    if parallel_tool_calls is None:
        parallel_tool_calls = True
    if not isinstance(parallel_tool_calls, bool):
        raise RequestValidationError(
            400, "'parallel_tool_calls' must be a boolean.", param="parallel_tool_calls"
        )

    raw_max_output = body.get("max_output_tokens")
    if raw_max_output is not None:
        if (
            isinstance(raw_max_output, bool)
            or not isinstance(raw_max_output, int)
            or raw_max_output < 1
        ):
            raise RequestValidationError(
                400,
                "'max_output_tokens' must be an integer >= 1.",
                param="max_output_tokens",
            )
        effective_max_tokens = raw_max_output
    else:
        effective_max_tokens = default_max_output_tokens

    raw_temp = body.get("temperature", 1.0)
    if raw_temp is None:
        raw_temp = 1.0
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
    if raw_top_p is None:
        raw_top_p = 1.0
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
    if stream is None:
        stream = False
    if not isinstance(stream, bool):
        raise RequestValidationError(
            400, "'stream' must be a boolean.", param="stream"
        )

    store_flag = body.get("store", True)
    if store_flag is None:
        store_flag = True
    if not isinstance(store_flag, bool):
        raise RequestValidationError(
            400, "'store' must be a boolean.", param="store"
        )

    raw_metadata = body.get("metadata")
    if raw_metadata is None:
        metadata: Dict[str, Any] = {}
    elif isinstance(raw_metadata, dict):
        metadata = dict(raw_metadata)
    else:
        raise RequestValidationError(
            400, "'metadata' must be an object or null.", param="metadata"
        )

    user = body.get("user")
    if user is not None and not isinstance(user, str):
        raise RequestValidationError(
            400, "'user' must be a string or null.", param="user"
        )

    truncation = body.get("truncation", "disabled")
    if truncation is None:
        truncation = "disabled"
    if not isinstance(truncation, str) or truncation not in {"auto", "disabled"}:
        raise RequestValidationError(
            400, "'truncation' must be 'auto' or 'disabled'.", param="truncation"
        )

    raw_text = body.get("text")
    if raw_text is None:
        text_cfg: Dict[str, Any] = {"format": {"type": "text"}}
    elif isinstance(raw_text, dict):
        text_cfg = copy.deepcopy(raw_text)
    else:
        raise RequestValidationError(
            400, "'text' must be an object or null.", param="text"
        )

    stop = parse_stop_sequences(body.get("stop"))

    reasoning_cfg, reasoning_effort = _parse_reasoning_param(body.get("reasoning"))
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

    if req_thinking is not None:
        effective_thinking: Optional[bool] = req_thinking
    elif reasoning_effort is not None and supports_thinking:
        effective_thinking = reasoning_effort != "none"
    else:
        effective_thinking = default_enable_thinking

    input_items = normalize_responses_input(body.get("input"), store=store)
    chat_tools, echo_tools = parse_responses_tools(body.get("tools"))
    chat_tool_choice, echo_tool_choice = parse_responses_tool_choice(
        body.get("tool_choice"), chat_tools
    )

    combined_items = [*history_prefix_items, *input_items]
    messages = convert_responses_items_to_messages(
        combined_items, instructions=instructions
    )
    prompt_text, prefill_prefix = format_qwen3_5_chat_prompt(
        messages=messages,
        tools=chat_tools,
        tool_choice=chat_tool_choice,
        enable_thinking=effective_thinking,
    )

    return ResponsesRequestParams(
        model=model,
        prompt_text=prompt_text,
        prefill_prefix=prefill_prefix,
        input_items=input_items,
        history_prefix_items=history_prefix_items,
        instructions=instructions,
        previous_response_id=previous_response_id,
        chat_tools=chat_tools,
        echo_tools=echo_tools,
        chat_tool_choice=chat_tool_choice,
        echo_tool_choice=echo_tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        requested_max_output_tokens=raw_max_output,
        effective_max_tokens=effective_max_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=stream,
        store=store_flag,
        metadata=metadata,
        user=user,
        truncation=truncation,
        text=text_cfg,
        reasoning=reasoning_cfg,
        enable_thinking=effective_thinking,
        stop=stop,
    )


def build_response_usage(input_tokens: int, output_tokens: int) -> Dict[str, Any]:
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": input_tokens + output_tokens,
    }


def build_reasoning_item(
    item_id: str, text: str, status: str = "completed"
) -> Dict[str, Any]:
    if status == "in_progress":
        return {
            "id": item_id,
            "type": "reasoning",
            "status": "in_progress",
            "summary": [],
        }
    return {
        "id": item_id,
        "type": "reasoning",
        "status": status,
        "summary": [{"type": "summary_text", "text": text}],
        "content": [{"type": "reasoning_text", "text": text}],
    }


def build_message_item(
    item_id: str, text: str, status: str = "completed"
) -> Dict[str, Any]:
    if status == "in_progress":
        return {
            "id": item_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        }
    return {
        "id": item_id,
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [
            {
                "type": "output_text",
                "text": text,
                "annotations": [],
                "logprobs": [],
            }
        ],
    }


def build_function_call_item(
    item_id: str,
    call_id: str,
    name: str,
    arguments: str,
    status: str = "completed",
) -> Dict[str, Any]:
    return {
        "id": item_id,
        "type": "function_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def build_response_object(
    *,
    response_id: str,
    created_at: int,
    status: str,
    params: ResponsesRequestParams,
    output: List[Dict[str, Any]],
    usage: Optional[Dict[str, Any]],
    error: Optional[Dict[str, Any]] = None,
    incomplete_details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "instructions": params.instructions,
        "max_output_tokens": params.requested_max_output_tokens,
        "model": params.model,
        "output": output,
        "parallel_tool_calls": params.parallel_tool_calls,
        "previous_response_id": params.previous_response_id,
        "reasoning": params.reasoning,
        "store": params.store,
        "temperature": params.temperature,
        "text": params.text,
        "tool_choice": params.echo_tool_choice,
        "tools": params.echo_tools,
        "top_p": params.top_p,
        "truncation": params.truncation,
        "usage": usage,
        "user": params.user,
        "metadata": params.metadata,
    }


def format_responses_sse_event(event_type: str, payload: Dict[str, Any]) -> bytes:
    return (
        f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
    ).encode("utf-8")


async def run_responses_non_streaming(
    *,
    backend: AsyncEngineBackend,
    handle: RequestHandle,
    params: ResponsesRequestParams,
    store: ResponseStore,
) -> web.Response:
    response_id = f"resp_{uuid.uuid4().hex[:24]}"
    created_at = int(time.time())
    stop_filter = StopSequenceFilter(user_stops=params.stop)

    accumulated: List[str] = []
    completion_tokens = 0
    matched_stop = False
    engine_done = False
    engine_finish_reason: Optional[str] = None

    try:
        while True:
            event = await handle.queue.get()
            if event.error not in (None, "aborted") and completion_tokens == 0:
                raise RequestValidationError(
                    500,
                    f"Engine execution failed: {event.error}",
                    err_type="server_error",
                    code=event.error,
                )
            completion_tokens += event.new_token_count
            if event.delta_text:
                chunk_out, matched = stop_filter.feed(event.delta_text)
                if chunk_out:
                    accumulated.append(chunk_out)
                if matched:
                    matched_stop = True
                    if not event.finished:
                        backend.abort(handle.req_id)
                    engine_done = True
                    break
            if event.finished:
                engine_done = True
                engine_finish_reason = event.finish_reason
                break
    except RequestValidationError as exc:
        return web.json_response(
            openai_error(
                message=exc.message,
                err_type=exc.err_type,
                param=exc.param,
                code=exc.code,
            ),
            status=exc.status_code,
        )
    finally:
        if not engine_done:
            backend.abort(handle.req_id)

    if not matched_stop:
        tail = stop_filter.flush(strip_special_eos=True)
        if tail:
            accumulated.append(tail)

    raw_out = "".join(accumulated)
    active_tools = params.chat_tools if params.chat_tool_choice != "none" else ()
    in_think = params.enable_thinking is True
    parsed = parse_assistant_output(
        params.prefill_prefix + raw_out,
        tools=active_tools,
        in_think=in_think,
    )

    output_items: List[Dict[str, Any]] = []
    if parsed.reasoning_content:
        output_items.append(
            build_reasoning_item(
                f"rs_{uuid.uuid4().hex[:24]}",
                parsed.reasoning_content,
                status="completed",
            )
        )
    if parsed.content:
        output_items.append(
            build_message_item(
                f"msg_{uuid.uuid4().hex[:24]}",
                parsed.content,
                status="completed",
            )
        )
    for tc in parsed.tool_calls:
        output_items.append(
            build_function_call_item(
                f"fc_{uuid.uuid4().hex[:24]}",
                call_id=tc["id"],
                name=tc["function"]["name"],
                arguments=tc["function"]["arguments"],
                status="completed",
            )
        )
    if not output_items:
        output_items.append(
            build_message_item(f"msg_{uuid.uuid4().hex[:24]}", "", status="completed")
        )

    if not parsed.tool_calls and not matched_stop and engine_finish_reason == "length":
        status = "incomplete"
        incomplete_details: Optional[Dict[str, Any]] = {"reason": "max_output_tokens"}
    else:
        status = "completed"
        incomplete_details = None

    usage = build_response_usage(handle.prompt_tokens, completion_tokens)
    payload = build_response_object(
        response_id=response_id,
        created_at=created_at,
        status=status,
        params=params,
        output=output_items,
        usage=usage,
        error=None,
        incomplete_details=incomplete_details,
    )

    if params.store:
        history_items = [
            *params.history_prefix_items,
            *params.input_items,
            *output_items,
        ]
        store.save(
            response_id,
            StoredResponse(
                response=payload,
                input_items=params.input_items,
                history_items=history_items,
            ),
        )

    return web.json_response(payload)


class _ResponsesStreamEmitter:
    """将 `StreamingChatOutputParser` 增量转换为严格递增序列号的 OpenAI Responses SSE 事件。"""

    def __init__(self, resp: web.StreamResponse):
        self._resp = resp
        self._seq = 0
        self.output_items: List[Dict[str, Any]] = []

        self._active_kind: Optional[str] = None
        self._active_output_index: Optional[int] = None
        self._active_item_id: Optional[str] = None
        self._active_text_parts: List[str] = []
        self._active_call_id: Optional[str] = None
        self._active_fn_name: Optional[str] = None
        self._active_tool_index: Optional[int] = None

    async def emit(self, event_type: str, extra: Dict[str, Any]) -> None:
        payload = {"type": event_type, "sequence_number": self._seq, **extra}
        self._seq += 1
        await self._resp.write(format_responses_sse_event(event_type, payload))

    async def close_active_item(self) -> None:
        if self._active_kind is None:
            return
        out_idx = self._active_output_index
        item_id = self._active_item_id
        assert out_idx is not None and item_id is not None
        full_text = "".join(self._active_text_parts)

        if self._active_kind == "reasoning":
            await self.emit(
                "response.reasoning_summary_text.done",
                {
                    "item_id": item_id,
                    "output_index": out_idx,
                    "summary_index": 0,
                    "text": full_text,
                },
            )
            await self.emit(
                "response.reasoning_summary_part.done",
                {
                    "item_id": item_id,
                    "output_index": out_idx,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": full_text},
                },
            )
            done_item = build_reasoning_item(item_id, full_text, status="completed")
        elif self._active_kind == "message":
            await self.emit(
                "response.output_text.done",
                {
                    "item_id": item_id,
                    "output_index": out_idx,
                    "content_index": 0,
                    "text": full_text,
                },
            )
            await self.emit(
                "response.content_part.done",
                {
                    "item_id": item_id,
                    "output_index": out_idx,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": full_text,
                        "annotations": [],
                        "logprobs": [],
                    },
                },
            )
            done_item = build_message_item(item_id, full_text, status="completed")
        else:
            call_id = self._active_call_id or f"call_{uuid.uuid4().hex[:24]}"
            fn_name = self._active_fn_name or ""
            await self.emit(
                "response.function_call_arguments.done",
                {
                    "item_id": item_id,
                    "output_index": out_idx,
                    "name": fn_name,
                    "arguments": full_text,
                },
            )
            done_item = build_function_call_item(
                item_id, call_id, fn_name, full_text, status="completed"
            )

        self.output_items.append(done_item)
        await self.emit(
            "response.output_item.done",
            {"output_index": out_idx, "item": done_item},
        )
        self._active_kind = None
        self._active_output_index = None
        self._active_item_id = None
        self._active_text_parts = []
        self._active_call_id = None
        self._active_fn_name = None
        self._active_tool_index = None

    async def _ensure_reasoning_open(self) -> None:
        if self._active_kind == "reasoning":
            return
        await self.close_active_item()
        out_idx = len(self.output_items)
        item_id = f"rs_{uuid.uuid4().hex[:24]}"
        self._active_kind = "reasoning"
        self._active_output_index = out_idx
        self._active_item_id = item_id
        self._active_text_parts = []
        await self.emit(
            "response.output_item.added",
            {
                "output_index": out_idx,
                "item": build_reasoning_item(item_id, "", status="in_progress"),
            },
        )
        await self.emit(
            "response.reasoning_summary_part.added",
            {
                "item_id": item_id,
                "output_index": out_idx,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": ""},
            },
        )

    async def _ensure_message_open(self) -> None:
        if self._active_kind == "message":
            return
        await self.close_active_item()
        out_idx = len(self.output_items)
        item_id = f"msg_{uuid.uuid4().hex[:24]}"
        self._active_kind = "message"
        self._active_output_index = out_idx
        self._active_item_id = item_id
        self._active_text_parts = []
        await self.emit(
            "response.output_item.added",
            {
                "output_index": out_idx,
                "item": build_message_item(item_id, "", status="in_progress"),
            },
        )
        await self.emit(
            "response.content_part.added",
            {
                "item_id": item_id,
                "output_index": out_idx,
                "content_index": 0,
                "part": {
                    "type": "output_text",
                    "text": "",
                    "annotations": [],
                    "logprobs": [],
                },
            },
        )

    async def _ensure_function_call_open(
        self, tc_index: Optional[int], call_id: str, fn_name: str
    ) -> None:
        if (
            self._active_kind == "function_call"
            and self._active_tool_index == tc_index
        ):
            return
        await self.close_active_item()
        out_idx = len(self.output_items)
        item_id = f"fc_{uuid.uuid4().hex[:24]}"
        self._active_kind = "function_call"
        self._active_output_index = out_idx
        self._active_item_id = item_id
        self._active_text_parts = []
        self._active_call_id = call_id
        self._active_fn_name = fn_name
        self._active_tool_index = tc_index
        await self.emit(
            "response.output_item.added",
            {
                "output_index": out_idx,
                "item": build_function_call_item(
                    item_id, call_id, fn_name, "", status="in_progress"
                ),
            },
        )

    async def feed_deltas(self, deltas: Sequence[StreamDelta]) -> None:
        for d in deltas:
            if d.reasoning_content:
                await self._ensure_reasoning_open()
                self._active_text_parts.append(d.reasoning_content)
                await self.emit(
                    "response.reasoning_summary_text.delta",
                    {
                        "item_id": self._active_item_id,
                        "output_index": self._active_output_index,
                        "summary_index": 0,
                        "delta": d.reasoning_content,
                    },
                )
            if d.content:
                await self._ensure_message_open()
                self._active_text_parts.append(d.content)
                await self.emit(
                    "response.output_text.delta",
                    {
                        "item_id": self._active_item_id,
                        "output_index": self._active_output_index,
                        "content_index": 0,
                        "delta": d.content,
                    },
                )
            if d.tool_calls:
                for tc in d.tool_calls:
                    tc_index = tc.get("index")
                    fn = tc.get("function", {})
                    if tc.get("id") and fn.get("name"):
                        await self._ensure_function_call_open(
                            tc_index=tc_index,
                            call_id=tc["id"],
                            fn_name=fn["name"],
                        )
                    elif (
                        self._active_kind != "function_call"
                        or self._active_tool_index != tc_index
                    ):
                        await self._ensure_function_call_open(
                            tc_index=tc_index,
                            call_id=tc.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                            fn_name=fn.get("name") or "",
                        )
                    arg_delta = fn.get("arguments")
                    if arg_delta:
                        self._active_text_parts.append(arg_delta)
                        await self.emit(
                            "response.function_call_arguments.delta",
                            {
                                "item_id": self._active_item_id,
                                "output_index": self._active_output_index,
                                "delta": arg_delta,
                            },
                        )

    async def ensure_non_empty_output(self) -> None:
        if self.output_items:
            return
        await self._ensure_message_open()
        await self.close_active_item()


async def run_responses_streaming(
    *,
    request: web.Request,
    resp: web.StreamResponse,
    backend: AsyncEngineBackend,
    handle: RequestHandle,
    params: ResponsesRequestParams,
    store: ResponseStore,
) -> web.StreamResponse:
    response_id = f"resp_{uuid.uuid4().hex[:24]}"
    created_at = int(time.time())
    stop_filter = StopSequenceFilter(user_stops=params.stop)
    chat_parser = StreamingChatOutputParser(
        tools=params.chat_tools,
        tools_enabled=(bool(params.chat_tools) and params.chat_tool_choice != "none"),
        in_think=(params.enable_thinking is True),
    )
    emitter = _ResponsesStreamEmitter(resp)

    engine_done = False
    completion_tokens = 0
    matched_stop = False
    engine_finish_reason: Optional[str] = None
    stream_error: Optional[str] = None

    try:
        skeleton_resp = build_response_object(
            response_id=response_id,
            created_at=created_at,
            status="in_progress",
            params=params,
            output=[],
            usage=None,
            error=None,
            incomplete_details=None,
        )
        await emitter.emit("response.created", {"response": skeleton_resp})
        await emitter.emit("response.in_progress", {"response": skeleton_resp})

        if params.prefill_prefix:
            init_deltas = chat_parser.feed(params.prefill_prefix)
            if init_deltas:
                await emitter.feed_deltas(init_deltas)

        while True:
            event = await handle.queue.get()
            if event.error not in (None, "aborted"):
                stream_error = event.error
            completion_tokens += event.new_token_count
            if event.delta_text:
                chunk_out, matched = stop_filter.feed(event.delta_text)
                if chunk_out:
                    deltas = chat_parser.feed(chunk_out)
                    if deltas:
                        await emitter.feed_deltas(deltas)
                if matched:
                    matched_stop = True
                    if not event.finished:
                        backend.abort(handle.req_id)
                    engine_done = True
                    break
            if event.finished:
                engine_done = True
                engine_finish_reason = event.finish_reason
                break

        if stream_error is not None and completion_tokens == 0:
            failed_resp = build_response_object(
                response_id=response_id,
                created_at=created_at,
                status="failed",
                params=params,
                output=[],
                usage=None,
                error={
                    "code": stream_error,
                    "message": f"Engine execution failed: {stream_error}",
                },
                incomplete_details=None,
            )
            await emitter.emit("response.failed", {"response": failed_resp})
        else:
            if not matched_stop:
                tail = stop_filter.flush(strip_special_eos=True)
                if tail:
                    tail_deltas = chat_parser.feed(tail)
                    if tail_deltas:
                        await emitter.feed_deltas(tail_deltas)

            fin_deltas = chat_parser.finish()
            if fin_deltas:
                await emitter.feed_deltas(fin_deltas)

            await emitter.close_active_item()
            await emitter.ensure_non_empty_output()

            if (
                not chat_parser.has_tool_calls
                and not matched_stop
                and engine_finish_reason == "length"
            ):
                final_status = "incomplete"
                incomplete_details: Optional[Dict[str, Any]] = {
                    "reason": "max_output_tokens"
                }
                final_event = "response.incomplete"
            else:
                final_status = "completed"
                incomplete_details = None
                final_event = "response.completed"

            usage = build_response_usage(handle.prompt_tokens, completion_tokens)
            final_resp = build_response_object(
                response_id=response_id,
                created_at=created_at,
                status=final_status,
                params=params,
                output=emitter.output_items,
                usage=usage,
                error=None,
                incomplete_details=incomplete_details,
            )
            if params.store:
                history_items = [
                    *params.history_prefix_items,
                    *params.input_items,
                    *emitter.output_items,
                ]
                store.save(
                    response_id,
                    StoredResponse(
                        response=final_resp,
                        input_items=params.input_items,
                        history_items=history_items,
                    ),
                )
            await emitter.emit(final_event, {"response": final_resp})

        await resp.write_eof()
    except Exception:
        raise
    finally:
        if not engine_done:
            backend.abort(handle.req_id)

    return resp
