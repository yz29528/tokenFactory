from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid

VALID_CHAT_ROLES = {"system", "user", "assistant", "tool", "developer"}

_TOOL_CALL_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>")
_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>")
_FUNCTION_RE = re.compile(r"<function=([^>\r\n]+)>([\s\S]*?)</function>")
_FUNCTION_OPEN_RE = re.compile(r"<function=([^>\r\n]+)>([\s\S]*)")
_PARAM_RE = re.compile(r"<parameter=([^>\r\n]+)>([\s\S]*?)</parameter>")

_TOOL_CALL_OPEN = "<tool_call>"
_TOOL_CALL_CLOSE = "</tool_call>"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class RequestValidationError(Exception):
    """请求参数不符合 OpenAI API 规范时抛出的结构化错误。"""

    def __init__(
        self,
        status_code: int,
        message: str,
        err_type: str = "invalid_request_error",
        param: Optional[str] = None,
        code: Optional[str] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.err_type = err_type
        self.param = param
        self.code = code


def extract_message_text(content: Any, idx: int) -> str:
    """提取单条 OpenAI Chat Message 的纯文本内容（兼容字符串与 text parts 数组）。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part_idx, part in enumerate(content):
            if not isinstance(part, dict):
                raise RequestValidationError(
                    400,
                    f"messages[{idx}].content[{part_idx}] must be an object.",
                    param="messages",
                )
            part_type = part.get("type")
            if part_type == "text":
                text_val = part.get("text")
                if not isinstance(text_val, str):
                    raise RequestValidationError(
                        400,
                        f"messages[{idx}].content[{part_idx}].text must be a string.",
                        param="messages",
                    )
                parts.append(text_val)
            else:
                raise RequestValidationError(
                    400,
                    f"Unsupported content part type '{part_type}'; only 'text' is supported.",
                    param="messages",
                )
        return "".join(parts)
    raise RequestValidationError(
        400,
        f"messages[{idx}].content must be a string or an array of text parts.",
        param="messages",
    )


def parse_tools(raw_tools: Any) -> List[Dict[str, Any]]:
    """校验并规范化 OpenAI `tools` 列表。"""
    if raw_tools is None:
        return []
    if not isinstance(raw_tools, list):
        raise RequestValidationError(400, "'tools' must be a list.", param="tools")

    tools: List[Dict[str, Any]] = []
    for idx, tool in enumerate(raw_tools):
        if not isinstance(tool, dict):
            raise RequestValidationError(
                400, f"tools[{idx}] must be an object.", param="tools"
            )
        if tool.get("type") != "function":
            raise RequestValidationError(
                400,
                f"tools[{idx}].type must be 'function'.",
                param="tools",
            )
        fn = tool.get("function")
        if not isinstance(fn, dict):
            raise RequestValidationError(
                400, f"tools[{idx}].function must be an object.", param="tools"
            )
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise RequestValidationError(
                400,
                f"tools[{idx}].function.name must be a non-empty string.",
                param="tools",
            )
        description = fn.get("description")
        if description is not None and not isinstance(description, str):
            raise RequestValidationError(
                400,
                f"tools[{idx}].function.description must be a string.",
                param="tools",
            )
        parameters = fn.get("parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise RequestValidationError(
                400,
                f"tools[{idx}].function.parameters must be an object.",
                param="tools",
            )
        fn_copy: Dict[str, Any] = {"name": name}
        if description is not None:
            fn_copy["description"] = description
        if parameters is not None:
            fn_copy["parameters"] = parameters
        tools.append({"type": "function", "function": fn_copy})
    return tools


def parse_tool_choice(
    raw_choice: Any, tools: Sequence[Dict[str, Any]]
) -> Union[str, Dict[str, Any]]:
    """校验 OpenAI `tool_choice`（支持 auto / none / required / 指定函数）。"""
    if raw_choice is None:
        return "auto" if tools else "none"
    if isinstance(raw_choice, str):
        if raw_choice not in {"auto", "none", "required"}:
            raise RequestValidationError(
                400,
                "'tool_choice' must be one of 'auto', 'none', 'required', or a function object.",
                param="tool_choice",
            )
        if raw_choice == "required" and not tools:
            raise RequestValidationError(
                400,
                "'tool_choice=required' requires non-empty 'tools'.",
                param="tool_choice",
            )
        return raw_choice
    if isinstance(raw_choice, dict):
        if raw_choice.get("type") != "function" or not isinstance(
            raw_choice.get("function"), dict
        ):
            raise RequestValidationError(
                400,
                "'tool_choice' object must have type='function' and a 'function' object.",
                param="tool_choice",
            )
        fn_name = raw_choice["function"].get("name")
        if not isinstance(fn_name, str) or not fn_name.strip():
            raise RequestValidationError(
                400,
                "'tool_choice.function.name' must be a non-empty string.",
                param="tool_choice",
            )
        known_names = {t["function"]["name"] for t in tools}
        if fn_name not in known_names:
            raise RequestValidationError(
                400,
                f"Function '{fn_name}' in 'tool_choice' was not found in 'tools'.",
                param="tool_choice",
            )
        return {"type": "function", "function": {"name": fn_name}}
    raise RequestValidationError(
        400,
        "'tool_choice' must be a string or a function selection object.",
        param="tool_choice",
    )


def build_qwen3_5_tool_system_prompt(
    tools: Sequence[Dict[str, Any]],
    tool_choice: Union[str, Dict[str, Any]] = "auto",
) -> str:
    """构造 Qwen 3.5 原生 XML 工具调用说明与 `<tools>` 定义块。"""
    tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    extra_hint = ""
    if isinstance(tool_choice, dict):
        fn_name = tool_choice["function"]["name"]
        extra_hint = f"\n- You MUST call the function '{fn_name}' in your response."
    elif tool_choice == "required":
        extra_hint = "\n- You MUST call at least one of the functions above in your response."

    return (
        "# Tools\n\n"
        "You have access to the following functions:\n\n"
        "<tools>\n"
        f"{tool_lines}\n"
        "</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after"
        f"{extra_hint}\n"
        "</IMPORTANT>"
    )


def format_assistant_tool_calls(tool_calls: Any, idx: int) -> str:
    """将历史 `assistant.tool_calls` 渲染为 Qwen 3.5 `<tool_call><function=...>` XML 块。"""
    if not isinstance(tool_calls, list):
        raise RequestValidationError(
            400, f"messages[{idx}].tool_calls must be a list.", param="messages"
        )
    blocks: List[str] = []
    for tc_idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
            raise RequestValidationError(
                400,
                f"messages[{idx}].tool_calls[{tc_idx}] must be a function tool_call object.",
                param="messages",
            )
        fn = tc["function"]
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise RequestValidationError(
                400,
                f"messages[{idx}].tool_calls[{tc_idx}].function.name must be a non-empty string.",
                param="messages",
            )
        raw_args = fn.get("arguments", {})
        parsed_args: Any = raw_args
        if isinstance(raw_args, str):
            stripped = raw_args.strip()
            if stripped:
                try:
                    parsed_args = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed_args = {"raw": raw_args}
            else:
                parsed_args = {}
        elif parsed_args is None:
            parsed_args = {}

        param_lines: List[str] = []
        if isinstance(parsed_args, dict):
            for k, v in parsed_args.items():
                val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                param_lines.append(f"<parameter={k}>\n{val_str}\n</parameter>")
        inner = "\n".join(param_lines)
        if inner:
            blocks.append(f"<tool_call>\n<function={name}>\n{inner}\n</function>\n</tool_call>")
        else:
            blocks.append(f"<tool_call>\n<function={name}>\n</function>\n</tool_call>")
    return "\n".join(blocks)


def format_qwen3_5_chat_prompt(
    messages: Any,
    tools: Sequence[Dict[str, Any]] = (),
    tool_choice: Union[str, Dict[str, Any]] = "auto",
    enable_thinking: Optional[bool] = None,
) -> Tuple[str, str]:
    """
    将 OpenAI Chat `messages` 与可选 `tools` / `tool_choice` / `enable_thinking`
    渲染为 Qwen 3.5 ChatML 提示词，返回 `(prompt_text, prefill_prefix)`。
    """
    if not isinstance(messages, list) or not messages:
        raise RequestValidationError(
            400, "'messages' must be a non-empty list.", param="messages"
        )

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise RequestValidationError(
                400, f"messages[{idx}] must be an object.", param="messages"
            )
        role = msg.get("role")
        if not isinstance(role, str) or role not in VALID_CHAT_ROLES:
            raise RequestValidationError(
                400,
                f"messages[{idx}].role must be one of {sorted(VALID_CHAT_ROLES)}.",
                param="messages",
            )

    tools_enabled = bool(tools) and tool_choice != "none"
    chunks: List[str] = []
    start_idx = 0

    if tools_enabled:
        tool_sys = build_qwen3_5_tool_system_prompt(tools, tool_choice=tool_choice)
        if messages[0].get("role") == "system":
            sys_text = extract_message_text(messages[0].get("content"), 0)
            combined_sys = f"{sys_text}\n\n{tool_sys}" if sys_text else tool_sys
            chunks.append(f"<|im_start|>system\n{combined_sys}<|im_end|>\n")
            start_idx = 1
        else:
            chunks.append(f"<|im_start|>system\n{tool_sys}<|im_end|>\n")

    idx = start_idx
    while idx < len(messages):
        msg = messages[idx]
        role = msg["role"]
        if role == "tool":
            tool_resp_blocks: List[str] = []
            while idx < len(messages) and messages[idx].get("role") == "tool":
                resp_text = extract_message_text(messages[idx].get("content"), idx)
                tool_resp_blocks.append(f"<tool_response>\n{resp_text}\n</tool_response>")
                idx += 1
            joined_resp = "\n".join(tool_resp_blocks)
            chunks.append(f"<|im_start|>user\n{joined_resp}<|im_end|>\n")
            continue

        text = extract_message_text(msg.get("content"), idx)
        if role == "assistant" and msg.get("tool_calls"):
            tc_xml = format_assistant_tool_calls(msg["tool_calls"], idx)
            if text and tc_xml:
                text = f"{text}\n{tc_xml}"
            elif tc_xml:
                text = tc_xml
        chunks.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
        idx += 1

    if enable_thinking is False:
        chunks.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    elif enable_thinking is True:
        chunks.append("<|im_start|>assistant\n<think>\n")
    else:
        chunks.append("<|im_start|>assistant\n")

    prefill_prefix = ""
    if tools_enabled and enable_thinking is not True:
        if tool_choice == "required":
            prefill_prefix = "<tool_call>\n"
        elif isinstance(tool_choice, dict):
            fn_name = tool_choice["function"]["name"]
            prefill_prefix = f"<tool_call>\n<function={fn_name}>\n"
    if prefill_prefix:
        chunks.append(prefill_prefix)

    return "".join(chunks), prefill_prefix


def _trim_boundary_newlines(val: str) -> str:
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    return val


def _get_param_schema_types(
    fn_name: str, param_name: str, tools: Sequence[Dict[str, Any]]
) -> Optional[List[str]]:
    for tool in tools:
        fn = tool.get("function", {})
        if fn.get("name") == fn_name:
            params_schema = fn.get("parameters") or {}
            props = params_schema.get("properties") or {}
            prop_schema = props.get(param_name)
            if not isinstance(prop_schema, dict):
                return None
            raw_type = prop_schema.get("type")
            if isinstance(raw_type, str):
                return [raw_type]
            if isinstance(raw_type, list):
                return [str(t) for t in raw_type]
            return None
    return None


def _coerce_param_value(
    raw_val: str,
    fn_name: str,
    param_name: str,
    tools: Sequence[Dict[str, Any]],
) -> Any:
    schema_types = _get_param_schema_types(fn_name, param_name, tools)
    stripped = raw_val.strip()

    if schema_types is not None:
        if "null" in schema_types and stripped == "null":
            return None
        if "integer" in schema_types:
            try:
                return int(stripped)
            except ValueError:
                pass
        if "number" in schema_types:
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
                    return parsed
            except (json.JSONDecodeError, ValueError):
                try:
                    return float(stripped)
                except ValueError:
                    pass
        if "boolean" in schema_types:
            low = stripped.lower()
            if low == "true":
                return True
            if low == "false":
                return False
        if "object" in schema_types or "array" in schema_types:
            try:
                parsed = json.loads(stripped)
                if ("object" in schema_types and isinstance(parsed, dict)) or (
                    "array" in schema_types and isinstance(parsed, list)
                ):
                    return parsed
            except json.JSONDecodeError:
                pass
        if "string" in schema_types:
            return raw_val
        return raw_val

    low = stripped.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null":
        return None
    if stripped.startswith(("{", "[")):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw_val
    if stripped and (stripped[0].isdigit() or stripped[0] == "-"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
    return raw_val


def _make_tool_call_dict(name: str, args: Any) -> Dict[str, Any]:
    if isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps(args, ensure_ascii=False)
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": args_str,
        },
    }


def parse_tool_call_block(
    inner_text: str, tools: Sequence[Dict[str, Any]] = ()
) -> List[Dict[str, Any]]:
    """
    解析单个 `<tool_call>...</tool_call>` 内部文本：
    - 主路径：Qwen 3.5 XML (`<function=NAME><parameter=KEY>VALUE</parameter></function>`)
    - 回退路径：Hermes JSON (`{"name": ..., "arguments": ...}`)
    """
    fn_matches = list(_FUNCTION_RE.finditer(inner_text))
    if not fn_matches:
        open_match = _FUNCTION_OPEN_RE.search(inner_text)
        if open_match is not None:
            fn_matches = [open_match]

    if fn_matches:
        results: List[Dict[str, Any]] = []
        for fn_m in fn_matches:
            fn_name = fn_m.group(1).strip()
            body = fn_m.group(2)
            args_dict: Dict[str, Any] = {}
            for p_m in _PARAM_RE.finditer(body):
                p_name = p_m.group(1).strip()
                p_raw = _trim_boundary_newlines(p_m.group(2))
                args_dict[p_name] = _coerce_param_value(
                    p_raw, fn_name=fn_name, param_name=p_name, tools=tools
                )
            results.append(_make_tool_call_dict(fn_name, args_dict))
        return results

    stripped = inner_text.strip()
    if stripped.startswith(("{", "[")):
        try:
            loaded = json.loads(stripped)
        except json.JSONDecodeError:
            return []
        items = loaded if isinstance(loaded, list) else [loaded]
        results = []
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                fn_name = item["name"].strip()
                raw_args = item.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        pass
                results.append(_make_tool_call_dict(fn_name, raw_args))
        return results
    return []


@dataclass
class ParsedAssistantOutput:
    content: Optional[str]
    reasoning_content: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)


def parse_assistant_output(
    raw_text: str,
    tools: Sequence[Dict[str, Any]] = (),
    in_think: bool = False,
) -> ParsedAssistantOutput:
    """将完整模型输出拆分为 `reasoning_content`、`tool_calls` 与 `content`。"""
    reasoning_parts: List[str] = []
    rest = raw_text

    if in_think:
        close_idx = rest.find(_THINK_CLOSE)
        if close_idx != -1:
            think_seg = rest[:close_idx].strip("\r\n")
            if think_seg:
                reasoning_parts.append(think_seg)
            rest = rest[close_idx + len(_THINK_CLOSE) :]
            for _ in range(2):
                if rest.startswith("\r\n"):
                    rest = rest[2:]
                elif rest.startswith("\n"):
                    rest = rest[1:]
        else:
            think_seg = rest.strip("\r\n")
            if think_seg:
                reasoning_parts.append(think_seg)
            rest = ""
    else:
        extracted: List[str] = []

        def _collect_think(match: re.Match) -> str:
            seg = match.group(1).strip("\r\n")
            if seg:
                extracted.append(seg)
            return ""

        if _THINK_OPEN in rest:
            rest = _THINK_RE.sub(_collect_think, rest)
            reasoning_parts.extend(extracted)
            if extracted and rest.startswith("\n"):
                rest = rest.lstrip("\r\n")

    tool_calls: List[Dict[str, Any]] = []
    if tools:
        text_parts: List[str] = []
        cursor = 0
        for tc_m in _TOOL_CALL_RE.finditer(rest):
            text_parts.append(rest[cursor : tc_m.start()])
            parsed = parse_tool_call_block(tc_m.group(1), tools=tools)
            if parsed:
                tool_calls.extend(parsed)
            else:
                text_parts.append(tc_m.group(0))
            cursor = tc_m.end()
        tail_seg = rest[cursor:]

        # 若最后一条 <tool_call> 因 max_tokens 截断未闭合但内部已包含 <function=...>
        if _TOOL_CALL_OPEN in tail_seg and _TOOL_CALL_CLOSE not in tail_seg:
            open_idx = tail_seg.find(_TOOL_CALL_OPEN)
            inner_partial = tail_seg[open_idx + len(_TOOL_CALL_OPEN) :]
            parsed_partial = parse_tool_call_block(inner_partial, tools=tools)
            if parsed_partial:
                text_parts.append(tail_seg[:open_idx])
                tool_calls.extend(parsed_partial)
                tail_seg = ""

        text_parts.append(tail_seg)
        visible_text = "".join(text_parts)
    else:
        visible_text = rest

    reasoning_out = "\n".join(reasoning_parts) if reasoning_parts else None
    if tool_calls:
        stripped_visible = visible_text.strip()
        content_out: Optional[str] = stripped_visible if stripped_visible else None
    else:
        content_out = visible_text

    return ParsedAssistantOutput(
        content=content_out,
        reasoning_content=reasoning_out,
        tool_calls=tool_calls,
    )


@dataclass
class StreamDelta:
    """流式解析产出的单个增量事件。"""

    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None


class StreamingChatOutputParser:
    """
    面向 SSE 流式输出的增量解析器：
    - 在 `THINK` / `CONTENT` / `TOOL_CALL` 状态间无损切换；
    - 通过尾部前瞻缓冲保证 `<think>` / `</think>` / `<tool_call>` 标记不会切碎泄漏进 `delta.content`；
    - 每解析完一个 `</tool_call>` 立即以 OpenAI 流式 `tool_calls` 增量发出。
    """

    def __init__(
        self,
        tools: Sequence[Dict[str, Any]] = (),
        tools_enabled: bool = False,
        in_think: bool = False,
    ):
        self._tools = tuple(tools)
        self._tools_enabled = bool(tools_enabled and tools)
        self._state = "THINK" if in_think else "CONTENT"
        self._buffer = ""
        self._strip_leading_newlines = 0
        self._next_tool_index = 0
        self._has_emitted_content = False
        self.has_tool_calls = False

    def _emit_tool_call_deltas(
        self, inner_text: str, out: List[StreamDelta]
    ) -> bool:
        parsed = parse_tool_call_block(inner_text, tools=self._tools)
        if not parsed:
            return False
        self.has_tool_calls = True
        for tc in parsed:
            idx = self._next_tool_index
            self._next_tool_index += 1
            out.append(
                StreamDelta(
                    tool_calls=[
                        {
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": "",
                            },
                        }
                    ]
                )
            )
            out.append(
                StreamDelta(
                    tool_calls=[
                        {
                            "index": idx,
                            "function": {
                                "arguments": tc["function"]["arguments"],
                            },
                        }
                    ]
                )
            )
        return True

    def feed(self, text: str) -> List[StreamDelta]:
        if not text:
            return []
        self._buffer += text
        out: List[StreamDelta] = []

        while self._buffer:
            if self._strip_leading_newlines > 0:
                stripped = False
                while self._strip_leading_newlines > 0 and self._buffer:
                    if self._buffer.startswith("\r\n"):
                        self._buffer = self._buffer[2:]
                        self._strip_leading_newlines -= 1
                        stripped = True
                    elif self._buffer.startswith("\n"):
                        self._buffer = self._buffer[1:]
                        self._strip_leading_newlines -= 1
                        stripped = True
                    else:
                        self._strip_leading_newlines = 0
                        break
                if stripped and not self._buffer:
                    break

            if self._state == "THINK":
                close_idx = self._buffer.find(_THINK_CLOSE)
                if close_idx != -1:
                    think_seg = self._buffer[:close_idx]
                    if think_seg:
                        out.append(StreamDelta(reasoning_content=think_seg))
                    self._buffer = self._buffer[close_idx + len(_THINK_CLOSE) :]
                    self._state = "CONTENT"
                    self._strip_leading_newlines = 2
                    continue
                holdback = len(_THINK_CLOSE) - 1
                if len(self._buffer) > holdback:
                    cut = len(self._buffer) - holdback
                    out.append(StreamDelta(reasoning_content=self._buffer[:cut]))
                    self._buffer = self._buffer[cut:]
                break

            if self._state == "TOOL_CALL":
                close_idx = self._buffer.find(_TOOL_CALL_CLOSE)
                if close_idx != -1:
                    inner = self._buffer[:close_idx]
                    self._buffer = self._buffer[close_idx + len(_TOOL_CALL_CLOSE) :]
                    ok = self._emit_tool_call_deltas(inner, out)
                    if not ok:
                        out.append(
                            StreamDelta(content=f"{_TOOL_CALL_OPEN}{inner}{_TOOL_CALL_CLOSE}")
                        )
                    self._state = "CONTENT"
                    self._strip_leading_newlines = 1
                    continue
                break

            # self._state == "CONTENT"
            think_idx = self._buffer.find(_THINK_OPEN)
            tc_idx = (
                self._buffer.find(_TOOL_CALL_OPEN) if self._tools_enabled else -1
            )

            next_tag: Optional[str] = None
            next_idx: Optional[int] = None
            if think_idx != -1 and (tc_idx == -1 or think_idx < tc_idx):
                next_tag = "THINK"
                next_idx = think_idx
            elif tc_idx != -1:
                next_tag = "TOOL_CALL"
                next_idx = tc_idx

            if next_tag == "THINK" and next_idx is not None:
                before = self._buffer[:next_idx]
                if before:
                    self._has_emitted_content = True
                    out.append(StreamDelta(content=before))
                self._buffer = self._buffer[next_idx + len(_THINK_OPEN) :]
                self._state = "THINK"
                self._strip_leading_newlines = 1
                continue

            if next_tag == "TOOL_CALL" and next_idx is not None:
                before = self._buffer[:next_idx]
                if before and (before.strip() != "" or self._has_emitted_content):
                    self._has_emitted_content = True
                    out.append(StreamDelta(content=before))
                self._buffer = self._buffer[next_idx + len(_TOOL_CALL_OPEN) :]
                self._state = "TOOL_CALL"
                continue

            max_tag_len = len(_THINK_OPEN)
            if self._tools_enabled:
                max_tag_len = max(max_tag_len, len(_TOOL_CALL_OPEN))
            holdback = max_tag_len - 1
            if len(self._buffer) > holdback:
                cut = len(self._buffer) - holdback
                emit = self._buffer[:cut]
                self._buffer = self._buffer[cut:]
                if emit:
                    self._has_emitted_content = True
                    out.append(StreamDelta(content=emit))
            break

        return out

    def finish(self) -> List[StreamDelta]:
        out: List[StreamDelta] = []
        if not self._buffer:
            return out
        buf = self._buffer
        self._buffer = ""
        if self._state == "THINK":
            if buf.strip("\r\n"):
                out.append(StreamDelta(reasoning_content=buf.strip("\r\n")))
        elif self._state == "TOOL_CALL":
            if not self._emit_tool_call_deltas(buf, out):
                out.append(StreamDelta(content=f"{_TOOL_CALL_OPEN}{buf}"))
        else:
            if buf and not (self.has_tool_calls and buf.strip() == ""):
                out.append(StreamDelta(content=buf))
        return out
