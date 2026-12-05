import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from aiohttp.test_utils import TestServer
import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine import Request, Scheduler, TokenizerManager
from openai_server import RequestHandle, ServerConfig, StreamEvent, create_app
from openai_server.protocol import RequestValidationError
from openai_server.tool_parser import (
    StreamingChatOutputParser,
    format_qwen3_5_chat_prompt,
    parse_assistant_output,
    parse_tool_call_block,
    parse_tool_choice,
    parse_tools,
)
from qwen3_8 import Qwen3_8Config

WEATHER_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "precise": {"type": "boolean"},
                    "ratio": {"type": "number"},
                    "meta": {"type": "object"},
                    "tags": {"type": "array"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_note",
            "description": "Write a multi-line note",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["title", "body"],
            },
        },
    },
]


def test_tool_schema_and_qwen3_5_xml_and_hermes_parsing() -> None:
    """验证 OpenAI tools/tool_choice 校验、Qwen 3.5 XML 参数类型转换、多工具并行解析及 Hermes JSON 回退。"""
    parsed_tools = parse_tools(WEATHER_TOOLS)
    assert len(parsed_tools) == 2
    assert parse_tool_choice(None, parsed_tools) == "auto"
    assert parse_tool_choice("required", parsed_tools) == "required"
    assert parse_tool_choice(
        {"type": "function", "function": {"name": "get_weather"}}, parsed_tools
    ) == {"type": "function", "function": {"name": "get_weather"}}

    with pytest.raises(RequestValidationError):
        parse_tool_choice("required", [])
    with pytest.raises(RequestValidationError):
        parse_tool_choice(
            {"type": "function", "function": {"name": "unknown_fn"}}, parsed_tools
        )

    # 1. XML 多参数类型转换（含 integer/boolean/number/object/array/string）与多行字符串
    xml_inner = (
        "\n<function=get_weather>\n"
        "<parameter=city>\n010-Tokyo\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "<parameter=precise>\ntrue\n</parameter>\n"
        "<parameter=ratio>\n0.75\n</parameter>\n"
        "<parameter=meta>\n{\"unit\": \"celsius\"}\n</parameter>\n"
        "<parameter=tags>\n[\"now\", \"hourly\"]\n</parameter>\n"
        "</function>\n"
    )
    calls = parse_tool_call_block(xml_inner, tools=parsed_tools)
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "get_weather"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args == {
        "city": "010-Tokyo",
        "days": 3,
        "precise": True,
        "ratio": 0.75,
        "meta": {"unit": "celsius"},
        "tags": ["now", "hourly"],
    }

    # 2. 多行内容保留（仅剥离模板首尾各 1 个换行）
    multiline_xml = (
        "\n<function=write_note>\n"
        "<parameter=title>\nMeeting\n</parameter>\n"
        "<parameter=body>\nline 1\nline 2\n\nline 4\n</parameter>\n"
        "</function>\n"
    )
    note_calls = parse_tool_call_block(multiline_xml, tools=parsed_tools)
    assert json.loads(note_calls[0]["function"]["arguments"]) == {
        "title": "Meeting",
        "body": "line 1\nline 2\n\nline 4",
    }

    # 3. 并行多个 <tool_call> 与 <think> 推理分离
    raw_multi = (
        "Need two calls.\n</think>\n\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    )
    out = parse_assistant_output(raw_multi, tools=parsed_tools, in_think=True)
    assert out.reasoning_content == "Need two calls."
    assert out.content is None
    assert len(out.tool_calls) == 2
    assert json.loads(out.tool_calls[0]["function"]["arguments"]) == {"city": "Tokyo"}
    assert json.loads(out.tool_calls[1]["function"]["arguments"]) == {"city": "Paris"}

    # 4. Hermes JSON 回退解析
    hermes_calls = parse_tool_call_block(
        '{"name": "get_weather", "arguments": {"city": "Beijing", "days": 2}}',
        tools=parsed_tools,
    )
    assert len(hermes_calls) == 1
    assert hermes_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(hermes_calls[0]["function"]["arguments"]) == {
        "city": "Beijing",
        "days": 2,
    }


def test_qwen3_5_prompt_formatting_and_streaming_parser() -> None:
    """验证多轮 tool_calls + tool_response 模板拼接，以及 StreamingChatOutputParser 在 1-3 字符任意切分下的流式解析。"""
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Weather in Tokyo and Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Tokyo"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 22}'},
        {"role": "tool", "tool_call_id": "call_2", "content": '{"temp": 15}'},
    ]
    prompt, prefix = format_qwen3_5_chat_prompt(
        messages, tools=WEATHER_TOOLS, tool_choice="auto", enable_thinking=False
    )
    assert prefix == ""
    assert "<tools>" in prompt
    assert "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>" in prompt
    assert (
        "<|im_start|>user\n<tool_response>\n{\"temp\": 22}\n</tool_response>\n"
        "<tool_response>\n{\"temp\": 15}\n</tool_response><|im_end|>\n"
    ) in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # forced tool_choice 生成 prefill_prefix
    _, req_prefix = format_qwen3_5_chat_prompt(
        [{"role": "user", "content": "hi"}],
        tools=WEATHER_TOOLS,
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        enable_thinking=False,
    )
    assert req_prefix == "<tool_call>\n<function=get_weather>\n"

    # 1-to-3 字符切片流式解析：含 <think> + 前导说明 + 2 个 <tool_call>
    sample = (
        "Let me reason.\n</think>\n\n"
        "Checking now.\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=write_note>\n<parameter=title>\nLog\n</parameter>\n<parameter=body>\nok\n</parameter>\n</function>\n</tool_call>"
    )
    for step in (1, 2, 3):
        parser = StreamingChatOutputParser(
            tools=WEATHER_TOOLS, tools_enabled=True, in_think=True
        )
        reason_parts: List[str] = []
        content_parts: List[str] = []
        tool_accum: Dict[int, Dict[str, Any]] = {}

        for i in range(0, len(sample), step):
            deltas = parser.feed(sample[i : i + step])
            for d in deltas:
                if d.reasoning_content:
                    reason_parts.append(d.reasoning_content)
                if d.content:
                    content_parts.append(d.content)
                if d.tool_calls:
                    for tc in d.tool_calls:
                        entry = tool_accum.setdefault(
                            tc["index"], {"id": "", "name": "", "arguments": ""}
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function", {})
                        if fn.get("name"):
                            entry["name"] = fn["name"]
                        if "arguments" in fn:
                            entry["arguments"] += fn["arguments"]

        for d in parser.finish():
            if d.reasoning_content:
                reason_parts.append(d.reasoning_content)
            if d.content:
                content_parts.append(d.content)
            if d.tool_calls:
                for tc in d.tool_calls:
                    entry = tool_accum.setdefault(
                        tc["index"], {"id": "", "name": "", "arguments": ""}
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function", {})
                    if fn.get("name"):
                        entry["name"] = fn["name"]
                    if "arguments" in fn:
                        entry["arguments"] += fn["arguments"]

        assert parser.has_tool_calls is True
        assert "".join(reason_parts).strip() == "Let me reason."
        assert "".join(content_parts).strip() == "Checking now."
        assert "<tool_call>" not in "".join(content_parts)
        assert "</think>" not in "".join(content_parts)
        assert len(tool_accum) == 2
        assert tool_accum[0]["name"] == "get_weather"
        assert json.loads(tool_accum[0]["arguments"]) == {"city": "Tokyo"}
        assert tool_accum[1]["name"] == "write_note"
        assert json.loads(tool_accum[1]["arguments"]) == {"title": "Log", "body": "ok"}


class _StubBackend:
    """用于确定性端到端 HTTP 协议测试的异步引擎桩。"""

    def __init__(
        self,
        responder: Callable[[str, Optional[List[int]]], List[str]],
        supports_thinking: bool = True,
        chat_stop_token_ids: Optional[List[int]] = None,
    ):
        self.responder = responder
        self.supports_thinking = supports_thinking
        self.chat_stop_token_ids = chat_stop_token_ids or [248046, 248044]
        self.tokenizer_manager = SimpleNamespace(max_context_len=512)
        self.is_ready = True
        self.submitted_calls: List[Dict[str, Any]] = []
        self.aborted_reqs: List[str] = []
        self._counter = 0

    async def start(self) -> None:
        self.is_ready = True

    async def shutdown(self) -> None:
        self.is_ready = False

    def decode_token_ids(self, token_ids: Any) -> str:
        return "".join(str(x) for x in token_ids)

    async def submit(
        self,
        prompt_text: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        prompt_ids: Optional[List[int]] = None,
        stop_token_ids: Optional[List[int]] = None,
    ) -> RequestHandle:
        self._counter += 1
        req_id = f"stub-{self._counter}"
        self.submitted_calls.append(
            {
                "req_id": req_id,
                "prompt_text": prompt_text,
                "max_new_tokens": max_new_tokens,
                "stop_token_ids": stop_token_ids,
            }
        )
        q: "asyncio.Queue[StreamEvent]" = asyncio.Queue()
        pieces = self.responder(prompt_text, stop_token_ids)
        for idx, piece in enumerate(pieces):
            is_last = idx == len(pieces) - 1
            q.put_nowait(
                StreamEvent(
                    delta_text=piece,
                    new_token_count=1,
                    finished=is_last,
                    finish_reason="stop" if is_last else None,
                )
            )
        return RequestHandle(req_id=req_id, prompt_tokens=24, queue=q)

    def abort(self, req_id: str) -> None:
        self.aborted_reqs.append(req_id)


def test_openai_http_tool_calling_non_streaming_and_streaming() -> None:
    """端到端 HTTP 验证 /v1/chat/completions 在非流式与 SSE 流式下的工具调用、thinking、tool_choice 与多轮回传。"""

    def _responder(prompt_text: str, stop_token_ids: Optional[List[int]]) -> List[str]:
        if "<tool_response>" in prompt_text:
            return [
                "Thinking final.\n",
                "</think>\n\n",
                "The weather in Tokyo is ",
                "22°C and sunny.<|im_end|>",
            ]
        if "<function=get_weather>\n" in prompt_text and prompt_text.endswith(
            "<function=get_weather>\n"
        ):
            # tool_choice 指定了函数，prompt 末尾已含 <tool_call>\n<function=get_weather>\n
            return [
                "<parameter=city>\nParis",
                "\n</parameter>\n</function>\n</tool_call><|im_end|>",
            ]
        if "<tool_call>\n" in prompt_text and prompt_text.endswith("<tool_call>\n"):
            # tool_choice="required"，prompt 末尾已含 <tool_call>\n
            return [
                "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call><|im_end|>"
            ]
        if "# Tools" in prompt_text:
            # 普通 tools + enable_thinking=True
            return [
                "I should call ",
                "get_weather.\n</think>\n\n",
                "<tool_call>\n<function=get_",
                "weather>\n<parameter=city>\nTokyo\n</parameter>\n",
                "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>",
            ]
        return ["No tools enabled.<|im_end|>"]

    async def _run() -> None:
        cfg = ServerConfig(
            config_path=str(PROJECT_ROOT / "QWEN 3.5 2B"),
            served_model_name="qwen3.5-2b",
            mock_mini=True,
        )
        stub = _StubBackend(_responder, supports_thinking=True)
        app = create_app(cfg, backend=stub)  # type: ignore[arg-type]

        async with TestServer(app) as server:
            base_url = str(server.make_url("/")).rstrip("/")
            async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
                # 1. 非流式 tool_call + enable_thinking=True
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3.5-2b",
                        "messages": [{"role": "user", "content": "Tokyo weather?"}],
                        "tools": WEATHER_TOOLS,
                        "tool_choice": "auto",
                        "enable_thinking": True,
                        "stream": False,
                    },
                )
                assert resp.status_code == 200
                data = resp.json()
                choice = data["choices"][0]
                assert choice["finish_reason"] == "tool_calls"
                msg = choice["message"]
                assert msg["content"] is None
                assert msg["reasoning_content"] == "I should call get_weather."
                assert len(msg["tool_calls"]) == 1
                tc = msg["tool_calls"][0]
                assert tc["type"] == "function"
                assert tc["function"]["name"] == "get_weather"
                assert json.loads(tc["function"]["arguments"]) == {
                    "city": "Tokyo",
                    "days": 2,
                }
                assert stub.submitted_calls[-1]["stop_token_ids"] == [248046, 248044]

                # 2. 流式 SSE tool_call + reasoning_content + include_usage
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3.5-2b",
                        "messages": [{"role": "user", "content": "Tokyo weather?"}],
                        "tools": WEATHER_TOOLS,
                        "enable_thinking": True,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ) as sse_resp:
                    assert sse_resp.status_code == 200
                    raw_sse = (await sse_resp.aread()).decode("utf-8")

                events = []
                for line in raw_sse.splitlines():
                    if line.startswith("data: "):
                        body_str = line[6:]
                        events.append(
                            "[DONE]" if body_str == "[DONE]" else json.loads(body_str)
                        )
                assert events[-1] == "[DONE]"
                chunks = events[:-1]

                reason_acc: List[str] = []
                content_acc: List[str] = []
                tc_acc: Dict[int, Dict[str, Any]] = {}
                finish_reason = None
                usage_obj = None
                for c in chunks:
                    if not c["choices"]:
                        usage_obj = c.get("usage")
                        continue
                    ch = c["choices"][0]
                    if ch["finish_reason"] is not None:
                        finish_reason = ch["finish_reason"]
                    delta = ch["delta"]
                    if delta.get("reasoning_content"):
                        reason_acc.append(delta["reasoning_content"])
                    if delta.get("content"):
                        content_acc.append(delta["content"])
                    for item in delta.get("tool_calls", []):
                        entry = tc_acc.setdefault(
                            item["index"], {"id": "", "name": "", "arguments": ""}
                        )
                        if item.get("id"):
                            entry["id"] = item["id"]
                        fn = item.get("function", {})
                        if fn.get("name"):
                            entry["name"] = fn["name"]
                        if "arguments" in fn:
                            entry["arguments"] += fn["arguments"]

                assert finish_reason == "tool_calls"
                assert "".join(reason_acc).strip() == "I should call get_weather."
                assert "".join(content_acc) == ""
                assert len(tc_acc) == 1
                assert tc_acc[0]["name"] == "get_weather"
                assert json.loads(tc_acc[0]["arguments"]) == {
                    "city": "Tokyo",
                    "days": 2,
                }
                assert usage_obj is not None and usage_obj["completion_tokens"] == 5

                # 3. tool_choice="none" 不注入工具定义
                none_resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3.5-2b",
                        "messages": [{"role": "user", "content": "Hello"}],
                        "tools": WEATHER_TOOLS,
                        "tool_choice": "none",
                        "enable_thinking": False,
                    },
                )
                assert none_resp.status_code == 200
                assert none_resp.json()["choices"][0]["finish_reason"] == "stop"
                assert none_resp.json()["choices"][0]["message"]["content"] == "No tools enabled."
                assert "# Tools" not in stub.submitted_calls[-1]["prompt_text"]

                # 4. 指定函数 tool_choice（触发 prefill_prefix 自动补全解析）
                forced_resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3.5-2b",
                        "messages": [{"role": "user", "content": "Paris?"}],
                        "tools": WEATHER_TOOLS,
                        "tool_choice": {
                            "type": "function",
                            "function": {"name": "get_weather"},
                        },
                        "enable_thinking": False,
                    },
                )
                assert forced_resp.status_code == 200
                forced_choice = forced_resp.json()["choices"][0]
                assert forced_choice["finish_reason"] == "tool_calls"
                assert (
                    json.loads(
                        forced_choice["message"]["tool_calls"][0]["function"]["arguments"]
                    )
                    == {"city": "Paris"}
                )

                # 5. 非法 tool_choice 返回 400
                bad_choice = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3.5-2b",
                        "messages": [{"role": "user", "content": "Hi"}],
                        "tools": WEATHER_TOOLS,
                        "tool_choice": {
                            "type": "function",
                            "function": {"name": "missing"},
                        },
                    },
                )
                assert bad_choice.status_code == 400

                # 6. 多轮回传 tool 结果生成最终文本回复
                turn2_resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3.5-2b",
                        "messages": [
                            {"role": "user", "content": "Tokyo weather?"},
                            msg,
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": '{"city": "Tokyo", "temp": 22, "condition": "sunny"}',
                            },
                        ],
                        "tools": WEATHER_TOOLS,
                        "enable_thinking": True,
                    },
                )
                assert turn2_resp.status_code == 200
                t2_choice = turn2_resp.json()["choices"][0]
                assert t2_choice["finish_reason"] == "stop"
                assert t2_choice["message"]["content"] == "The weather in Tokyo is 22°C and sunny."
                assert t2_choice["message"]["reasoning_content"] == "Thinking final."

    asyncio.run(_run())


def test_multi_stop_token_ids_and_real_tokenizer_integration() -> None:
    """验证 Scheduler / ModelRunner 对额外 stop_token_ids（如 <|im_end|>）在非 MTP 与 MTP 下均可准确停止与回滚。"""
    tok_path = PROJECT_ROOT / "QWEN 3.5 2B" / "tokenizer.json"
    if not tok_path.is_file():
        pytest.skip("本地未找到 QWEN 3.5 2B/tokenizer.json")

    import torch

    torch.manual_seed(42)
    cfg = Qwen3_8Config.from_pretrained(PROJECT_ROOT / "QWEN 3.5 2B")
    mini_cfg = replace(
        cfg,
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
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
        linear_num_value_heads=2,
        linear_value_head_dim=16,
        tie_word_embeddings=False,
        eos_token_id=200,
    )

    # 1. 验证 TokenizerManager 正确解析真实 tokenizer.json 的 chat_stop_token_ids 与 supports_thinking
    tm = TokenizerManager(
        config=cfg,
        max_reqs=2,
        max_context_len=64,
        max_total_tokens=128,
        tokenizer_path=str(tok_path),
    )
    assert 248046 in tm.chat_stop_token_ids
    assert 248044 in tm.chat_stop_token_ids
    assert tm.supports_thinking is True
    encoded = tm.encode("<|im_start|>user\nHi<|im_end|>\n")
    assert encoded[0] == 248045 and 248046 in encoded

    # 2. 验证 Scheduler 在非 MTP 与 MTP verify 下都能被额外 stop_token_id=155 拦截并标为 finish_reason='stop'
    for use_mtp in (False, True):
        sched = Scheduler(
            config=mini_cfg,
            max_reqs=2,
            max_context_len=32,
            max_total_tokens=64,
            max_snapshots=4,
            chunked_prefill_size=8,
            device="cpu",
            enable_mtp=use_mtp,
        )
        # 先探测模型在 prompt=[10, 20, 30] 下生成的第 2 个贪婪 token
        probe = Request("probe", "p", [10, 20, 30], max_new_tokens=3, temperature=0.0)
        sched.waiting_queue.append(probe)
        while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
            sched.step()
        tok1, tok2 = probe.output_ids[0], probe.output_ids[1]
        assert tok2 != mini_cfg.eos_token_id and tok1 != tok2

        req = Request(
            "stop_req",
            "p",
            [10, 20, 30],
            max_new_tokens=5,
            eos_token_id=mini_cfg.eos_token_id,
            temperature=0.0,
            stop_token_ids=[tok2],
        )
        sched.waiting_queue.append(req)
        if use_mtp:
            sched.step()
            req.pending_draft_token = tok2
            last_out = sched.step()
        else:
            last_out = None
            while sched.waiting_queue or sched.inflight_prefill_queue or sched.running_batch:
                last_out = sched.step()
        assert req.is_finished()
        assert req.output_ids == [tok1, tok2]
        assert req.finish_reason == "stop"
        assert last_out is not None and last_out.finish_reasons == ["stop"]
