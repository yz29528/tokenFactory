import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from aiohttp.test_utils import TestServer
import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openai_server import RequestHandle, ResponseStore, ServerConfig, StreamEvent, create_app
from openai_server.protocol import RequestValidationError
from openai_server.responses_api import (
    StoredResponse,
    convert_responses_items_to_messages,
    normalize_responses_input,
    parse_responses_request,
    parse_responses_tool_choice,
    parse_responses_tools,
)

FLAT_WEATHER_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            },
            "required": ["city"],
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "write_note",
        "description": "Write a note",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
]


def _parse_responses_sse(raw_text: str) -> List[Tuple[str, Dict[str, Any]]]:
    """解析 Responses API 的 `event:` + `data:` SSE 帧，并校验不存在 `[DONE]` 结束符。"""
    events: List[Tuple[str, Dict[str, Any]]] = []
    cur_event: Optional[str] = None
    cur_data_lines: List[str] = []

    for line in raw_text.splitlines():
        if line == "":
            if cur_event is not None or cur_data_lines:
                raw_data = "\n".join(cur_data_lines)
                assert raw_data != "[DONE]"
                payload = json.loads(raw_data)
                assert cur_event == payload.get("type")
                events.append((cur_event, payload))
                cur_event = None
                cur_data_lines = []
            continue
        if line.startswith("event: "):
            cur_event = line[len("event: ") :]
        elif line.startswith("data: "):
            cur_data_lines.append(line[len("data: ") :])

    if cur_event is not None or cur_data_lines:
        raw_data = "\n".join(cur_data_lines)
        assert raw_data != "[DONE]"
        payload = json.loads(raw_data)
        assert cur_event == payload.get("type")
        events.append((cur_event, payload))

    return events


class _StubResponsesBackend:
    """支持可控 finish_reason 的异步推理引擎桩，用于端到端校验 Responses API。"""

    def __init__(
        self,
        responder: Callable[[str, Optional[List[int]]], Tuple[List[str], str]],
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
        req_id = f"stub-resp-{self._counter}"
        self.submitted_calls.append(
            {
                "req_id": req_id,
                "prompt_text": prompt_text,
                "max_new_tokens": max_new_tokens,
                "stop_token_ids": stop_token_ids,
            }
        )
        q: "asyncio.Queue[StreamEvent]" = asyncio.Queue()
        pieces, finish_reason = self.responder(prompt_text, stop_token_ids)
        for idx, piece in enumerate(pieces):
            is_last = idx == len(pieces) - 1
            q.put_nowait(
                StreamEvent(
                    delta_text=piece,
                    new_token_count=1,
                    finished=is_last,
                    finish_reason=finish_reason if is_last else None,
                )
            )
        return RequestHandle(req_id=req_id, prompt_tokens=19, queue=q)

    def abort(self, req_id: str) -> None:
        self.aborted_reqs.append(req_id)


def test_responses_protocol_normalization_and_validation() -> None:
    """验证 Responses API input 规范化、tools/tool_choice 解析、instructions 合并、reasoning 映射与错误校验。"""
    store = ResponseStore(max_entries=2)

    # 1. 字符串 input 与结构化多 part message + developer + function_call + reasoning + function_call_output
    str_items = normalize_responses_input("Hello Qwen", store=store)
    assert len(str_items) == 1
    assert str_items[0]["type"] == "message"
    assert str_items[0]["role"] == "user"
    assert str_items[0]["content"] == [{"type": "input_text", "text": "Hello Qwen"}]

    structured_items = normalize_responses_input(
        [
            {"type": "message", "role": "developer", "content": "Follow JSON rules."},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Part A "},
                    {"type": "text", "text": "Part B"},
                ],
            },
            {
                "type": "reasoning",
                "id": "rs_prev",
                "summary": [{"type": "summary_text", "text": "prior thought"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Calling tool..."},
                    {"type": "refusal", "refusal": " (partial)"},
                ],
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": {"city": "Tokyo"},
            },
            {
                "type": "function_call",
                "call_id": "call_2",
                "name": "write_note",
                "arguments": '{"text": "saved"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_text", "text": '{"temp": 22}'}],
            },
            {
                "type": "function_call_output",
                "call_id": "call_2",
                "output": {"ok": True},
            },
        ],
        store=store,
    )
    messages = convert_responses_items_to_messages(
        structured_items, instructions="Top instructions."
    )
    assert messages[0] == {
        "role": "system",
        "content": "Top instructions.\n\nFollow JSON rules.",
    }
    assert messages[1] == {"role": "user", "content": "Part A Part B"}
    # reasoning 项被跳过；两条连续 function_call 合并进紧邻的 assistant 消息中
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "Calling tool... (partial)"
    assert len(messages[2]["tool_calls"]) == 2
    assert messages[2]["tool_calls"][0]["id"] == "call_1"
    assert messages[2]["tool_calls"][1]["id"] == "call_2"
    assert messages[3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": '{"temp": 22}',
    }
    assert messages[4] == {
        "role": "tool",
        "tool_call_id": "call_2",
        "content": '{"ok": true}',
    }

    # 2. flat 与 nested tools / tool_choice 解析
    chat_tools, echo_tools = parse_responses_tools(
        [
            FLAT_WEATHER_TOOLS[0],
            {
                "type": "function",
                "function": {
                    "name": "nested_fn",
                    "description": "fallback",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]
    )
    assert len(chat_tools) == 2
    assert chat_tools[0]["function"]["name"] == "get_weather"
    assert echo_tools[0]["type"] == "function" and echo_tools[0]["name"] == "get_weather"
    assert echo_tools[1]["name"] == "nested_fn"

    assert parse_responses_tool_choice(None, chat_tools) == ("auto", "auto")
    assert parse_responses_tool_choice(None, []) == ("none", "auto")
    assert parse_responses_tool_choice("required", chat_tools) == ("required", "required")
    assert parse_responses_tool_choice(
        {"type": "function", "name": "get_weather"}, chat_tools
    ) == (
        {"type": "function", "function": {"name": "get_weather"}},
        {"type": "function", "name": "get_weather"},
    )

    # 3. ResponseStore 有界淘汰与 item_reference 解析
    msg_a = {"id": "msg_a", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]}
    msg_b = {"id": "msg_b", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "B"}]}
    msg_c = {"id": "msg_c", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "C"}]}
    store.save("resp_1", StoredResponse({"id": "resp_1", "output": []}, [msg_a], [msg_a]))
    store.save("resp_2", StoredResponse({"id": "resp_2", "output": []}, [msg_b], [msg_b]))
    ref_ok = normalize_responses_input([{"type": "item_reference", "id": "msg_b"}], store=store)
    assert ref_ok[0]["id"] == "msg_b"
    # 插入第 3 条触发 max_entries=2 淘汰 resp_1 / msg_a
    store.save("resp_3", StoredResponse({"id": "resp_3", "output": []}, [msg_c], [msg_c]))
    assert store.get("resp_1") is None
    assert store.get_item("msg_a") is None
    assert store.get("resp_2") is not None

    # 4. reasoning.effort -> enable_thinking 映射
    params_think = parse_responses_request(
        body={
            "model": "qwen3.5-2b",
            "input": "Reason carefully",
            "reasoning": {"effort": "high", "summary": "concise"},
        },
        served_model_name="qwen3.5-2b",
        default_max_output_tokens=128,
        store=store,
        supports_thinking=True,
        default_enable_thinking=False,
    )
    assert params_think.enable_thinking is True
    assert params_think.reasoning == {"effort": "high", "summary": "concise"}
    assert params_think.prompt_text.endswith("<|im_start|>assistant\n<think>\n")

    params_nothink = parse_responses_request(
        body={
            "model": "qwen3.5-2b",
            "input": "Fast answer",
            "reasoning": {"effort": "none"},
        },
        served_model_name="qwen3.5-2b",
        default_max_output_tokens=128,
        store=store,
        supports_thinking=True,
        default_enable_thinking=True,
    )
    assert params_nothink.enable_thinking is False
    assert params_nothink.prompt_text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # 5. 参数错误校验 (400 / 404)
    for bad_body, expected_status in [
        ({"model": "other", "input": "hi"}, 404),
        ({"model": "qwen3.5-2b", "input": ""}, 400),
        ({"model": "qwen3.5-2b", "input": []}, 400),
        ({"model": "qwen3.5-2b", "input": [{"type": "unknown"}]}, 400),
        ({"model": "qwen3.5-2b", "input": "hi", "background": True}, 400),
        ({"model": "qwen3.5-2b", "input": "hi", "max_output_tokens": 0}, 400),
        ({"model": "qwen3.5-2b", "input": "hi", "temperature": 2.5}, 400),
        ({"model": "qwen3.5-2b", "input": "hi", "top_p": 0.0}, 400),
        ({"model": "qwen3.5-2b", "input": "hi", "previous_response_id": "resp_missing"}, 404),
        ({"model": "qwen3.5-2b", "input": "hi", "tools": [{"type": "web_search"}]}, 400),
        (
            {
                "model": "qwen3.5-2b",
                "input": "hi",
                "tools": FLAT_WEATHER_TOOLS,
                "tool_choice": {"type": "function", "name": "nonexistent"},
            },
            400,
        ),
    ]:
        with pytest.raises(RequestValidationError) as exc_info:
            parse_responses_request(
                body=bad_body,
                served_model_name="qwen3.5-2b",
                default_max_output_tokens=128,
                store=store,
            )
        assert exc_info.value.status_code == expected_status


def test_responses_api_http_non_streaming_streaming_tools_stateful_and_auth() -> None:
    """端到端 HTTP 验证 /v1/responses（非流式/SSE/工具调用/多轮状态链/GET/DELETE/incomplete/鉴权）。"""

    def _responder(prompt_text: str, stop_token_ids: Optional[List[int]]) -> Tuple[List[str], str]:
        if "<tool_response>" in prompt_text:
            return (
                [
                    "Final reasoning.\n",
                    "</think>\n\n",
                    "The weather in Tokyo ",
                    "is 22°C and sunny.<|im_end|>",
                ],
                "stop",
            )
        if "Be truncated" in prompt_text:
            return (["Partial ", "answer cut"], "length")
        if "<function=get_weather>\n" in prompt_text and prompt_text.endswith(
            "<function=get_weather>\n"
        ):
            return (
                ["<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>"],
                "stop",
            )
        if "# Tools" in prompt_text:
            return (
                [
                    "Should check Tokyo.\n",
                    "</think>\n\n",
                    "<tool_call>\n<function=get_",
                    "weather>\n<parameter=city>\nTokyo\n</parameter>\n",
                    "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>",
                ],
                "stop",
            )
        return (["Hello ", "from Responses API!<|im_end|>"], "stop")

    async def _run() -> None:
        cfg = ServerConfig(
            config_path=str(PROJECT_ROOT / "QWEN 3.5 2B"),
            served_model_name="qwen3.5-2b",
            mock_mini=True,
            api_key="resp-secret",
        )
        stub = _StubResponsesBackend(_responder, supports_thinking=True)
        app = create_app(cfg, backend=stub)  # type: ignore[arg-type]

        async with TestServer(app) as server:
            base_url = str(server.make_url("/")).rstrip("/")
            headers = {"Authorization": "Bearer resp-secret"}
            async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
                # 0. Bearer 鉴权检查与 CORS DELETE 支持
                unauth = await client.post(
                    "/v1/responses", json={"model": "qwen3.5-2b", "input": "hi"}
                )
                assert unauth.status_code == 401
                opt = await client.options("/v1/responses")
                assert opt.status_code == 204
                assert "DELETE" in opt.headers["Access-Control-Allow-Methods"]

                # 1. 非流式纯文本响应
                plain_resp = await client.post(
                    "/v1/responses",
                    headers=headers,
                    json={
                        "model": "qwen3.5-2b",
                        "instructions": "Be helpful.",
                        "input": "Say hello",
                        "temperature": 0.2,
                        "top_p": 0.9,
                        "metadata": {"trace": "t1"},
                    },
                )
                assert plain_resp.status_code == 200
                plain_json = plain_resp.json()
                assert plain_json["object"] == "response"
                assert plain_json["id"].startswith("resp_")
                assert plain_json["status"] == "completed"
                assert plain_json["error"] is None
                assert plain_json["incomplete_details"] is None
                assert plain_json["instructions"] == "Be helpful."
                assert plain_json["temperature"] == 0.2
                assert plain_json["top_p"] == 0.9
                assert plain_json["metadata"] == {"trace": "t1"}
                assert len(plain_json["output"]) == 1
                msg_item = plain_json["output"][0]
                assert msg_item["type"] == "message"
                assert msg_item["role"] == "assistant"
                assert msg_item["status"] == "completed"
                assert msg_item["content"] == [
                    {
                        "type": "output_text",
                        "text": "Hello from Responses API!",
                        "annotations": [],
                        "logprobs": [],
                    }
                ]
                assert plain_json["usage"]["input_tokens"] == 19
                assert plain_json["usage"]["output_tokens"] == 2
                assert plain_json["usage"]["total_tokens"] == 21
                assert stub.submitted_calls[-1]["max_new_tokens"] == 511

                # GET /v1/responses/{id} 与 /input_items 与 DELETE
                got_resp = await client.get(
                    f"/v1/responses/{plain_json['id']}", headers=headers
                )
                assert got_resp.status_code == 200
                assert got_resp.json() == plain_json

                items_resp = await client.get(
                    f"/v1/responses/{plain_json['id']}/input_items", headers=headers
                )
                assert items_resp.status_code == 200
                items_data = items_resp.json()
                assert items_data["object"] == "list"
                assert items_data["has_more"] is False
                assert len(items_data["data"]) == 1
                assert items_data["data"][0]["content"][0]["text"] == "Say hello"

                del_resp = await client.delete(
                    f"/v1/responses/{plain_json['id']}", headers=headers
                )
                assert del_resp.status_code == 200
                assert del_resp.json() == {
                    "id": plain_json["id"],
                    "object": "response.deleted",
                    "deleted": True,
                }
                assert (
                    await client.get(
                        f"/v1/responses/{plain_json['id']}", headers=headers
                    )
                ).status_code == 404

                # 2. 流式 SSE 纯文本响应生命周期与严格递增 sequence_number
                async with client.stream(
                    "POST",
                    "/v1/responses",
                    headers=headers,
                    json={
                        "model": "qwen3.5-2b",
                        "input": "Say hello stream",
                        "stream": True,
                        "store": False,
                    },
                ) as sse_plain:
                    assert sse_plain.status_code == 200
                    assert "text/event-stream" in sse_plain.headers["content-type"]
                    plain_events = _parse_responses_sse(
                        (await sse_plain.aread()).decode("utf-8")
                    )

                assert [e[0] for e in plain_events] == [
                    "response.created",
                    "response.in_progress",
                    "response.output_item.added",
                    "response.content_part.added",
                    "response.output_text.delta",
                    "response.output_text.delta",
                    "response.output_text.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.completed",
                ]
                assert [e[1]["sequence_number"] for e in plain_events] == list(
                    range(len(plain_events))
                )
                deltas_joined = "".join(
                    payload["delta"]
                    for name, payload in plain_events
                    if name == "response.output_text.delta"
                )
                assert deltas_joined == "Hello from Responses API!"
                completed_stream_resp = plain_events[-1][1]["response"]
                assert completed_stream_resp["status"] == "completed"
                assert (
                    completed_stream_resp["output"][0]["content"][0]["text"]
                    == "Hello from Responses API!"
                )
                # store=False 不应持久化
                assert (
                    await client.get(
                        f"/v1/responses/{completed_stream_resp['id']}", headers=headers
                    )
                ).status_code == 404

                # 3. 非流式 tool_call + reasoning，及 stateful previous_response_id 第 2 轮
                turn1_resp = await client.post(
                    "/v1/responses",
                    headers=headers,
                    json={
                        "model": "qwen3.5-2b",
                        "instructions": "You are a weather agent.",
                        "input": "What is the weather in Tokyo?",
                        "tools": FLAT_WEATHER_TOOLS,
                        "reasoning": {"effort": "medium"},
                        "stream": False,
                    },
                )
                assert turn1_resp.status_code == 200
                t1 = turn1_resp.json()
                assert t1["status"] == "completed"
                assert len(t1["output"]) == 2
                assert t1["output"][0]["type"] == "reasoning"
                assert (
                    t1["output"][0]["summary"][0]["text"] == "Should check Tokyo."
                )
                fc_item = t1["output"][1]
                assert fc_item["type"] == "function_call"
                assert fc_item["name"] == "get_weather"
                assert fc_item["call_id"].startswith("call_")
                assert json.loads(fc_item["arguments"]) == {"city": "Tokyo", "days": 2}

                # Stateful Turn 2 using previous_response_id
                turn2_resp = await client.post(
                    "/v1/responses",
                    headers=headers,
                    json={
                        "model": "qwen3.5-2b",
                        "previous_response_id": t1["id"],
                        "input": [
                            {
                                "type": "function_call_output",
                                "call_id": fc_item["call_id"],
                                "output": '{"temp": 22, "condition": "sunny"}',
                            }
                        ],
                        "tools": FLAT_WEATHER_TOOLS,
                        "reasoning": {"effort": "medium"},
                    },
                )
                assert turn2_resp.status_code == 200
                t2 = turn2_resp.json()
                assert t2["previous_response_id"] == t1["id"]
                assert [it["type"] for it in t2["output"]] == ["reasoning", "message"]
                assert (
                    t2["output"][1]["content"][0]["text"]
                    == "The weather in Tokyo is 22°C and sunny."
                )
                # 确认 prompt 中保留了第 1 轮问题、工具调用及工具返回值
                last_prompt = stub.submitted_calls[-1]["prompt_text"]
                assert "What is the weather in Tokyo?" in last_prompt
                assert "<tool_call>" in last_prompt
                assert "<tool_response>" in last_prompt

                # 4. 流式 SSE tool_call + reasoning 与强制指定 tool_choice
                async with client.stream(
                    "POST",
                    "/v1/responses",
                    headers=headers,
                    json={
                        "model": "qwen3.5-2b",
                        "input": "Weather in Tokyo?",
                        "tools": FLAT_WEATHER_TOOLS,
                        "reasoning": {"effort": "high"},
                        "stream": True,
                    },
                ) as sse_tc:
                    assert sse_tc.status_code == 200
                    tc_events = _parse_responses_sse(
                        (await sse_tc.aread()).decode("utf-8")
                    )

                tc_event_names = [e[0] for e in tc_events]
                assert "response.reasoning_summary_text.delta" in tc_event_names
                assert "response.reasoning_summary_text.done" in tc_event_names
                assert "response.function_call_arguments.delta" in tc_event_names
                assert "response.function_call_arguments.done" in tc_event_names
                assert tc_event_names[-1] == "response.completed"
                assert [e[1]["sequence_number"] for e in tc_events] == list(
                    range(len(tc_events))
                )
                done_args_evt = next(
                    e[1]
                    for e in tc_events
                    if e[0] == "response.function_call_arguments.done"
                )
                assert done_args_evt["name"] == "get_weather"
                assert json.loads(done_args_evt["arguments"]) == {
                    "city": "Tokyo",
                    "days": 2,
                }

                # 强制 tool_choice={"type": "function", "name": "get_weather"} + enable_thinking=False
                forced_resp = await client.post(
                    "/v1/responses",
                    headers=headers,
                    json={
                        "model": "qwen3.5-2b",
                        "input": "Paris weather",
                        "tools": FLAT_WEATHER_TOOLS,
                        "tool_choice": {"type": "function", "name": "get_weather"},
                        "reasoning": {"effort": "none"},
                    },
                )
                assert forced_resp.status_code == 200
                forced_out = forced_resp.json()["output"]
                assert len(forced_out) == 1
                assert forced_out[0]["type"] == "function_call"
                assert forced_out[0]["name"] == "get_weather"
                assert json.loads(forced_out[0]["arguments"]) == {"city": "Paris"}

                # 5. 无状态多轮（直接将 t1["output"] 含 reasoning + function_call 与 function_call_output 回传到 input）
                stateless_t2 = await client.post(
                    "/v1/responses",
                    headers=headers,
                    json={
                        "model": "qwen3.5-2b",
                        "store": False,
                        "input": [
                            {"role": "user", "content": "What is the weather in Tokyo?"},
                            *t1["output"],
                            {
                                "type": "function_call_output",
                                "call_id": fc_item["call_id"],
                                "output": '{"temp": 22}',
                            },
                        ],
                        "tools": FLAT_WEATHER_TOOLS,
                        "reasoning": {"effort": "medium"},
                    },
                )
                assert stateless_t2.status_code == 200
                st2_json = stateless_t2.json()
                assert (
                    st2_json["output"][-1]["content"][0]["text"]
                    == "The weather in Tokyo is 22°C and sunny."
                )

                # 6. incomplete_details (finish_reason == "length") 在非流式与流式均正确返回
                inc_resp = await client.post(
                    "/v1/responses",
                    headers=headers,
                    json={
                        "model": "qwen3.5-2b",
                        "input": "Be truncated",
                        "max_output_tokens": 3,
                    },
                )
                assert inc_resp.status_code == 200
                inc_json = inc_resp.json()
                assert inc_json["status"] == "incomplete"
                assert inc_json["incomplete_details"] == {
                    "reason": "max_output_tokens"
                }
                assert inc_json["max_output_tokens"] == 3

                async with client.stream(
                    "POST",
                    "/v1/responses",
                    headers=headers,
                    json={
                        "model": "qwen3.5-2b",
                        "input": "Be truncated",
                        "max_output_tokens": 3,
                        "stream": True,
                    },
                ) as sse_inc:
                    assert sse_inc.status_code == 200
                    inc_events = _parse_responses_sse(
                        (await sse_inc.aread()).decode("utf-8")
                    )
                assert inc_events[-1][0] == "response.incomplete"
                assert inc_events[-1][1]["response"]["incomplete_details"] == {
                    "reason": "max_output_tokens"
                }

        # 7. 验证显式配置 ServerConfig.default_max_tokens 时生效
        cfg_custom = ServerConfig(
            config_path=str(PROJECT_ROOT / "QWEN 3.5 2B"),
            served_model_name="qwen3.5-2b",
            mock_mini=True,
            default_max_tokens=120,
        )
        stub_custom = _StubResponsesBackend(_responder, supports_thinking=True)
        app_custom = create_app(cfg_custom, backend=stub_custom)  # type: ignore[arg-type]
        async with TestServer(app_custom) as server_custom:
            custom_url = str(server_custom.make_url("/")).rstrip("/")
            async with httpx.AsyncClient(base_url=custom_url, timeout=30.0) as client_custom:
                r_resp = await client_custom.post(
                    "/v1/responses",
                    json={"model": "qwen3.5-2b", "input": "hello"},
                )
                assert r_resp.status_code == 200
                assert stub_custom.submitted_calls[-1]["max_new_tokens"] == 120

                r_chat = await client_custom.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3.5-2b",
                        "messages": [{"role": "user", "content": "hello"}],
                    },
                )
                assert r_chat.status_code == 200
                assert stub_custom.submitted_calls[-1]["max_new_tokens"] == 120

    asyncio.run(_run())


def test_responses_api_with_real_mini_engine() -> None:
    """启动真实 mock_mini 三进程推理引擎，端到端验证 /v1/responses 非流式/流式一致性与断连中止清理。"""

    async def _run() -> None:
        cfg = ServerConfig(
            config_path=str(PROJECT_ROOT / "QWEN 3.5 2B"),
            mock_mini=True,
            enable_mtp=True,
            max_reqs=4,
            max_context_len=64,
            max_total_tokens=256,
            max_snapshots=8,
            chunked_prefill_size=4,
            snapshot_interval=4,
            startup_timeout=60.0,
        )
        app = create_app(cfg)
        async with TestServer(app) as server:
            base_url = str(server.make_url("/")).rstrip("/")
            async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as client:
                req_payload = {
                    "model": "qwen3.5-2b-mini",
                    "instructions": "be concise",
                    "input": "hello responses engine",
                    "max_output_tokens": 5,
                    "temperature": 0.0,
                    "stream": False,
                }
                non_stream = await client.post("/v1/responses", json=req_payload)
                assert non_stream.status_code == 200
                ns_json = non_stream.json()
                assert ns_json["status"] == "incomplete"
                assert ns_json["incomplete_details"] == {"reason": "max_output_tokens"}
                ns_text = ns_json["output"][0]["content"][0]["text"]
                assert ns_text and "[chunk_only]" not in ns_text
                assert ns_json["usage"]["input_tokens"] > 0
                assert ns_json["usage"]["output_tokens"] == 5

                # GET 存储结果一致性
                stored = await client.get(f"/v1/responses/{ns_json['id']}")
                assert stored.status_code == 200
                assert stored.json() == ns_json

                # 流式贪婪输出与非流式完全一致
                async with client.stream(
                    "POST",
                    "/v1/responses",
                    json={**req_payload, "stream": True},
                ) as sse_resp:
                    assert sse_resp.status_code == 200
                    events = _parse_responses_sse(
                        (await sse_resp.aread()).decode("utf-8")
                    )
                stream_deltas = [
                    p["delta"]
                    for name, p in events
                    if name == "response.output_text.delta"
                ]
                assert "".join(stream_deltas) == ns_text
                final_evt_name, final_evt_payload = events[-1]
                assert final_evt_name == "response.incomplete"
                assert final_evt_payload["response"]["usage"] == ns_json["usage"]

                # 多次流式提前断连验证无槽位泄漏
                for _ in range(4):
                    async with client.stream(
                        "POST",
                        "/v1/responses",
                        json={
                            "model": "qwen3.5-2b-mini",
                            "input": "abort test",
                            "max_output_tokens": 20,
                            "temperature": 0.0,
                            "stream": True,
                        },
                    ) as resp:
                        assert resp.status_code == 200
                        async for line in resp.aiter_lines():
                            if line.startswith("data: "):
                                break

                await asyncio.sleep(0.1)
                healthy = await client.post(
                    "/v1/responses",
                    json={
                        "model": "qwen3.5-2b-mini",
                        "input": "still works",
                        "max_output_tokens": 3,
                        "temperature": 0.0,
                    },
                )
                assert healthy.status_code == 200
                assert healthy.json()["usage"]["output_tokens"] == 3

    asyncio.run(_run())
