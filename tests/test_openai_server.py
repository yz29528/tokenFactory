import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

from aiohttp.test_utils import TestServer
import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openai_server import ServerConfig, create_app
from openai_server.protocol import (
    RequestValidationError,
    StopSequenceFilter,
    format_chat_messages,
)


def _parse_sse_lines(raw_text: str) -> List[Any]:
    events: List[Any] = []
    for line in raw_text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            events.append("[DONE]")
        else:
            events.append(json.loads(payload))
    return events


def test_protocol_chatml_and_stop_filter() -> None:
    """验证 ChatML 模板拼接（含多段文本数组）与跨 Chunk 停用词过滤逻辑。"""
    prompt = format_chat_messages(
        [
            {"role": "system", "content": "You are helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello "},
                    {"type": "text", "text": "Qwen!"},
                ],
            },
        ]
    )
    assert prompt == (
        "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\nHello Qwen!<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    with pytest.raises(RequestValidationError) as exc_info:
        format_chat_messages([])
    assert exc_info.value.status_code == 400

    with pytest.raises(RequestValidationError):
        format_chat_messages([{"role": "invalid_role", "content": "hi"}])

    with pytest.raises(RequestValidationError):
        format_chat_messages(
            [{"role": "user", "content": [{"type": "image_url", "url": "x"}]}]
        )

    # 跨多个流式分片拆分停用词 "STOP_HERE"，验证绝不提前泄漏且在命中时立即截断
    flt = StopSequenceFilter(user_stops=["STOP_HERE", "ALT_STOP"])
    pieces: List[str] = []
    stopped = False
    for delta in ("hello ", "world ", "STO", "P_HER", "E extra tail"):
        out, matched = flt.feed(delta)
        if out:
            pieces.append(out)
        if matched:
            stopped = True
            break
    assert stopped is True
    assert flt.matched_user_stop is True
    assert "".join(pieces) == "hello world "

    # 尾部自带特殊结束标记 <|im_end|> 时在 flush(strip_special_eos=True) 中清理
    flt2 = StopSequenceFilter(user_stops=[])
    emitted: List[str] = []
    for delta in ("answer ", "done<|im_", "end|>"):
        out, matched = flt2.feed(delta)
        if out:
            emitted.append(out)
        if matched:
            break
    emitted.append(flt2.flush(strip_special_eos=True))
    assert "".join(emitted) == "answer done"


def test_openai_server_endpoints_chat_completions_and_streaming() -> None:
    """启动真实 aiohttp TestServer 与三进程推理引擎，端到端验证 /health、/v1/models、/v1/chat/completions 与 /v1/completions。"""

    async def _run() -> None:
        cfg = ServerConfig(
            config_path=str(PROJECT_ROOT / "QWEN 3.5 2B"),
            mock_mini=True,
            enable_mtp=True,
            max_reqs=8,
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
                # 1. /health & /v1/models & CORS OPTIONS
                health_resp = await client.get("/health")
                assert health_resp.status_code == 200
                health_data = health_resp.json()
                assert health_data["status"] == "ok"
                assert health_data["ready"] is True
                assert health_data["model"] == "qwen3.5-2b-mini"

                models_resp = await client.get("/v1/models")
                assert models_resp.status_code == 200
                models_data = models_resp.json()
                assert models_data["object"] == "list"
                assert [m["id"] for m in models_data["data"]] == ["qwen3.5-2b-mini"]

                model_resp = await client.get("/v1/models/qwen3.5-2b-mini")
                assert model_resp.status_code == 200
                assert model_resp.json()["id"] == "qwen3.5-2b-mini"

                missing_model = await client.get("/v1/models/non-existent")
                assert missing_model.status_code == 404
                assert missing_model.json()["error"]["code"] == "model_not_found"

                opt_resp = await client.options("/v1/chat/completions")
                assert opt_resp.status_code == 204
                assert opt_resp.headers["Access-Control-Allow-Origin"] == "*"

                # 2. /v1/chat/completions (stream=False, greedy)
                chat_payload = {
                    "model": "qwen3.5-2b-mini",
                    "messages": [
                        {"role": "system", "content": "be concise"},
                        {"role": "user", "content": "hello hybrid engine"},
                    ],
                    "max_tokens": 5,
                    "temperature": 0.0,
                    "stream": False,
                }
                chat_resp = await client.post("/v1/chat/completions", json=chat_payload)
                assert chat_resp.status_code == 200
                chat_json = chat_resp.json()
                assert chat_json["object"] == "chat.completion"
                assert chat_json["id"].startswith("chatcmpl-")
                assert len(chat_json["choices"]) == 1
                choice = chat_json["choices"][0]
                assert choice["message"]["role"] == "assistant"
                non_stream_content = choice["message"]["content"]
                assert non_stream_content
                assert "[chunk_only]" not in non_stream_content
                assert choice["finish_reason"] in ("length", "stop")
                assert chat_json["usage"]["prompt_tokens"] > 0
                assert chat_json["usage"]["completion_tokens"] == 5
                assert (
                    chat_json["usage"]["total_tokens"]
                    == chat_json["usage"]["prompt_tokens"] + 5
                )

                # 3. /v1/chat/completions (stream=True + include_usage) 与非流式贪婪输出完全等价
                stream_payload = {
                    **chat_payload,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                async with client.stream(
                    "POST", "/v1/chat/completions", json=stream_payload
                ) as sse_resp:
                    assert sse_resp.status_code == 200
                    assert "text/event-stream" in sse_resp.headers["content-type"]
                    assert sse_resp.headers["Access-Control-Allow-Origin"] == "*"
                    raw_sse = (await sse_resp.aread()).decode("utf-8")

                events = _parse_sse_lines(raw_sse)
                assert events[-1] == "[DONE]"
                chunk_objs = events[:-1]
                assert chunk_objs[0]["choices"][0]["delta"] == {
                    "role": "assistant",
                    "content": "",
                }
                stream_deltas = [
                    c["choices"][0]["delta"].get("content", "")
                    for c in chunk_objs
                    if c["choices"]
                ]
                assert "".join(stream_deltas) == non_stream_content
                assert "[chunk_only]" not in "".join(stream_deltas)
                assert chunk_objs[-2]["choices"][0]["finish_reason"] in (
                    "length",
                    "stop",
                )
                usage_chunk = chunk_objs[-1]
                assert usage_chunk["choices"] == []
                assert usage_chunk["usage"] == chat_json["usage"]

                # 4. /v1/completions: 字符串 prompt (含 echo=True & stop 提前终止)
                cmpl_base_resp = await client.post(
                    "/v1/completions",
                    json={
                        "model": "qwen3.5-2b-mini",
                        "prompt": "radix cache prefix test",
                        "max_tokens": 5,
                        "temperature": 0.0,
                        "echo": True,
                    },
                )
                assert cmpl_base_resp.status_code == 200
                cmpl_base = cmpl_base_resp.json()
                assert cmpl_base["object"] == "text_completion"
                full_echo_text = cmpl_base["choices"][0]["text"]
                assert full_echo_text.startswith("radix cache prefix test")
                gen_only = full_echo_text[len("radix cache prefix test") :]
                assert gen_only and "[chunk_only]" not in gen_only

                # 使用第 1 个生成词作为 stop 序列，验证提前停止生效且非流式/流式均可截断
                first_piece = gen_only.split()[0]
                cmpl_stop_resp = await client.post(
                    "/v1/completions",
                    json={
                        "model": "qwen3.5-2b-mini",
                        "prompt": "radix cache prefix test",
                        "max_tokens": 5,
                        "temperature": 0.0,
                        "stop": first_piece,
                    },
                )
                assert cmpl_stop_resp.status_code == 200
                cmpl_stop = cmpl_stop_resp.json()
                assert cmpl_stop["choices"][0]["finish_reason"] == "stop"
                assert first_piece not in cmpl_stop["choices"][0]["text"]
                assert cmpl_stop["usage"]["completion_tokens"] <= 5

                # 5. /v1/completions: token IDs 列表输入（stream=False & stream=True）
                tok_cmpl_resp = await client.post(
                    "/v1/completions",
                    json={
                        "model": "qwen3.5-2b-mini",
                        "prompt": [10, 20, 30, 40],
                        "max_tokens": 3,
                        "temperature": 0.0,
                    },
                )
                assert tok_cmpl_resp.status_code == 200
                tok_cmpl = tok_cmpl_resp.json()
                assert tok_cmpl["usage"]["prompt_tokens"] == 4
                assert tok_cmpl["usage"]["completion_tokens"] == 3
                assert tok_cmpl["choices"][0]["text"]

                async with client.stream(
                    "POST",
                    "/v1/completions",
                    json={
                        "model": "qwen3.5-2b-mini",
                        "prompt": [10, 20, 30, 40],
                        "max_tokens": 3,
                        "temperature": 0.0,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ) as tok_sse:
                    assert tok_sse.status_code == 200
                    tok_events = _parse_sse_lines(
                        (await tok_sse.aread()).decode("utf-8")
                    )
                assert tok_events[-1] == "[DONE]"
                tok_stream_text = "".join(
                    e["choices"][0]["text"] for e in tok_events[:-1] if e["choices"]
                )
                assert tok_stream_text == tok_cmpl["choices"][0]["text"]

    asyncio.run(_run())


def test_openai_server_concurrent_batching_and_abort_and_auth() -> None:
    """验证多请求并发组批一致性、流式客户端断开中止无槽位泄漏、Bearer 鉴权与 OpenAI 错误码。"""

    async def _run() -> None:
        cfg = ServerConfig(
            config_path=str(PROJECT_ROOT / "QWEN 3.5 2B"),
            mock_mini=True,
            enable_mtp=False,
            max_reqs=4,
            max_context_len=64,
            max_total_tokens=128,
            max_snapshots=8,
            chunked_prefill_size=4,
            snapshot_interval=4,
            startup_timeout=60.0,
            api_key="test-secret-key",
        )
        app = create_app(cfg)
        async with TestServer(app) as server:
            base_url = str(server.make_url("/")).rstrip("/")
            auth_headers = {"Authorization": "Bearer test-secret-key"}
            async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as client:
                # 1. 鉴权校验：/health 免鉴权，/v1/* 未带或错带 Key 返回 401
                assert (await client.get("/health")).status_code == 200
                unauth = await client.get("/v1/models")
                assert unauth.status_code == 401
                assert unauth.json()["error"]["type"] == "authentication_error"

                wrong_auth = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer wrong"},
                    json={
                        "model": "qwen3.5-2b-mini",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert wrong_auth.status_code == 401

                # 2. 参数错误校验 (400 / 404)
                bad_json = await client.post(
                    "/v1/chat/completions",
                    headers={**auth_headers, "Content-Type": "application/json"},
                    content=b"{not-valid-json",
                )
                assert bad_json.status_code == 400

                empty_msgs = await client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json={"model": "qwen3.5-2b-mini", "messages": []},
                )
                assert empty_msgs.status_code == 400

                bad_n = await client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json={
                        "model": "qwen3.5-2b-mini",
                        "messages": [{"role": "user", "content": "hi"}],
                        "n": 2,
                    },
                )
                assert bad_n.status_code == 400

                bad_top_p = await client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json={
                        "model": "qwen3.5-2b-mini",
                        "messages": [{"role": "user", "content": "hi"}],
                        "top_p": 0.0,
                    },
                )
                assert bad_top_p.status_code == 400

                wrong_model = await client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json={
                        "model": "other-model",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert wrong_model.status_code == 404
                assert wrong_model.json()["error"]["code"] == "model_not_found"

                # 3. 3 个共享前缀并发请求组批 + top_p 采样路径
                req_payloads = [
                    {
                        "model": "qwen3.5-2b-mini",
                        "messages": [
                            {"role": "system", "content": "shared prefix system"},
                            {"role": "user", "content": f"question {idx}"},
                        ],
                        "max_tokens": 4,
                        "temperature": 0.0,
                    }
                    for idx in range(3)
                ]
                responses = await asyncio.gather(
                    *[
                        client.post(
                            "/v1/chat/completions", headers=auth_headers, json=p
                        )
                        for p in req_payloads
                    ]
                )
                for r in responses:
                    assert r.status_code == 200
                    body = r.json()
                    assert body["choices"][0]["message"]["content"]
                    assert body["usage"]["completion_tokens"] == 4

                # 单请求复算对比并发组批贪婪结果一致
                single_0 = await client.post(
                    "/v1/chat/completions", headers=auth_headers, json=req_payloads[0]
                )
                assert single_0.status_code == 200
                assert (
                    single_0.json()["choices"][0]["message"]["content"]
                    == responses[0].json()["choices"][0]["message"]["content"]
                )

                # top_p 核采样正常运行
                sampled = await client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json={
                        "model": "qwen3.5-2b-mini",
                        "messages": [{"role": "user", "content": "sample test"}],
                        "max_tokens": 3,
                        "temperature": 0.8,
                        "top_p": 0.5,
                    },
                )
                assert sampled.status_code == 200
                assert sampled.json()["usage"]["completion_tokens"] == 3

                # 4. 流式请求中途断开（多次断开以确保无 KV/Req 槽位泄漏）
                for _ in range(5):
                    async with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        headers=auth_headers,
                        json={
                            "model": "qwen3.5-2b-mini",
                            "messages": [
                                {"role": "user", "content": "long generation abort"}
                            ],
                            "max_tokens": 20,
                            "temperature": 0.0,
                            "stream": True,
                        },
                    ) as resp:
                        assert resp.status_code == 200
                        async for line in resp.aiter_lines():
                            if line.startswith("data: "):
                                break

                await asyncio.sleep(0.1)
                after_abort = await client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json={
                        "model": "qwen3.5-2b-mini",
                        "messages": [{"role": "user", "content": "still healthy"}],
                        "max_tokens": 3,
                        "temperature": 0.0,
                    },
                )
                assert after_abort.status_code == 200
                assert after_abort.json()["usage"]["completion_tokens"] == 3

    asyncio.run(_run())
