import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Union
import uuid

from aiohttp import web

from .config import ServerConfig
from .engine_backend import AsyncEngineBackend, RequestHandle
from .protocol import (
    RequestValidationError,
    StopSequenceFilter,
    build_chat_completion_chunk,
    build_chat_completion_response,
    build_completion_chunk,
    build_completion_response,
    build_model_object,
    build_models_list_response,
    format_sse_data,
    openai_error,
    parse_chat_completion_request,
    parse_completion_request,
)
from .tool_parser import (
    StreamDelta,
    StreamingChatOutputParser,
    parse_assistant_output,
)
from .responses_api import (
    ResponseStore,
    parse_responses_request,
    run_responses_non_streaming,
    run_responses_streaming,
)

APP_BACKEND_KEY = web.AppKey("backend", AsyncEngineBackend)
APP_CONFIG_KEY = web.AppKey("server_config", ServerConfig)
APP_MODEL_NAME_KEY = web.AppKey("served_model_name", str)
APP_CREATED_KEY = web.AppKey("created_ts", int)
APP_RESPONSE_STORE_KEY = web.AppKey("response_store", ResponseStore)


def _cors_headers() -> Dict[str, str]:
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
        "Access-Control-Allow-Headers": "*",
    }


@web.middleware
async def cors_middleware(request: web.Request, handler):
    if request.method == "OPTIONS":
        return web.Response(status=204, headers=_cors_headers())
    try:
        resp = await handler(request)
    except web.HTTPException as exc:
        for k, v in _cors_headers().items():
            exc.headers.setdefault(k, v)
        raise
    if not resp.prepared:
        for k, v in _cors_headers().items():
            resp.headers.setdefault(k, v)
    return resp


def _make_auth_middleware(api_key: str):
    expected = f"Bearer {api_key}"

    @web.middleware
    async def auth_middleware(request: web.Request, handler):
        if request.method != "OPTIONS" and request.path.startswith("/v1/"):
            auth_header = request.headers.get("Authorization", "")
            if auth_header != expected:
                return web.json_response(
                    openai_error(
                        "Invalid or missing API key.",
                        err_type="authentication_error",
                        code="invalid_api_key",
                    ),
                    status=401,
                )
        return await handler(request)

    return auth_middleware


def _error_response(exc: RequestValidationError) -> web.Response:
    return web.json_response(
        openai_error(
            message=exc.message,
            err_type=exc.err_type,
            param=exc.param,
            code=exc.code,
        ),
        status=exc.status_code,
    )


async def _parse_json_body(request: web.Request) -> Any:
    try:
        return await request.json()
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
        raise RequestValidationError(
            400, f"Invalid JSON request body: {exc}"
        ) from exc


async def handle_health(request: web.Request) -> web.Response:
    backend = request.app[APP_BACKEND_KEY]
    model_name = request.app[APP_MODEL_NAME_KEY]
    ready = backend.is_ready
    status = 200 if ready else 503
    return web.json_response(
        {
            "status": "ok" if ready else "starting",
            "model": model_name,
            "ready": ready,
            "tp_size": getattr(backend.tokenizer_manager, "tp_size", 1),
        },
        status=status,
    )


async def handle_list_models(request: web.Request) -> web.Response:
    model_name = request.app[APP_MODEL_NAME_KEY]
    created_ts = request.app[APP_CREATED_KEY]
    max_model_len = request.app[APP_BACKEND_KEY].tokenizer_manager.max_context_len
    return web.json_response(
        build_models_list_response(model_name, created_ts, max_model_len)
    )


async def handle_get_model(request: web.Request) -> web.Response:
    req_model = request.match_info["model_id"]
    model_name = request.app[APP_MODEL_NAME_KEY]
    if req_model != model_name:
        return web.json_response(
            openai_error(
                f"The model '{req_model}' does not exist.",
                param="model",
                code="model_not_found",
            ),
            status=404,
        )
    created_ts = request.app[APP_CREATED_KEY]
    max_model_len = request.app[APP_BACKEND_KEY].tokenizer_manager.max_context_len
    return web.json_response(
        build_model_object(model_name, created_ts, max_model_len)
    )


async def _prepare_sse_response(request: web.Request) -> web.StreamResponse:
    headers = {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        **_cors_headers(),
    }
    resp = web.StreamResponse(status=200, headers=headers)
    await resp.prepare(request)
    return resp


def _build_delta_chunk(
    *,
    is_chat: bool,
    completion_id: str,
    model: str,
    created_ts: int,
    text: str,
    finish_reason: Optional[str] = None,
) -> Dict[str, Any]:
    if is_chat:
        return build_chat_completion_chunk(
            completion_id=completion_id,
            model=model,
            created=created_ts,
            delta={"content": text} if text else {},
            finish_reason=finish_reason,
        )
    return build_completion_chunk(
        completion_id=completion_id,
        model=model,
        created=created_ts,
        text=text,
        finish_reason=finish_reason,
    )


def _build_usage_chunk(
    *,
    is_chat: bool,
    completion_id: str,
    model: str,
    created_ts: int,
    prompt_tokens: int,
    completion_tokens: int,
) -> Dict[str, Any]:
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    builder = build_chat_completion_chunk if is_chat else build_completion_chunk
    return builder(
        completion_id=completion_id,
        model=model,
        created=created_ts,
        choices_override=[],
        usage=usage,
    )


async def _emit_chat_stream_deltas(
    *,
    resp: web.StreamResponse,
    deltas: List[StreamDelta],
    completion_id: str,
    model: str,
    created_ts: int,
) -> None:
    for d in deltas:
        delta_dict: Dict[str, Any] = {}
        if d.reasoning_content:
            delta_dict["reasoning_content"] = d.reasoning_content
        if d.content:
            delta_dict["content"] = d.content
        if d.tool_calls:
            delta_dict["tool_calls"] = d.tool_calls
        if delta_dict:
            chunk = build_chat_completion_chunk(
                completion_id=completion_id,
                model=model,
                created=created_ts,
                delta=delta_dict,
                finish_reason=None,
            )
            await resp.write(format_sse_data(chunk))


async def _run_non_streaming(
    *,
    backend: AsyncEngineBackend,
    handle: RequestHandle,
    model: str,
    stop: List[str],
    is_chat: bool,
    echo_prefix: str = "",
    tools: Sequence[Dict[str, Any]] = (),
    tool_choice: Union[str, Dict[str, Any]] = "none",
    in_think: bool = False,
    prefill_prefix: str = "",
) -> web.Response:
    prefix = "chatcmpl-" if is_chat else "cmpl-"
    completion_id = f"{prefix}{uuid.uuid4().hex[:24]}"
    created_ts = int(time.time())
    stop_filter = StopSequenceFilter(user_stops=stop)

    accumulated: List[str] = [echo_prefix] if (not is_chat and echo_prefix) else []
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
        return _error_response(exc)
    finally:
        if not engine_done:
            backend.abort(handle.req_id)

    if not matched_stop:
        tail = stop_filter.flush(strip_special_eos=True)
        if tail:
            accumulated.append(tail)

    raw_out = "".join(accumulated)
    if is_chat:
        active_tools = tools if tool_choice != "none" else ()
        parsed = parse_assistant_output(
            prefill_prefix + raw_out,
            tools=active_tools,
            in_think=in_think,
        )
        final_finish_reason = (
            "tool_calls"
            if parsed.tool_calls
            else ("stop" if matched_stop else (engine_finish_reason or "stop"))
        )
        payload = build_chat_completion_response(
            completion_id=completion_id,
            model=model,
            content=parsed.content,
            finish_reason=final_finish_reason,
            prompt_tokens=handle.prompt_tokens,
            completion_tokens=completion_tokens,
            created=created_ts,
            tool_calls=parsed.tool_calls or None,
            reasoning_content=parsed.reasoning_content,
        )
    else:
        final_finish_reason = (
            "stop" if matched_stop else (engine_finish_reason or "stop")
        )
        payload = build_completion_response(
            completion_id=completion_id,
            model=model,
            text=raw_out,
            finish_reason=final_finish_reason,
            prompt_tokens=handle.prompt_tokens,
            completion_tokens=completion_tokens,
            created=created_ts,
        )
    return web.json_response(payload)


async def _run_streaming(
    *,
    request: web.Request,
    backend: AsyncEngineBackend,
    handle: RequestHandle,
    model: str,
    stop: List[str],
    include_usage: bool,
    is_chat: bool,
    echo_prefix: str = "",
    tools: Sequence[Dict[str, Any]] = (),
    tool_choice: Union[str, Dict[str, Any]] = "none",
    in_think: bool = False,
    prefill_prefix: str = "",
) -> web.StreamResponse:
    prefix = "chatcmpl-" if is_chat else "cmpl-"
    completion_id = f"{prefix}{uuid.uuid4().hex[:24]}"
    created_ts = int(time.time())
    stop_filter = StopSequenceFilter(user_stops=stop)
    chat_parser = (
        StreamingChatOutputParser(
            tools=tools,
            tools_enabled=(bool(tools) and tool_choice != "none"),
            in_think=in_think,
        )
        if is_chat
        else None
    )

    resp = await _prepare_sse_response(request)
    engine_done = False
    completion_tokens = 0
    matched_stop = False
    engine_finish_reason: Optional[str] = None
    stream_error: Optional[str] = None

    try:
        if is_chat:
            role_chunk = build_chat_completion_chunk(
                completion_id=completion_id,
                model=model,
                created=created_ts,
                delta={"role": "assistant", "content": ""},
                finish_reason=None,
            )
            await resp.write(format_sse_data(role_chunk))
            if chat_parser is not None and prefill_prefix:
                init_deltas = chat_parser.feed(prefill_prefix)
                if init_deltas:
                    await _emit_chat_stream_deltas(
                        resp=resp,
                        deltas=init_deltas,
                        completion_id=completion_id,
                        model=model,
                        created_ts=created_ts,
                    )
        elif echo_prefix:
            echo_chunk = _build_delta_chunk(
                is_chat=False,
                completion_id=completion_id,
                model=model,
                created_ts=created_ts,
                text=echo_prefix,
            )
            await resp.write(format_sse_data(echo_chunk))

        while True:
            event = await handle.queue.get()
            if event.error not in (None, "aborted"):
                stream_error = event.error
            completion_tokens += event.new_token_count
            if event.delta_text:
                chunk_out, matched = stop_filter.feed(event.delta_text)
                if chunk_out:
                    if chat_parser is not None:
                        deltas = chat_parser.feed(chunk_out)
                        if deltas:
                            await _emit_chat_stream_deltas(
                                resp=resp,
                                deltas=deltas,
                                completion_id=completion_id,
                                model=model,
                                created_ts=created_ts,
                            )
                    else:
                        delta_chunk = _build_delta_chunk(
                            is_chat=False,
                            completion_id=completion_id,
                            model=model,
                            created_ts=created_ts,
                            text=chunk_out,
                        )
                        await resp.write(format_sse_data(delta_chunk))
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
            await resp.write(
                format_sse_data(
                    openai_error(
                        f"Engine execution failed: {stream_error}",
                        err_type="server_error",
                        code=stream_error,
                    )
                )
            )
        else:
            if not matched_stop:
                tail = stop_filter.flush(strip_special_eos=True)
                if tail:
                    if chat_parser is not None:
                        tail_deltas = chat_parser.feed(tail)
                        if tail_deltas:
                            await _emit_chat_stream_deltas(
                                resp=resp,
                                deltas=tail_deltas,
                                completion_id=completion_id,
                                model=model,
                                created_ts=created_ts,
                            )
                    else:
                        tail_chunk = _build_delta_chunk(
                            is_chat=False,
                            completion_id=completion_id,
                            model=model,
                            created_ts=created_ts,
                            text=tail,
                        )
                        await resp.write(format_sse_data(tail_chunk))

            if chat_parser is not None:
                fin_deltas = chat_parser.finish()
                if fin_deltas:
                    await _emit_chat_stream_deltas(
                        resp=resp,
                        deltas=fin_deltas,
                        completion_id=completion_id,
                        model=model,
                        created_ts=created_ts,
                    )

            final_finish_reason = (
                "tool_calls"
                if (chat_parser is not None and chat_parser.has_tool_calls)
                else ("stop" if matched_stop else (engine_finish_reason or "stop"))
            )
            final_chunk = _build_delta_chunk(
                is_chat=is_chat,
                completion_id=completion_id,
                model=model,
                created_ts=created_ts,
                text="",
                finish_reason=final_finish_reason,
            )
            await resp.write(format_sse_data(final_chunk))

            if include_usage:
                usage_chunk = _build_usage_chunk(
                    is_chat=is_chat,
                    completion_id=completion_id,
                    model=model,
                    created_ts=created_ts,
                    prompt_tokens=handle.prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                await resp.write(format_sse_data(usage_chunk))

        await resp.write(format_sse_data("[DONE]"))
        await resp.write_eof()
    except (asyncio.CancelledError, ConnectionResetError):
        raise
    finally:
        if not engine_done:
            backend.abort(handle.req_id)

    return resp


def _resolve_default_max_tokens(
    server_config: ServerConfig, backend: AsyncEngineBackend
) -> int:
    """计算请求未显式指定输出上限时的默认最大生成 Token 数（默认使用全部剩余上下文）。"""
    ctx_limit = max(1, backend.tokenizer_manager.max_context_len - 1)
    if (
        server_config.default_max_tokens is not None
        and server_config.default_max_tokens >= 1
    ):
        return min(server_config.default_max_tokens, ctx_limit)
    return ctx_limit


async def handle_chat_completions(request: web.Request) -> web.StreamResponse:
    backend = request.app[APP_BACKEND_KEY]
    server_config = request.app[APP_CONFIG_KEY]
    served_model = request.app[APP_MODEL_NAME_KEY]
    default_max_tokens = _resolve_default_max_tokens(server_config, backend)
    default_enable_thinking = (
        server_config.enable_thinking if backend.supports_thinking else None
    )

    try:
        body = await _parse_json_body(request)
        params = parse_chat_completion_request(
            body=body,
            served_model_name=served_model,
            default_max_tokens=default_max_tokens,
            default_enable_thinking=default_enable_thinking,
        )
        handle = await backend.submit(
            prompt_text=params.prompt_text,
            max_new_tokens=params.max_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            stop_token_ids=backend.chat_stop_token_ids or None,
        )
    except RequestValidationError as exc:
        return _error_response(exc)

    in_think = params.enable_thinking is True
    if not params.stream:
        return await _run_non_streaming(
            backend=backend,
            handle=handle,
            model=params.model,
            stop=params.stop,
            is_chat=True,
            tools=params.tools,
            tool_choice=params.tool_choice,
            in_think=in_think,
            prefill_prefix=params.prefill_prefix,
        )
    return await _run_streaming(
        request=request,
        backend=backend,
        handle=handle,
        model=params.model,
        stop=params.stop,
        include_usage=params.include_usage,
        is_chat=True,
        tools=params.tools,
        tool_choice=params.tool_choice,
        in_think=in_think,
        prefill_prefix=params.prefill_prefix,
    )


async def handle_completions(request: web.Request) -> web.StreamResponse:
    backend = request.app[APP_BACKEND_KEY]
    server_config = request.app[APP_CONFIG_KEY]
    served_model = request.app[APP_MODEL_NAME_KEY]
    default_max_tokens = _resolve_default_max_tokens(server_config, backend)

    try:
        body = await _parse_json_body(request)
        params = parse_completion_request(
            body=body,
            served_model_name=served_model,
            default_max_tokens=default_max_tokens,
        )
        handle = await backend.submit(
            prompt_text=params.prompt_text,
            max_new_tokens=params.max_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            prompt_ids=params.prompt_ids,
        )
    except RequestValidationError as exc:
        return _error_response(exc)

    echo_prefix = ""
    if params.echo:
        if params.prompt_text:
            echo_prefix = params.prompt_text
        elif params.prompt_ids is not None:
            echo_prefix = backend.decode_token_ids(params.prompt_ids)

    if not params.stream:
        return await _run_non_streaming(
            backend=backend,
            handle=handle,
            model=params.model,
            stop=params.stop,
            is_chat=False,
            echo_prefix=echo_prefix,
        )
    return await _run_streaming(
        request=request,
        backend=backend,
        handle=handle,
        model=params.model,
        stop=params.stop,
        include_usage=params.include_usage,
        is_chat=False,
        echo_prefix=echo_prefix,
    )


async def handle_create_response(request: web.Request) -> web.StreamResponse:
    backend = request.app[APP_BACKEND_KEY]
    server_config = request.app[APP_CONFIG_KEY]
    served_model = request.app[APP_MODEL_NAME_KEY]
    response_store = request.app[APP_RESPONSE_STORE_KEY]
    default_max_output_tokens = _resolve_default_max_tokens(server_config, backend)
    default_enable_thinking = (
        server_config.enable_thinking if backend.supports_thinking else None
    )

    try:
        body = await _parse_json_body(request)
        params = parse_responses_request(
            body=body,
            served_model_name=served_model,
            default_max_output_tokens=default_max_output_tokens,
            store=response_store,
            supports_thinking=backend.supports_thinking,
            default_enable_thinking=default_enable_thinking,
        )
        handle = await backend.submit(
            prompt_text=params.prompt_text,
            max_new_tokens=params.effective_max_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            stop_token_ids=backend.chat_stop_token_ids or None,
        )
    except RequestValidationError as exc:
        return _error_response(exc)

    if not params.stream:
        return await run_responses_non_streaming(
            backend=backend,
            handle=handle,
            params=params,
            store=response_store,
        )

    resp = await _prepare_sse_response(request)
    return await run_responses_streaming(
        request=request,
        resp=resp,
        backend=backend,
        handle=handle,
        params=params,
        store=response_store,
    )


async def handle_get_response(request: web.Request) -> web.Response:
    response_id = request.match_info["response_id"]
    response_store = request.app[APP_RESPONSE_STORE_KEY]
    stored = response_store.get(response_id)
    if stored is None:
        return web.json_response(
            openai_error(
                f"Response with id '{response_id}' not found.",
                param="response_id",
                code="response_not_found",
            ),
            status=404,
        )
    return web.json_response(stored.response)


async def handle_delete_response(request: web.Request) -> web.Response:
    response_id = request.match_info["response_id"]
    response_store = request.app[APP_RESPONSE_STORE_KEY]
    deleted = response_store.delete(response_id)
    if not deleted:
        return web.json_response(
            openai_error(
                f"Response with id '{response_id}' not found.",
                param="response_id",
                code="response_not_found",
            ),
            status=404,
        )
    return web.json_response(
        {
            "id": response_id,
            "object": "response.deleted",
            "deleted": True,
        }
    )


async def handle_list_response_input_items(request: web.Request) -> web.Response:
    response_id = request.match_info["response_id"]
    response_store = request.app[APP_RESPONSE_STORE_KEY]
    stored = response_store.get(response_id)
    if stored is None:
        return web.json_response(
            openai_error(
                f"Response with id '{response_id}' not found.",
                param="response_id",
                code="response_not_found",
            ),
            status=404,
        )
    items = stored.input_items
    first_id = items[0].get("id") if items else None
    last_id = items[-1].get("id") if items else None
    return web.json_response(
        {
            "object": "list",
            "data": items,
            "first_id": first_id,
            "last_id": last_id,
            "has_more": False,
        }
    )


def create_app(
    server_config: ServerConfig,
    backend: Optional[AsyncEngineBackend] = None,
) -> web.Application:
    """构建配置了完整 OpenAI 兼容路由、CORS、鉴权与引擎生命周期的 `aiohttp` 应用。"""
    middlewares = [cors_middleware]
    if server_config.api_key:
        middlewares.append(_make_auth_middleware(server_config.api_key))

    app = web.Application(middlewares=middlewares)
    resolved_backend = (
        backend if backend is not None else AsyncEngineBackend(server_config)
    )
    app[APP_CONFIG_KEY] = server_config
    app[APP_BACKEND_KEY] = resolved_backend
    app[APP_MODEL_NAME_KEY] = server_config.resolve_served_model_name()
    app[APP_CREATED_KEY] = int(time.time())
    app[APP_RESPONSE_STORE_KEY] = ResponseStore()

    async def _on_startup(application: web.Application) -> None:
        await application[APP_BACKEND_KEY].start()

    async def _on_cleanup(application: web.Application) -> None:
        await application[APP_BACKEND_KEY].shutdown()

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)

    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_list_models)
    app.router.add_get("/v1/models/{model_id}", handle_get_model)
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_post("/v1/completions", handle_completions)
    app.router.add_post("/v1/responses", handle_create_response)
    app.router.add_get("/v1/responses/{response_id}", handle_get_response)
    app.router.add_delete("/v1/responses/{response_id}", handle_delete_response)
    app.router.add_get(
        "/v1/responses/{response_id}/input_items", handle_list_response_input_items
    )
    return app
