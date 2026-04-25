"""FastAPI gateway proxy server and gateway-node lifecycle entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from polar.config import GatewayNodeConfig, TopologyConfig
from polar.gateway.detection import APIType, detect, extract_model
from polar.gateway.node import GatewayNodeManager
from polar.gateway.proxy import (
    SGLangClient,
    UpstreamError,
    UpstreamHTTPError,
    UpstreamTimeoutError,
)
from polar.gateway.session import (
    InvalidSessionIdError,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionDeleteResponse,
    SessionRegistry,
    SessionStatusResponse,
    clean_session_id,
    generate_session_id,
    resolve_session_id,
)
from polar.gateway.storage import SessionStore
from polar.gateway.transform import TransformManager
from polar.gateway.transform.base import BaseTransformer
from polar.rollout.models import SessionDispatchRequest, SessionDispatchResponse, SessionStatus
from polar.runtime.models import RuntimeSpec
from polar.trajectory.registry import default_builder_registry, default_evaluator_registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GatewayState:
    topology: TopologyConfig
    node: GatewayNodeConfig
    sglang: SGLangClient
    storage: SessionStore
    transform_manager: TransformManager
    session_registry: SessionRegistry
    node_manager: GatewayNodeManager


_state: GatewayState | None = None
_configured_topology_path: str | None = None
_configured_node_id: str | None = None
_max_model_len: int | None = None
_DEFAULT_MAX_OUTPUT_TOKENS = 4096


def configure_server(topology_path: str = "topology.yaml", *, node_id: str | None = None) -> None:
    global _configured_topology_path, _configured_node_id, _state
    _configured_topology_path = topology_path
    _configured_node_id = node_id
    _state = None


def _build_state(topology: TopologyConfig, node_id: str | None) -> GatewayState:
    node = topology.select_gateway_node(node_id)
    sglang = SGLangClient(node.sglang_base_url)
    storage = SessionStore()
    transform_manager = TransformManager()
    session_registry = SessionRegistry()
    builder_registry = default_builder_registry()
    evaluator_registry = default_evaluator_registry()
    node_manager = GatewayNodeManager(
        node_id=node.id,
        gateway_url=node.public_url,
        max_init_workers=node.max_init_workers,
        max_run_workers=node.max_run_workers,
        max_postrun_workers=node.max_postrun_workers,
        storage=storage,
        session_registry=session_registry,
        builders=builder_registry,
        evaluators=evaluator_registry,
        default_runtime=node.default_runtime,
        rollout_server_url=topology.gateway.rollout_server_url or None,
        heartbeat_interval_seconds=topology.gateway.heartbeat_interval_seconds,
    )
    return GatewayState(
        topology=topology,
        node=node,
        sglang=sglang,
        storage=storage,
        transform_manager=transform_manager,
        session_registry=session_registry,
        node_manager=node_manager,
    )


def get_state() -> GatewayState:
    global _state
    if _state is None:
        topology_path = _configured_topology_path or os.environ.get(
            "POLAR_TOPOLOGY",
            "topology.yaml",
        )
        node_id = _configured_node_id or os.environ.get("POLAR_GATEWAY_NODE_ID")
        _state = _build_state(TopologyConfig.load(topology_path), node_id)
    return _state


async def _fetch_max_model_len(base_url: str) -> int | None:
    """Query the SGLang backend for max_model_len at startup."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{base_url}/v1/models")
            resp.raise_for_status()
            data = resp.json().get("data", [])
            if data:
                return data[0].get("max_model_len")
    except Exception as exc:
        logger.warning("Could not fetch max_model_len: %s", exc)
    return None


@asynccontextmanager
async def _lifespan(_: FastAPI):
    global _max_model_len
    state = get_state()
    _max_model_len = await _fetch_max_model_len(state.node.sglang_base_url)
    if _max_model_len:
        logger.info("Backend max_model_len: %d", _max_model_len)
    await state.node_manager.start()
    try:
        yield
    finally:
        await state.node_manager.close()
        await state.sglang.close()
        state.storage.close()


app = FastAPI(title="Polar Gateway", version="0.1.0", lifespan=_lifespan)


@app.api_route("/", methods=["GET", "HEAD"])
async def root() -> dict[str, str]:
    return {"status": "ok", "service": "polar-gateway"}


def _format_anthropic_events(events: list[dict[str, Any]]) -> str:
    parts = []
    for event in events:
        event_type = event.get("type", "unknown")
        parts.append(f"event: {event_type}\ndata: {json.dumps(event)}\n\n")
    return "".join(parts)


def _format_openai_sse(chunk: dict[str, Any]) -> str:
    return f"data: {json.dumps(chunk, default=str)}\n\n"


def _format_responses_events(events: list[dict[str, Any]]) -> str:
    parts = []
    for event in events:
        event_type = event.get("type", "unknown")
        parts.append(f"event: {event_type}\ndata: {json.dumps(event)}\n\n")
    return "".join(parts)


def _format_google_sse(chunk: dict[str, Any]) -> str:
    return f"data: {json.dumps(chunk)}\n\n"


def _error_type_name(exc: Exception) -> str:
    if isinstance(exc, UpstreamTimeoutError):
        return "timeout_error"
    if isinstance(exc, UpstreamHTTPError):
        return "upstream_http_error"
    if isinstance(exc, UpstreamError):
        return "upstream_error"
    return type(exc).__name__


def _build_error_body(
    api_type: APIType,
    message: str,
    *,
    error_type: str,
    upstream_body: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    if api_type == APIType.ANTHROPIC:
        if isinstance(upstream_body, dict):
            if upstream_body.get("type") == "error" and isinstance(upstream_body.get("error"), dict):
                return upstream_body
            error = upstream_body.get("error")
            if isinstance(error, dict):
                return {
                    "type": "error",
                    "error": {
                        "type": error.get("type", "api_error"),
                        "message": error.get("message", message),
                    },
                }
        return {"type": "error", "error": {"type": "api_error", "message": message}}

    if isinstance(upstream_body, dict) and "error" in upstream_body:
        return upstream_body

    if api_type == APIType.GOOGLE:
        status = "DEADLINE_EXCEEDED" if error_type == "timeout_error" else "INTERNAL"
        return {"error": {"message": message, "status": status}}

    return {"error": {"message": message, "type": error_type}}


def _upstream_error_response(api_type: APIType, exc: Exception) -> JSONResponse:
    if isinstance(exc, UpstreamHTTPError):
        status_code = exc.status_code
        upstream_body = exc.body
    elif isinstance(exc, UpstreamTimeoutError):
        status_code = 504
        upstream_body = None
    elif isinstance(exc, UpstreamError):
        status_code = 502
        upstream_body = None
    else:
        status_code = 502
        upstream_body = None

    return JSONResponse(
        _build_error_body(
            api_type,
            str(exc),
            error_type=_error_type_name(exc),
            upstream_body=upstream_body,
        ),
        status_code=status_code,
    )


def _stream_error_output(api_type: APIType, exc: Exception) -> str:
    message = str(exc)
    error_type = _error_type_name(exc)

    if api_type == APIType.ANTHROPIC:
        return _format_anthropic_events([{
            "type": "error",
            "error": {"type": error_type, "message": message},
        }])
    if api_type == APIType.OPENAI_RESPONSES:
        return _format_responses_events([{"type": "error", "message": message}])
    if api_type == APIType.GOOGLE:
        status = "DEADLINE_EXCEEDED" if error_type == "timeout_error" else "INTERNAL"
        return _format_google_sse({"error": {"message": message, "status": status}})
    return _format_openai_sse({"error": {"message": message, "type": error_type}})


def _resolve_session_id(
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    query_session_id: str | None = None,
    registry: SessionRegistry | None = None,
) -> str:
    return resolve_session_id(
        registry or get_state().session_registry,
        headers,
        body,
        query_session_id=query_session_id,
    )


def _coerce_datetime(value: str | None) -> datetime:
    if value:
        return datetime.fromisoformat(value)
    return datetime.now(timezone.utc)


def _session_response(session_id: str) -> SessionStatusResponse:
    state = get_state()
    metadata = state.storage.get_session_metadata(session_id)
    info = state.session_registry.get(session_id)
    result = info.result if info is not None else None
    if info is None and metadata is None and result is None:
        raise HTTPException(status_code=404, detail="Session not found")

    if info is not None:
        task_id = info.task_id
        created_at = info.created_at
        status = info.status
    else:
        task_id = (metadata or {}).get("task_id") or (result.task_id if result else None)
        created_at = _coerce_datetime((metadata or {}).get("created_at"))
        status = result.status if result is not None else SessionStatus.REGISTERED

    completion_count = int((metadata or {}).get("completion_count", 0))
    return SessionStatusResponse(
        session_id=session_id,
        task_id=task_id,
        created_at=created_at,
        completion_count=completion_count,
        status=status,
        result=result,
    )


def _format_stream_events(api_type: APIType, events: list[dict[str, Any]]) -> str:
    if api_type == APIType.ANTHROPIC:
        return _format_anthropic_events(events)
    if api_type == APIType.OPENAI_RESPONSES:
        return _format_responses_events(events)
    if api_type == APIType.GOOGLE:
        return _format_google_sse(events[0]) if events else ""
    return _format_openai_sse(events[0]) if events else ""


def _completion_metadata(session_info: Any | None) -> dict[str, Any]:
    metadata = dict(getattr(session_info, "metadata", None) or {})
    if session_info is not None:
        metadata.setdefault("session_id", session_info.session_id)
        if session_info.task_id is not None:
            metadata.setdefault("task_id", session_info.task_id)
    return metadata


# ---------------------------------------------------------------------------
# Token management & context condensation
# ---------------------------------------------------------------------------


def _clamp_max_tokens(request: dict[str, Any]) -> None:
    """Reduce max_tokens / max_completion_tokens so it leaves room for input.

    Reserves at least 25% of the context window (min 2048 tokens) for the
    input prompt.  Handles both ``max_tokens`` (legacy) and
    ``max_completion_tokens`` (modern OpenAI API used by litellm/openhands).
    """
    global _max_model_len
    if _max_model_len:
        input_reserve = max(_max_model_len // 4, 2048)
        limit = _max_model_len - input_reserve
    else:
        limit = _DEFAULT_MAX_OUTPUT_TOKENS
    for key in ("max_tokens", "max_completion_tokens"):
        val = request.get(key)
        if val is not None and isinstance(val, int) and val > limit:
            logger.info(
                "Clamped %s from %d to %d (model limit %s, input reserve %d)",
                key, val, limit, _max_model_len or "default",
                input_reserve if _max_model_len else 0,
            )
            request[key] = limit


def _try_reduce_max_tokens_from_error(
    error_msg: str,
    request: dict[str, Any],
) -> bool:
    """On a vLLM token-limit 400 error, shrink output-token fields by ~30%.

    Returns True if any field was lowered (caller should retry).
    """
    if "maximum context length" not in error_msg:
        return False

    changed = False
    for key in ("max_tokens", "max_completion_tokens"):
        old = request.get(key)
        if isinstance(old, int) and old > 128:
            new = max(128, old * 7 // 10)  # ~30% reduction
            logger.info("Auto-reducing %s from %d to %d", key, old, new)
            request[key] = new
            changed = True

    # If no output-token field exists, add one at 1/4 of context.
    if not changed and _max_model_len:
        for key in ("max_tokens", "max_completion_tokens"):
            if key not in request:
                new = _max_model_len // 4
                logger.info("Adding %s=%d to constrain output", key, new)
                request[key] = new
                changed = True
                break

    return changed


def _condense_context(
    request: dict[str, Any],
    *,
    level: int = 1,
) -> bool:
    """Truncate tool descriptions and system messages to reduce token count.

    Level 1 (moderate): tool desc <= 300 chars, system <= 4000 chars.
    Level 2 (aggressive): tool desc <= 100 chars, system <= 1000 chars.

    Returns True if any modifications were made.
    """
    if level <= 0:
        return False
    max_tool_desc = 300 if level == 1 else 100
    max_sys_msg = 4000 if level == 1 else 1000
    changed = False

    for tool in request.get("tools", []):
        func = tool.get("function", {})
        desc = func.get("description", "")
        if len(desc) > max_tool_desc:
            cut = desc[:max_tool_desc]
            sp = cut.rfind(" ")
            if sp > max_tool_desc // 2:
                cut = cut[:sp]
            func["description"] = cut + "..."
            changed = True

    for msg in request.get("messages", []):
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, str) and len(content) > max_sys_msg:
                msg["content"] = content[:max_sys_msg] + "\n[...condensed for context limit...]"
                changed = True

    if changed:
        logger.info("Condensed context (level %d)", level)
    return changed


def _should_condense(request: dict[str, Any]) -> bool:
    """Return True if the request is estimated to exceed the context window."""
    global _max_model_len
    if not _max_model_len:
        return False
    max_output = 0
    for key in ("max_tokens", "max_completion_tokens"):
        val = request.get(key)
        if isinstance(val, int) and val > max_output:
            max_output = val
    max_output = max_output or _DEFAULT_MAX_OUTPUT_TOKENS
    available = _max_model_len - max_output
    total_chars = len(json.dumps(request.get("messages", [])))
    total_chars += len(json.dumps(request.get("tools", [])))
    # Rough estimate: 4 chars ~= 1 token
    return total_chars // 4 > int(available * 0.85)


# ---------------------------------------------------------------------------
# XML tool-call extraction (for models that emit <tool_call> XML)
# ---------------------------------------------------------------------------

_TOOL_CALL_XML_RE = re.compile(
    r"<tool_call>(.*?)</tool_call>",
    re.DOTALL,
)
_FUNCTION_XML_RE = re.compile(r"<function=(\w+)>")
_PARAM_XML_RE = re.compile(
    r"<parameter=(\w+)>(.*?)</parameter>",
    re.DOTALL,
)


def _parse_function_xml(raw: str) -> dict[str, Any] | None:
    """Parse Qwen3 XML format: ``<function=name><parameter=k>v</parameter>``."""
    m = _FUNCTION_XML_RE.search(raw)
    if not m:
        return None
    name = m.group(1)
    params: dict[str, Any] = {}
    for pm in _PARAM_XML_RE.finditer(raw):
        val = pm.group(2).strip()
        try:
            val = json.loads(val)
        except (json.JSONDecodeError, TypeError):
            pass
        params[pm.group(1)] = val
    return {"name": name, "arguments": params}


def _extract_xml_tool_calls(content: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse ``<tool_call>`` XML blocks from *content* into structured tool_calls.

    Returns ``(cleaned_content, tool_calls_list)``.
    """
    tool_calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_XML_RE.finditer(content):
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            obj = _parse_function_xml(raw)
            if obj is None:
                continue
        name = obj.get("name") or obj.get("function", "")
        arguments = obj.get("arguments") or obj.get("parameters") or {}
        if not name:
            continue
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)
        elif not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments,
            },
        })

    if tool_calls:
        cleaned = _TOOL_CALL_XML_RE.sub("", content).strip()
    else:
        cleaned = content
    return cleaned, tool_calls


def _sanitize_tool_calls(response: dict[str, Any]) -> None:
    """If the response has no structured tool_calls but content contains
    ``<tool_call>`` XML, extract them and populate the tool_calls field."""
    choices = response.get("choices")
    if not choices:
        return
    message = choices[0].get("message")
    if not message:
        return

    existing_tcs = message.get("tool_calls") or []
    content = message.get("content") or ""

    if existing_tcs or "<tool_call>" not in content:
        return

    cleaned, extracted = _extract_xml_tool_calls(content)
    if extracted:
        message["tool_calls"] = extracted
        message["content"] = cleaned or None
        choices[0]["finish_reason"] = "tool_calls"
        logger.info("Extracted %d XML tool call(s) from response content", len(extracted))


def format_stream_output(
    api_type: APIType,
    transformer: BaseTransformer,
    chunk: dict[str, Any],
    original_request: dict[str, Any],
    is_first: bool,
) -> str:
    transformed = transformer.transform_stream_chunk(chunk, original_request, is_first=is_first)
    if api_type == APIType.ANTHROPIC:
        return _format_anthropic_events(transformed)
    if api_type == APIType.OPENAI_RESPONSES:
        if isinstance(transformed, list):
            return _format_responses_events(transformed)
        return _format_responses_events([transformed]) if transformed else ""
    if api_type == APIType.GOOGLE:
        return _format_google_sse(transformed)
    return _format_openai_sse(transformed)


@app.get("/v1/models")
async def list_models():
    state = get_state()
    try:
        return await state.sglang.list_models()
    except Exception as exc:
        logger.error("Failed to list models: %s", exc)
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.get("/health")
async def health():
    state = get_state()
    metrics = await state.node_manager.stage_metrics()
    try:
        upstream = await state.sglang.health()
    except Exception as exc:
        upstream = {"status": "error", "error": str(exc)}
    return {
        "status": "ok",
        "node_id": state.node.id,
        "gateway_url": state.node.public_url,
        "sglang": upstream,
        "metrics": metrics.model_dump(mode="json"),
        "active_status_counts": state.session_registry.active_status_counts(),
        "active_sessions": state.session_registry.active_sessions(),
        "available_init": max(0, state.node.max_init_workers - metrics.init_inflight),
        "available_run": max(0, state.node.max_run_workers - metrics.run_inflight),
        "available_postrun": max(0, state.node.max_postrun_workers - metrics.postrun_inflight),
    }


@app.post("/sessions", response_model=SessionCreateResponse | SessionDispatchResponse)
async def create_session(request: Request):
    state = get_state()
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
    if "agent" in body and "session_id" in body:
        dispatch_request = SessionDispatchRequest.model_validate(body)
        try:
            await state.node_manager.dispatch(dispatch_request)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return SessionDispatchResponse(
            session_id=dispatch_request.session_id,
            task_id=dispatch_request.task_id,
            status=SessionStatus.REGISTERED,
            node_id=state.node.id,
        )

    create_request = SessionCreateRequest.model_validate(body)
    try:
        session_id = clean_session_id(create_request.session_id) or generate_session_id()
    except InvalidSessionIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    info = state.session_registry.register(
        session_id,
        task_id=create_request.task_id,
        registered=True,
        status=SessionStatus.REGISTERED,
    )
    metadata = state.storage.ensure_session(
        info.session_id,
        model_requested=None,
        model_used=None,
        api_type=None,
        task_id=info.task_id,
        created_at=info.created_at.isoformat(),
    )
    return SessionCreateResponse(
        session_id=info.session_id,
        task_id=info.task_id,
        created_at=info.created_at,
        completion_count=int(metadata.get("completion_count", 0)),
        status=info.status,
    )


@app.get("/sessions/{session_id}", response_model=SessionStatusResponse)
async def get_session(session_id: str):
    try:
        safe_session_id = clean_session_id(session_id)
    except InvalidSessionIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if safe_session_id is None:
        raise HTTPException(status_code=400, detail="Session ID cannot be empty")
    return _session_response(safe_session_id)


@app.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(session_id: str):
    state = get_state()
    try:
        safe_session_id = clean_session_id(session_id)
    except InvalidSessionIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if safe_session_id is None:
        raise HTTPException(status_code=400, detail="Session ID cannot be empty")

    await state.node_manager.cancel(safe_session_id)
    info = state.session_registry.get(safe_session_id)
    deleted_count = state.storage.delete_session(safe_session_id)
    if info is None and deleted_count == 0:
        raise HTTPException(status_code=404, detail="Session not found")

    state.session_registry.remove(safe_session_id)
    return SessionDeleteResponse(
        session_id=safe_session_id,
        deleted=True,
        messages_deleted=deleted_count,
    )


@app.api_route("/{path:path}", methods=["POST"])
async def proxy_request(request: Request, path: str):
    state = get_state()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    headers = {k: v for k, v in request.headers.items()}
    full_path = request.url.path
    api_type = detect(full_path, headers, body)
    try:
        session_id = _resolve_session_id(
            headers,
            body,
            query_session_id=(
                request.query_params.get("session_id")
                or request.query_params.get("key")
            ),
        )
    except InvalidSessionIdError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    original_model = extract_model(api_type, body)
    transformer = state.transform_manager.get(api_type)
    session_info = state.session_registry.get(session_id)

    logger.info(
        "← %s %s | api=%s model=%s session=%s",
        request.method, full_path, api_type.value, original_model, session_id,
    )

    if api_type == APIType.GOOGLE and "streamGenerateContent" in full_path:
        body["_streaming"] = True

    transformed_body = body.copy()
    transformed_body["_polar_model_served"] = state.node.model_served
    openai_request = transformer.transform_request(transformed_body)
    openai_request["model"] = state.node.model_served
    _clamp_max_tokens(openai_request)
    if _should_condense(openai_request):
        _condense_context(openai_request, level=1)
    is_streaming = openai_request.get("stream", False)

    if is_streaming:
        return await _handle_streaming(
            api_type,
            transformer,
            openai_request,
            body,
            session_id,
            original_model=original_model,
            session_info=session_info,
        )
    return await _handle_non_streaming(
        api_type,
        transformer,
        openai_request,
        body,
        session_id,
        original_model=original_model,
        session_info=session_info,
    )


async def _handle_non_streaming(
    api_type: APIType,
    transformer: BaseTransformer,
    openai_request: dict[str, Any],
    original_request: dict[str, Any],
    session_id: str,
    *,
    original_model: str,
    session_info: Any | None,
) -> JSONResponse:
    state = get_state()
    last_exc: UpstreamError | None = None
    response: dict[str, Any] | None = None
    for _attempt in range(5):
        try:
            response = await state.sglang.completion(openai_request)
            break
        except UpstreamHTTPError as exc:
            last_exc = exc
            if exc.status_code == 400 and "maximum context length" in str(exc):
                logger.warning(
                    "Token limit error (attempt %d) for session %s: %s",
                    _attempt + 1, session_id, exc,
                )
                reduced = _try_reduce_max_tokens_from_error(str(exc), openai_request)
                condensed = _condense_context(openai_request, level=min(_attempt + 1, 2))
                if reduced or condensed:
                    continue
            return _upstream_error_response(api_type, exc)
        except UpstreamError as exc:
            logger.warning("Non-streaming upstream error for session %s: %s", session_id, exc)
            return _upstream_error_response(api_type, exc)
    else:
        logger.warning("Exhausted retries for session %s: %s", session_id, last_exc)
        return _upstream_error_response(api_type, last_exc)

    _sanitize_tool_calls(response)

    state.storage.save_message(
        session_id,
        openai_request,
        response,
        original_request=original_request,
        model_requested=original_model,
        model_used=openai_request["model"],
        api_type=api_type.value,
        task_id=session_info.task_id if session_info else None,
        created_at=session_info.created_at.isoformat() if session_info else None,
        metadata=_completion_metadata(session_info),
    )
    transformed = transformer.transform_response(response, original_request)
    return JSONResponse(transformed)


async def _handle_streaming(
    api_type: APIType,
    transformer: BaseTransformer,
    openai_request: dict[str, Any],
    original_request: dict[str, Any],
    session_id: str,
    *,
    original_model: str,
    session_info: Any | None,
) -> StreamingResponse | JSONResponse:
    state = get_state()
    non_stream_request = {k: v for k, v in openai_request.items() if k != "stream_options"}
    non_stream_request["stream"] = False
    last_exc: UpstreamError | None = None
    response: dict[str, Any] | None = None
    for _attempt in range(5):
        try:
            response = await state.sglang.completion(non_stream_request)
            break
        except UpstreamHTTPError as exc:
            last_exc = exc
            if exc.status_code == 400 and "maximum context length" in str(exc):
                logger.warning(
                    "Token limit error (attempt %d) for streaming session %s: %s",
                    _attempt + 1, session_id, exc,
                )
                reduced = _try_reduce_max_tokens_from_error(str(exc), non_stream_request)
                condensed = _condense_context(non_stream_request, level=min(_attempt + 1, 2))
                if reduced or condensed:
                    continue
            return _upstream_error_response(api_type, exc)
        except UpstreamError as exc:
            logger.warning("Upstream error for streaming session %s: %s", session_id, exc)
            return _upstream_error_response(api_type, exc)
    else:
        logger.warning("Exhausted retries for streaming session %s: %s", session_id, last_exc)
        return _upstream_error_response(api_type, last_exc)

    _sanitize_tool_calls(response)

    state.storage.save_message(
        session_id,
        openai_request,
        response,
        original_request=original_request,
        model_requested=original_model,
        model_used=openai_request["model"],
        api_type=api_type.value,
        task_id=session_info.task_id if session_info else None,
        created_at=session_info.created_at.isoformat() if session_info else None,
        metadata=_completion_metadata(session_info),
    )

    synthetic_chunk = _response_to_stream_chunk(response)
    stream_state = transformer.create_stream_state(original_request)

    async def generate():
        try:
            if stream_state is not None:
                events = stream_state.process_chunk(synthetic_chunk, is_first=True)
                if events:
                    yield _format_stream_events(api_type, events)
                final_events = stream_state.finalize()
                if final_events:
                    yield _format_stream_events(api_type, final_events)
            else:
                output = format_stream_output(
                    api_type, transformer, synthetic_chunk, original_request, True,
                )
                if output:
                    yield output
            if api_type == APIType.OPENAI_CHAT:
                yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.error("Synthetic stream error: %s", exc)
            yield _stream_error_output(api_type, exc)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _response_to_stream_chunk(response: dict[str, Any]) -> dict[str, Any]:
    """Convert a non-streaming chat completion into a single 'delta' chunk
    suitable for a transformer's stream_state.process_chunk / transform_stream_chunk."""
    choices = response.get("choices") or [{}]
    choice = choices[0]
    message = choice.get("message", {}) or {}

    tool_calls_delta: list[dict[str, Any]] = []
    for i, tc in enumerate(message.get("tool_calls") or []):
        func = tc.get("function", {}) or {}
        tool_calls_delta.append({
            "index": i,
            "id": tc.get("id"),
            "type": tc.get("type", "function"),
            "function": {
                "name": func.get("name", ""),
                "arguments": func.get("arguments", ""),
            },
        })

    delta: dict[str, Any] = {"role": "assistant"}
    if message.get("content") is not None:
        delta["content"] = message.get("content")
    if message.get("reasoning_content") is not None:
        delta["reasoning_content"] = message.get("reasoning_content")
    if tool_calls_delta:
        delta["tool_calls"] = tool_calls_delta

    return {
        "id": response.get("id"),
        "object": "chat.completion.chunk",
        "created": response.get("created"),
        "model": response.get("model"),
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": choice.get("finish_reason"),
        }],
        "usage": response.get("usage"),
    }


def serve(
    topology_path: str = "topology.yaml",
    *,
    node_id: str | None = None,
    log_level: str = "info",
) -> None:
    import uvicorn

    configure_server(topology_path, node_id=node_id)
    state = get_state()
    uvicorn.run(
        app,
        host=state.node.host,
        port=state.node.port,
        log_level=log_level,
    )


def main() -> None:
    serve(
        os.environ.get("POLAR_TOPOLOGY", "topology.yaml"),
        node_id=os.environ.get("POLAR_GATEWAY_NODE_ID"),
    )


if __name__ == "__main__":
    main()
