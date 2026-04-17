from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Generator, Literal
from urllib import error as urllib_error
from urllib import request as urllib_request

import yaml

from ..agent_tools import execute_agent_tool, list_agent_tools
from ..models import ProjectBundle

DEFAULT_VLM_CONFIG_PATH = Path("configs/runtime/vlm_chat.yaml")
LEGACY_ROOT_VLM_CONFIG_PATH = Path("configs/vlm_chat.yaml")
LEGACY_VLM_CONFIG_PATH = Path("Archive/vmaker_3dgs_pipeline/configs/default.yaml")

ChatRole = Literal["system", "user", "assistant"]


class StreamEventType(str, Enum):
    """Event types for streaming VLM chat responses."""

    TEXT_DELTA = "text_delta"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_ARGS = "tool_call_args"
    TOOL_CALL_END = "tool_call_end"
    TOOL_RESULT = "tool_result"
    BUNDLE_UPDATE = "bundle_update"
    DONE = "done"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """A single event in the streaming response."""

    event_type: StreamEventType
    data: dict[str, Any] = field(default_factory=dict)

    def to_sse(self) -> str:
        """Format as Server-Sent Event."""
        return f"event: {self.event_type.value}\ndata: {json.dumps(self.data, ensure_ascii=False)}\n\n"


@dataclass(frozen=True, slots=True)
class VLMChatMessage:
    role: ChatRole
    content: str


@dataclass(frozen=True, slots=True)
class VLMToolTrace:
    tool_name: str
    arguments: dict[str, Any]
    output: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ResolvedVLMConfig:
    config_path: str
    source_section: str
    backend: str
    model: str
    temperature: float
    max_retries: int
    base_url: str | None
    api_key: str | None

    @property
    def api_key_configured(self) -> bool:
        return bool(self.api_key)

    def public_dict(self) -> dict[str, object]:
        return {
            "config_path": self.config_path,
            "source_section": self.source_section,
            "backend": self.backend,
            "model": self.model,
            "temperature": self.temperature,
            "max_retries": self.max_retries,
            "base_url": self.base_url,
            "api_key_configured": self.api_key_configured,
        }


def resolve_vlm_config(config_path: str | Path | None = None) -> ResolvedVLMConfig:
    configured_path = config_path or os.environ.get("KEYFRAME_STUDIO_VLM_CONFIG")
    resolved_path = Path(configured_path) if configured_path else DEFAULT_VLM_CONFIG_PATH
    if not resolved_path.exists() and not configured_path and LEGACY_ROOT_VLM_CONFIG_PATH.exists():
        resolved_path = LEGACY_ROOT_VLM_CONFIG_PATH
    if not resolved_path.exists() and not configured_path and LEGACY_VLM_CONFIG_PATH.exists():
        resolved_path = LEGACY_VLM_CONFIG_PATH
    if not resolved_path.exists():
        raise FileNotFoundError(f"VLM config not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    vlm = payload.get("vlm") or {}
    director = payload.get("scene_director") or {}
    refiner = payload.get("scene_refiner") or {}
    if vlm:
        source_section = "vlm"
        source = vlm
    else:
        source_section = "scene_refiner" if refiner else "scene_director"
        source = refiner if refiner else director

    backend = str(source.get("backend") or director.get("backend") or "openai")
    model = str(source.get("model") or director.get("model") or "")
    temperature = float(source.get("temperature", director.get("temperature", 0.0)) or 0.0)
    max_retries = int(source.get("max_retries", director.get("max_retries", 0)) or 0)
    base_url = (
        os.environ.get("OPENAI_BASE_URL")
        or source.get("base_url")
        or director.get("base_url")
        or None
    )
    api_key = (
        os.environ.get("OPENAI_API_KEY")
        or source.get("api_key")
        or director.get("api_key")
        or None
    )

    return ResolvedVLMConfig(
        config_path=str(resolved_path),
        source_section=source_section,
        backend=backend,
        model=model,
        temperature=temperature,
        max_retries=max_retries,
        base_url=str(base_url) if base_url else None,
        api_key=str(api_key) if api_key else None,
    )


def run_vlm_chat(
    messages: list[VLMChatMessage],
    bundle: ProjectBundle,
    *,
    config: ResolvedVLMConfig | None = None,
) -> tuple[VLMChatMessage, ResolvedVLMConfig, ProjectBundle, list[VLMToolTrace]]:
    resolved = config or resolve_vlm_config()
    sanitized = _sanitize_messages(messages, bundle)
    if not sanitized:
        raise ValueError("At least one chat message is required.")

    if resolved.backend == "stub":
        return (
            VLMChatMessage(
                role="assistant",
                content="Stub backend is enabled. Replace with a real backend to get VLM responses.",
            ),
            resolved,
            bundle,
            [],
        )

    if not resolved.model:
        raise RuntimeError("VLM model is not configured.")
    if not resolved.api_key:
        raise RuntimeError("VLM API key is not configured.")

    if _uses_anthropic_protocol(resolved):
        return _run_anthropic_vlm_chat_loop(sanitized, bundle, resolved)
    return _run_openai_vlm_chat_loop(sanitized, bundle, resolved)


def _uses_anthropic_protocol(config: ResolvedVLMConfig) -> bool:
    backend = config.backend.lower().strip()
    model = config.model.lower().strip()
    return backend in {"anthropic", "claude"} or model.startswith("claude")


def _run_openai_vlm_chat_loop(
    sanitized: list[VLMChatMessage],
    bundle: ProjectBundle,
    config: ResolvedVLMConfig,
) -> tuple[VLMChatMessage, ResolvedVLMConfig, ProjectBundle, list[VLMToolTrace]]:
    working_bundle = bundle.model_copy(deep=True)
    raw_messages: list[dict[str, Any]] = [{"role": item.role, "content": item.content} for item in sanitized]
    tool_specs = _build_openai_tools()
    traces: list[VLMToolTrace] = []

    for _ in range(6):
        response_payload = _post_openai_compatible_chat(raw_messages, config, tools=tool_specs)
        message = _extract_assistant_payload(response_payload)
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            raw_messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": tool_calls,
                }
            )
            for tool_call in tool_calls:
                function = tool_call.get("function") or {}
                tool_name = str(function.get("name") or "")
                arguments = _parse_tool_arguments(function.get("arguments"))
                tool_call_id = tool_call.get("id") or ""
                working_bundle, trace, tool_result_payload, image_followup = _execute_tool_for_chat(
                    tool_name,
                    working_bundle,
                    arguments,
                )
                traces.append(trace)
                raw_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": json.dumps(tool_result_payload, ensure_ascii=False),
                    }
                )
                if image_followup is not None:
                    raw_messages.append(image_followup)
            continue

        final_message = _extract_assistant_message(response_payload)
        return final_message, config, working_bundle, traces

    raise RuntimeError("VLM tool loop exceeded the maximum number of tool rounds.")


def _run_anthropic_vlm_chat_loop(
    sanitized: list[VLMChatMessage],
    bundle: ProjectBundle,
    config: ResolvedVLMConfig,
) -> tuple[VLMChatMessage, ResolvedVLMConfig, ProjectBundle, list[VLMToolTrace]]:
    working_bundle = bundle.model_copy(deep=True)
    system_prompt, raw_messages = _build_anthropic_messages(sanitized)
    tool_specs = _build_anthropic_tools()
    traces: list[VLMToolTrace] = []

    for _ in range(6):
        response_payload = _post_anthropic_messages(system_prompt, raw_messages, config, tools=tool_specs)

        # Some proxies return Anthropic-native `content` blocks; others normalize
        # back to OpenAI-style `choices/message`. Support both.
        if isinstance(response_payload.get("choices"), list):
            message = _extract_assistant_payload(response_payload)
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                anthropic_tool_blocks: list[dict[str, Any]] = []
                for tool_call in tool_calls:
                    function = tool_call.get("function") or {}
                    tool_name = str(function.get("name") or "")
                    arguments = _parse_tool_arguments(function.get("arguments"))
                    tool_use_id = str(tool_call.get("id") or "")
                    anthropic_tool_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tool_use_id,
                            "name": tool_name,
                            "input": arguments,
                        }
                    )
                assistant_blocks: list[dict[str, Any]] = []
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    assistant_blocks.append({"type": "text", "text": content})
                assistant_blocks.extend(anthropic_tool_blocks)
                raw_messages.append({"role": "assistant", "content": assistant_blocks})

                for block in anthropic_tool_blocks:
                    tool_name = str(block.get("name") or "")
                    tool_use_id = str(block.get("id") or "")
                    arguments = block.get("input") if isinstance(block.get("input"), dict) else {}
                    working_bundle, trace, tool_result_payload, image_followup = _execute_tool_for_chat(
                        tool_name,
                        working_bundle,
                        arguments,
                    )
                    traces.append(trace)
                    raw_messages.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": tool_use_id,
                                    "content": json.dumps(tool_result_payload, ensure_ascii=False),
                                }
                            ],
                        }
                    )
                    if image_followup is not None:
                        raw_messages.append(_convert_openai_image_message_to_anthropic(image_followup))
                continue

            final_message = _extract_assistant_message(response_payload)
            return final_message, config, working_bundle, traces

        content_blocks = response_payload.get("content")
        if not isinstance(content_blocks, list):
            raise RuntimeError("Anthropic response missing `content` blocks.")

        tool_uses = [block for block in content_blocks if isinstance(block, dict) and block.get("type") == "tool_use"]
        text_blocks = [block for block in content_blocks if isinstance(block, dict) and block.get("type") == "text"]
        if tool_uses:
            raw_messages.append({"role": "assistant", "content": content_blocks})
            for block in tool_uses:
                tool_name = str(block.get("name") or "")
                tool_use_id = str(block.get("id") or "")
                arguments = block.get("input") if isinstance(block.get("input"), dict) else {}
                working_bundle, trace, tool_result_payload, image_followup = _execute_tool_for_chat(
                    tool_name,
                    working_bundle,
                    arguments,
                )
                traces.append(trace)
                raw_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": json.dumps(tool_result_payload, ensure_ascii=False),
                            }
                        ],
                    }
                )
                if image_followup is not None:
                    raw_messages.append(_convert_openai_image_message_to_anthropic(image_followup))
            continue

        final_text = "\n".join(
            str(block.get("text", "")).strip()
            for block in text_blocks
            if isinstance(block, dict) and str(block.get("text", "")).strip()
        )
        if not final_text:
            raise RuntimeError("Anthropic response did not return any assistant text.")
        return VLMChatMessage(role="assistant", content=final_text), config, working_bundle, traces

    raise RuntimeError("VLM tool loop exceeded the maximum number of tool rounds.")


def _execute_tool_for_chat(
    tool_name: str,
    working_bundle: ProjectBundle,
    arguments: dict[str, Any],
) -> tuple[ProjectBundle, VLMToolTrace, dict[str, Any], dict[str, Any] | None]:
    try:
        next_bundle, output = execute_agent_tool(tool_name, working_bundle, arguments)
        tool_error: str | None = None
    except Exception as exc:  # noqa: BLE001
        raw_msg = str(exc)
        tool_error = raw_msg[:1200] + ("…[truncated]" if len(raw_msg) > 1200 else "")
        next_bundle = working_bundle
        output = {"error": tool_error}

    trace = VLMToolTrace(tool_name=tool_name, arguments=arguments, output=output)
    if tool_error:
        tool_result_payload = {
            "error": tool_error,
            "note": "Tool execution failed. Do not retry the same call unchanged.",
        }
    else:
        tool_result_payload = _tool_message_payload(tool_name, output)

    image_followup = None
    if not tool_error and tool_name == "capture_camera_image" and output.get("preview_png_base64"):
        image_followup = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Here is the preview image requested from the camera capture tool."},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{output['preview_png_base64']}"},
                },
            ],
        }
    return next_bundle, trace, tool_result_payload, image_followup


def _build_anthropic_messages(messages: list[VLMChatMessage]) -> tuple[str, list[dict[str, Any]]]:
    system_prompt = ""
    anthropic_messages: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            system_prompt = f"{system_prompt}\n\n{message.content}".strip() if system_prompt else message.content
            continue
        anthropic_messages.append(
            {
                "role": message.role,
                "content": [{"type": "text", "text": message.content}],
            }
        )
    return system_prompt, anthropic_messages


def _convert_openai_image_message_to_anthropic(message: dict[str, Any]) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    for item in message.get("content", []):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text":
            blocks.append({"type": "text", "text": str(item.get("text") or "")})
        elif item.get("type") == "image_url":
            url = ((item.get("image_url") or {}).get("url"))
            if isinstance(url, str) and url.startswith("data:image/png;base64,"):
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": url.split(",", 1)[1],
                        },
                    }
                )
    return {"role": "user", "content": blocks}


def run_vlm_chat_stream(
    messages: list[VLMChatMessage],
    bundle: ProjectBundle,
    *,
    config: ResolvedVLMConfig | None = None,
) -> Generator[StreamEvent, None, None]:
    """Stream VLM chat responses with real-time tool call updates.

    Yields StreamEvent objects for:
    - TEXT_DELTA: incremental text content
    - TOOL_CALL_START: tool call begins (name available)
    - TOOL_CALL_ARGS: streaming argument chunks
    - TOOL_CALL_END: tool call complete, arguments ready
    - TOOL_RESULT: tool execution result
    - BUNDLE_UPDATE: bundle state after tool execution
    - DONE: final message complete
    - ERROR: error occurred
    """
    resolved = config or resolve_vlm_config()
    sanitized = _sanitize_messages(messages, bundle)
    if not sanitized:
        yield StreamEvent(StreamEventType.ERROR, {"message": "At least one chat message is required."})
        return

    if resolved.backend == "stub":
        yield StreamEvent(StreamEventType.TEXT_DELTA, {"text": "Stub backend is enabled."})
        yield StreamEvent(StreamEventType.DONE, {"message": "Replace with an OpenAI-compatible backend."})
        return

    if not resolved.model:
        yield StreamEvent(StreamEventType.ERROR, {"message": "VLM model is not configured."})
        return
    if not resolved.api_key:
        yield StreamEvent(StreamEventType.ERROR, {"message": "VLM API key is not configured."})
        return

    if _uses_anthropic_protocol(resolved):
        yield from _run_anthropic_vlm_chat_stream(sanitized, bundle, resolved)
        return

    working_bundle = bundle.model_copy(deep=True)
    raw_messages: list[dict[str, Any]] = [{"role": item.role, "content": item.content} for item in sanitized]
    tool_specs = _build_openai_tools()

    for _ in range(6):
        # Stream the response
        accumulated_text = ""
        tool_calls_buffer: dict[int, dict[str, Any]] = {}

        try:
            for event in _stream_openai_compatible_chat(raw_messages, resolved, tools=tool_specs):
                if event["type"] == "text_delta":
                    delta = event.get("text", "")
                    accumulated_text += delta
                    yield StreamEvent(StreamEventType.TEXT_DELTA, {"text": delta})

                elif event["type"] == "tool_call_start":
                    idx = event.get("index", 0)
                    tool_name = event.get("name", "")
                    tool_id = event.get("id", "")
                    tool_calls_buffer[idx] = {
                        "id": tool_id,
                        "name": tool_name,
                        "arguments": "",
                    }
                    yield StreamEvent(StreamEventType.TOOL_CALL_START, {
                        "index": idx,
                        "tool_name": tool_name,
                        "tool_call_id": tool_id,
                    })

                elif event["type"] == "tool_call_args":
                    idx = event.get("index", 0)
                    args_delta = event.get("args", "")
                    if idx in tool_calls_buffer:
                        tool_calls_buffer[idx]["arguments"] += args_delta
                    yield StreamEvent(StreamEventType.TOOL_CALL_ARGS, {
                        "index": idx,
                        "args_delta": args_delta,
                    })

                elif event["type"] == "done":
                    break

                elif event["type"] == "error":
                    yield StreamEvent(StreamEventType.ERROR, {"message": event.get("message", "Unknown error")})
                    return

        except Exception as exc:
            yield StreamEvent(StreamEventType.ERROR, {"message": str(exc)})
            return

        # Process tool calls if any
        if tool_calls_buffer:
            tool_calls_list = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"],
                    },
                }
                for tc in tool_calls_buffer.values()
            ]
            raw_messages.append(
                {
                    "role": "assistant",
                    "content": accumulated_text or "",
                    "tool_calls": tool_calls_list,
                }
            )

            for idx, tc in tool_calls_buffer.items():
                tool_name = tc["name"]
                arguments_str = tc["arguments"]
                tool_call_id = tc["id"]

                yield StreamEvent(StreamEventType.TOOL_CALL_END, {
                    "index": idx,
                    "tool_name": tool_name,
                    "tool_call_id": tool_call_id,
                    "arguments": arguments_str,
                })

                try:
                    arguments = _parse_tool_arguments(arguments_str)
                    working_bundle, output = execute_agent_tool(tool_name, working_bundle, arguments)
                    tool_error: str | None = None
                except Exception as exc:
                    raw_msg = str(exc)
                    tool_error = raw_msg[:1200] + ("…[truncated]" if len(raw_msg) > 1200 else "")
                    output = {"error": tool_error}

                yield StreamEvent(StreamEventType.TOOL_RESULT, {
                    "index": idx,
                    "tool_name": tool_name,
                    "tool_call_id": tool_call_id,
                    "output": output,
                    "error": tool_error,
                })

                yield StreamEvent(StreamEventType.BUNDLE_UPDATE, {
                    "bundle": working_bundle.model_dump(mode="json"),
                })

                tool_result_payload: dict[str, Any]
                if tool_error:
                    tool_result_payload = {
                        "error": tool_error,
                        "note": "Tool execution failed. Do NOT retry the same call.",
                    }
                else:
                    tool_result_payload = _tool_message_payload(tool_name, output)
                raw_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": json.dumps(tool_result_payload, ensure_ascii=False),
                    }
                )

                if tool_name == "capture_camera_image" and output.get("preview_png_base64"):
                    raw_messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Here is the preview image requested."},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{output['preview_png_base64']}"},
                                },
                            ],
                        }
                    )
            continue

        # No tool calls - final response
        yield StreamEvent(StreamEventType.DONE, {
            "content": accumulated_text,
            "bundle": working_bundle.model_dump(mode="json"),
        })
        return

    yield StreamEvent(StreamEventType.ERROR, {"message": "VLM tool loop exceeded maximum rounds."})


def _run_anthropic_vlm_chat_stream(
    sanitized: list[VLMChatMessage],
    bundle: ProjectBundle,
    config: ResolvedVLMConfig,
) -> Generator[StreamEvent, None, None]:
    working_bundle = bundle.model_copy(deep=True)
    system_prompt, raw_messages = _build_anthropic_messages(sanitized)
    tool_specs = _build_anthropic_tools()

    for _ in range(6):
        accumulated_text = ""
        tool_calls_buffer: dict[int, dict[str, Any]] = {}

        try:
            for event in _stream_anthropic_messages(system_prompt, raw_messages, config, tools=tool_specs):
                if event["type"] == "text_delta":
                    delta = str(event.get("text") or "")
                    accumulated_text += delta
                    yield StreamEvent(StreamEventType.TEXT_DELTA, {"text": delta})

                elif event["type"] == "tool_call_start":
                    idx = int(event.get("index", 0))
                    tool_calls_buffer[idx] = {
                        "id": str(event.get("id") or ""),
                        "name": str(event.get("name") or ""),
                        "arguments": "",
                    }
                    yield StreamEvent(
                        StreamEventType.TOOL_CALL_START,
                        {
                            "index": idx,
                            "tool_name": tool_calls_buffer[idx]["name"],
                            "tool_call_id": tool_calls_buffer[idx]["id"],
                        },
                    )

                elif event["type"] == "tool_call_args":
                    idx = int(event.get("index", 0))
                    args_delta = str(event.get("args") or "")
                    if idx in tool_calls_buffer:
                        tool_calls_buffer[idx]["arguments"] += args_delta
                    yield StreamEvent(StreamEventType.TOOL_CALL_ARGS, {"index": idx, "args_delta": args_delta})

                elif event["type"] == "done":
                    break

                elif event["type"] == "error":
                    yield StreamEvent(StreamEventType.ERROR, {"message": event.get("message", "Unknown error")})
                    return

        except Exception as exc:
            yield StreamEvent(StreamEventType.ERROR, {"message": str(exc)})
            return

        if tool_calls_buffer:
            assistant_blocks: list[dict[str, Any]] = []
            if accumulated_text:
                assistant_blocks.append({"type": "text", "text": accumulated_text})

            for idx, tc in tool_calls_buffer.items():
                arguments_str = tc["arguments"]
                yield StreamEvent(
                    StreamEventType.TOOL_CALL_END,
                    {
                        "index": idx,
                        "tool_name": tc["name"],
                        "tool_call_id": tc["id"],
                        "arguments": arguments_str,
                    },
                )

                arguments = _parse_tool_arguments(arguments_str)
                assistant_blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": arguments,
                    }
                )

            raw_messages.append({"role": "assistant", "content": assistant_blocks})

            for idx, tc in tool_calls_buffer.items():
                arguments = _parse_tool_arguments(tc["arguments"])
                working_bundle, trace, tool_result_payload, image_followup = _execute_tool_for_chat(
                    tc["name"],
                    working_bundle,
                    arguments,
                )
                tool_error = trace.output.get("error") if isinstance(trace.output, dict) else None

                yield StreamEvent(
                    StreamEventType.TOOL_RESULT,
                    {
                        "index": idx,
                        "tool_name": tc["name"],
                        "tool_call_id": tc["id"],
                        "output": trace.output,
                        "error": tool_error,
                    },
                )
                yield StreamEvent(StreamEventType.BUNDLE_UPDATE, {"bundle": working_bundle.model_dump(mode="json")})

                raw_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tc["id"],
                                "content": json.dumps(tool_result_payload, ensure_ascii=False),
                            }
                        ],
                    }
                )
                if image_followup is not None:
                    raw_messages.append(_convert_openai_image_message_to_anthropic(image_followup))
            continue

        yield StreamEvent(StreamEventType.DONE, {"content": accumulated_text, "bundle": working_bundle.model_dump(mode="json")})
        return

    yield StreamEvent(StreamEventType.ERROR, {"message": "VLM tool loop exceeded maximum rounds."})


def _stream_openai_compatible_chat(
    messages: list[dict[str, Any]],
    config: ResolvedVLMConfig,
    *,
    tools: list[dict[str, Any]] | None = None,
) -> Generator[dict[str, Any], None, None]:
    """Stream OpenAI-compatible chat completion responses."""
    import urllib.error
    import urllib.request

    base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")
    url = f"{base_url}/chat/completions"
    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools
        # Note: tool_choice is omitted for broader API compatibility.
        # Many OpenAI-compatible APIs don't support the tool_choice parameter
        # or require it in different formats (string vs object).

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            buffer = ""
            for chunk in response:
                buffer += chunk.decode("utf-8")
                while "\n\n" in buffer:
                    line, buffer = buffer.split("\n\n", 1)
                    line = line.strip()
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]  # Remove "data: " prefix
                    if data_str == "[DONE]":
                        yield {"type": "done"}
                        return
                    try:
                        chunk_data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk_data.get("choices", [])
                    if not choices:
                        continue

                    delta = choices[0].get("delta", {})
                    if isinstance(delta, dict):
                        # Text content
                        content = delta.get("content")
                        if content:
                            yield {"type": "text_delta", "text": content}

                        # Tool calls
                        tool_calls = delta.get("tool_calls")
                        if isinstance(tool_calls, list):
                            for tc in tool_calls:
                                idx = tc.get("index", 0)
                                if "id" in tc:
                                    yield {
                                        "type": "tool_call_start",
                                        "index": idx,
                                        "id": tc["id"],
                                        "name": tc.get("function", {}).get("name", ""),
                                    }
                                func = tc.get("function", {})
                                if isinstance(func, dict) and "arguments" in func:
                                    args_delta = func.get("arguments", "")
                                    if args_delta:
                                        yield {
                                            "type": "tool_call_args",
                                            "index": idx,
                                            "args": args_delta,
                                        }

            # Handle any remaining buffer
            if buffer.strip():
                yield {"type": "done"}

    except GeneratorExit:
        raise
    except Exception as exc:
        if isinstance(exc, urllib_error.HTTPError):
            detail = exc.read().decode("utf-8", errors="replace")
            yield {"type": "error", "message": f"VLM HTTP {exc.code}: {detail}"}
            return
        yield {"type": "error", "message": str(exc)}


def _stream_anthropic_messages(
    system_prompt: str,
    messages: list[dict[str, Any]],
    config: ResolvedVLMConfig,
    *,
    tools: list[dict[str, Any]] | None = None,
) -> Generator[dict[str, Any], None, None]:
    base_url = (config.base_url or "https://api.anthropic.com/v1").rstrip("/")
    url = f"{base_url}/messages"
    payload: dict[str, Any] = {
        "model": config.model,
        "system": system_prompt,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": 2048,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools

    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-api-key": str(config.api_key),
            "Authorization": f"Bearer {config.api_key}",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    try:
        with urllib_request.urlopen(req, timeout=120) as response:
            buffer = ""
            for chunk in response:
                buffer += chunk.decode("utf-8")
                while "\n\n" in buffer:
                    raw_event, buffer = buffer.split("\n\n", 1)
                    if not raw_event.strip():
                        continue

                    event_name: str | None = None
                    data_lines: list[str] = []
                    for line in raw_event.splitlines():
                        if line.startswith("event: "):
                            event_name = line[7:].strip()
                        elif line.startswith("data: "):
                            data_lines.append(line[6:])
                    if not data_lines:
                        continue

                    data_str = "\n".join(data_lines)
                    try:
                        event_payload = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    event_type = event_name or str(event_payload.get("type") or "")
                    if event_type == "content_block_start":
                        index = int(event_payload.get("index", 0))
                        block = event_payload.get("content_block") or {}
                        if isinstance(block, dict) and block.get("type") == "tool_use":
                            yield {
                                "type": "tool_call_start",
                                "index": index,
                                "id": block.get("id", ""),
                                "name": block.get("name", ""),
                            }
                    elif event_type == "content_block_delta":
                        index = int(event_payload.get("index", 0))
                        delta = event_payload.get("delta") or {}
                        if isinstance(delta, dict):
                            if delta.get("type") == "text_delta" and delta.get("text"):
                                yield {"type": "text_delta", "text": delta.get("text", "")}
                            elif delta.get("type") == "input_json_delta" and delta.get("partial_json"):
                                yield {
                                    "type": "tool_call_args",
                                    "index": index,
                                    "args": delta.get("partial_json", ""),
                                }
                    elif event_type in {"message_stop", "done"}:
                        yield {"type": "done"}
                        return
                    elif event_type == "error" or event_payload.get("type") == "error":
                        yield {"type": "error", "message": data_str}
                        return

            if buffer.strip():
                yield {"type": "done"}

    except GeneratorExit:
        raise
    except Exception as exc:
        if isinstance(exc, urllib_error.HTTPError):
            detail = exc.read().decode("utf-8", errors="replace")
            yield {"type": "error", "message": f"VLM HTTP {exc.code}: {detail}"}
            return
        yield {"type": "error", "message": str(exc)}


def _sanitize_messages(messages: list[VLMChatMessage], bundle: ProjectBundle) -> list[VLMChatMessage]:
    sanitized = [message for message in messages if message.content.strip()]

    # Check whether the local UniPose inference runtime is configured so the
    # system prompt can guide the model to use the appropriate tools.
    from ..pose_providers.unipose_runtime import UniPoseRuntimeConfig  # noqa: PLC0415
    _unipose_cfg = UniPoseRuntimeConfig.from_env()
    unipose_ready = _unipose_cfg is not None and _unipose_cfg.is_ready
    if unipose_ready:
        unipose_hint = (
            "UniPose runtime: AVAILABLE — `unipose_generate_pose` accepts any natural-language prompt. "
            "IMPORTANT: Prompts MUST be in ENGLISH with DETAILED body motion descriptions. "
            "Example: 'A person standing with arms crossed over chest, head tilted slightly right'."
        )
    else:
        unipose_hint = (
            "UniPose runtime: NOT CONFIGURED — `unipose_generate_pose` falls back to keyword matching "
            "only. Supported keywords: wave/挥手, raise hand/举手, sit/seated/坐, crouch/蹲, "
            "reach/伸手, lean/俯身. "
            "IMPORTANT: if the user's intent maps to a named preset, prefer `set_actor_pose_preset` "
            "instead of `unipose_generate_pose`."
        )

    system_content = (
        "You are a pose editing copilot for a single-character keyframe studio.\n"
        "Use tools whenever state inspection or modification is needed.\n"
        "Do not guess entity parameters when tools can inspect them.\n"
        "If image inspection is needed, call `capture_camera_image`.\n"
        "To change the actor's pose use `set_actor_pose_preset` (preferred) or "
        "`unipose_generate_pose` for natural-language requests. "
        "Named presets: standing, wave, reach_up, reach_forward, lean_forward, seated, crouch.\n"
        "UNIPOSE PROMPT RULES: When calling unipose_generate_pose or unipose_refine_pose, "
        "you MUST translate user requests into ENGLISH with DETAILED body motion descriptions. "
        "Describe specific joint angles, limb positions, and body orientation. "
        "Avoid vague terms like 'cool pose' or single words. "
        "Example: user says '他双手抱胸' → prompt: 'A person standing with arms crossed over chest, "
        "hands placed on opposite shoulders, elbows pointing outward'.\n"
        f"{unipose_hint}\n"
        "After any pose-changing tool call, always check `pose_changed` in the result. "
        "If False, the pose was NOT updated — try a different tool or strategy.\n"
        f"Current workspace goal: {bundle.intent.narrative_goal}\n"
        f"Primary actor id: {bundle.keyframe.actor.actor_id}\n"
        f"Current pose preset: {bundle.keyframe.actor.humanoid_pose.preset}"
    )
    system_message = VLMChatMessage(
        role="system",
        content=system_content,
    )
    if not sanitized:
        return [system_message]
    if sanitized[0].role == "system":
        merged_system = VLMChatMessage(
            role="system",
            content=f"{system_content}\n\nAdditional client instructions:\n{sanitized[0].content}",
        )
        return [merged_system, *sanitized[1:]]
    return [system_message, *sanitized]


def _post_openai_compatible_chat(
    messages: list[dict[str, Any]],
    config: ResolvedVLMConfig,
    *,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, object]:
    base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")
    url = f"{base_url}/chat/completions"
    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
    }
    if tools:
        payload["tools"] = tools
        # Note: tool_choice is omitted for broader API compatibility.
    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
        },
        method="POST",
    )

    attempts = max(1, config.max_retries + 1)
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            with urllib_request.urlopen(req, timeout=120) as response:
                raw = response.read().decode("utf-8")
            return json.loads(raw)
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"VLM HTTP {exc.code}: {detail}")
        except Exception as exc:
            last_error = exc
    if last_error is None:
        raise RuntimeError("Unknown VLM request failure.")
    raise RuntimeError(f"VLM request failed: {last_error}") from last_error



def _post_anthropic_messages(
    system_prompt: str,
    messages: list[dict[str, Any]],
    config: ResolvedVLMConfig,
    *,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, object]:
    base_url = (config.base_url or "https://api.anthropic.com/v1").rstrip("/")
    url = f"{base_url}/messages"
    payload: dict[str, Any] = {
        "model": config.model,
        "system": system_prompt,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": 2048,
    }
    if tools:
        payload["tools"] = tools

    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-api-key": str(config.api_key),
            "Authorization": f"Bearer {config.api_key}",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    attempts = max(1, config.max_retries + 1)
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            with urllib_request.urlopen(req, timeout=120) as response:
                raw = response.read().decode("utf-8")
            return json.loads(raw)
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"VLM HTTP {exc.code}: {detail}")
        except Exception as exc:
            last_error = exc
    if last_error is None:
        raise RuntimeError("Unknown VLM request failure.")
    raise RuntimeError(f"VLM request failed: {last_error}") from last_error


def _extract_assistant_message(payload: dict[str, object]) -> VLMChatMessage:
    message = _extract_assistant_payload(payload)
    content = message.get("content", "")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        content = "\n".join(part for part in parts if part)
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("VLM response content is empty.")
    return VLMChatMessage(role="assistant", content=content.strip())


def _extract_assistant_payload(payload: dict[str, object]) -> dict[str, Any]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("VLM response missing `choices`.")
    first = choices[0]
    if not isinstance(first, dict):
        raise RuntimeError("VLM response choice is malformed.")
    message = first.get("message")
    if not isinstance(message, dict):
        raise RuntimeError("VLM response missing assistant message.")
    return message


def _build_openai_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in list_agent_tools()
    ]


def _build_anthropic_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["input_schema"],
        }
        for tool in list_agent_tools()
    ]


def _parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if isinstance(raw_arguments, str):
        parsed = json.loads(raw_arguments or "{}")
        if not isinstance(parsed, dict):
            raise RuntimeError("Tool arguments must decode to an object.")
        return parsed
    raise RuntimeError("Tool arguments are malformed.")


def _tool_message_payload(tool_name: str, output: dict[str, Any]) -> dict[str, Any]:
    if tool_name == "capture_camera_image" and "preview_png_base64" in output:
        return {
            "camera": output.get("camera"),
            "preview_png_base64_length": len(str(output.get("preview_png_base64") or "")),
        }
    return output
