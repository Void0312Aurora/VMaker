from __future__ import annotations

import json
import time
import uuid
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from .images import _decode_base64_image

class ComfyUIError(RuntimeError):
    pass

def ping_comfyui(base_url: str) -> bool:
    try:
        with urllib_request.urlopen(f"{base_url}/system_stats", timeout=3) as response:
            return response.status == 200
    except Exception:
        return False


def _json_request(url: str, payload: dict[str, Any] | None = None, *, timeout: int = 180) -> dict[str, Any]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib_request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib_request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib_error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "ignore")
        except Exception:
            detail = exc.reason
        raise ComfyUIError(f"ComfyUI HTTP {exc.code}: {detail}") from exc
    except urllib_error.URLError as exc:
        raise ComfyUIError(f"ComfyUI request failed: {exc}") from exc

def upload_reference_image(base_url: str, image_base64: str) -> str:
    image_bytes, ext = _decode_base64_image(image_base64)
    filename = f"keyframe_studio_ref_{uuid.uuid4().hex[:8]}{ext}"
    boundary = f"----KeyframeStudioBoundary{uuid.uuid4().hex}"
    body = bytearray()

    def append_field(name: str, value: str) -> None:
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.extend(value.encode("utf-8"))
        body.extend(b"\r\n")

    body.extend(f"--{boundary}\r\n".encode("utf-8"))
    body.extend(
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'.encode("utf-8")
    )
    body.extend(f"Content-Type: image/{ext.lstrip('.')}\r\n\r\n".encode("utf-8"))
    body.extend(image_bytes)
    body.extend(b"\r\n")
    append_field("type", "input")
    append_field("overwrite", "true")
    body.extend(f"--{boundary}--\r\n".encode("utf-8"))

    req = urllib_request.Request(
        f"{base_url}/upload/image",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=120) as response:
            payload = json.loads(response.read())
    except urllib_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")
        raise ComfyUIError(f"ComfyUI upload failed: HTTP {exc.code}: {detail}") from exc
    except urllib_error.URLError as exc:
        raise ComfyUIError(f"ComfyUI upload failed: {exc}") from exc

    name = payload.get("name") or filename
    subfolder = payload.get("subfolder")
    return f"{subfolder}/{name}" if subfolder else str(name)

def _queue_prompt(base_url: str, workflow: dict[str, Any]) -> str:
    payload = _json_request(
        f"{base_url}/prompt",
        {
            "prompt": workflow,
            "client_id": f"keyframe-studio-{uuid.uuid4().hex}",
        },
        timeout=120,
    )
    prompt_id = payload.get("prompt_id")
    if not prompt_id:
        raise ComfyUIError(f"ComfyUI queue response missing prompt_id: {payload}")
    return str(prompt_id)


def _wait_for_history(base_url: str, prompt_id: str, timeout: float = 300.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        history = _json_request(f"{base_url}/history/{urllib_parse.quote(prompt_id)}", timeout=30)
        if prompt_id in history:
            return history[prompt_id]
        time.sleep(1.0)
    raise ComfyUIError(f"Timed out waiting for ComfyUI history for prompt_id={prompt_id}")


def _normalize_image_ref(image: dict[str, Any]) -> dict[str, str]:
    return {
        "filename": str(image["filename"]),
        "subfolder": str(image.get("subfolder", "")),
        "type": str(image.get("type", "output")),
    }


def _extract_output_image_refs(history_entry: dict[str, Any]) -> list[dict[str, str]]:
    outputs = history_entry.get("outputs") or {}
    image_refs: list[dict[str, str]] = []
    for node_output in outputs.values():
        images = node_output.get("images")
        if not isinstance(images, list):
            continue
        for image in images:
            if isinstance(image, dict) and image.get("filename"):
                image_refs.append(_normalize_image_ref(image))
    if not image_refs:
        raise ComfyUIError(f"ComfyUI history did not contain output images: {history_entry}")
    return image_refs


def _select_primary_output_image_ref(image_refs: list[dict[str, str]]) -> dict[str, str]:
    for image_ref in image_refs:
        if image_ref["filename"].startswith("keyframe_studio_preview"):
            return image_ref
    return image_refs[0]


def _select_output_image_ref_by_prefix(image_refs: list[dict[str, str]], prefix: str) -> dict[str, str]:
    for image_ref in image_refs:
        if image_ref["filename"].startswith(prefix):
            return image_ref
    raise ComfyUIError(f"ComfyUI history did not contain an image with prefix `{prefix}`: {image_refs}")


def _extract_output_image_ref(history_entry: dict[str, Any]) -> dict[str, str]:
    return _select_primary_output_image_ref(_extract_output_image_refs(history_entry))


def _fetch_output_image(base_url: str, image_ref: dict[str, str]) -> bytes:
    query = urllib_parse.urlencode(image_ref)
    req = urllib_request.Request(f"{base_url}/view?{query}", method="GET")
    try:
        with urllib_request.urlopen(req, timeout=120) as response:
            return response.read()
    except urllib_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")
        raise ComfyUIError(f"ComfyUI image fetch failed: HTTP {exc.code}: {detail}") from exc
    except urllib_error.URLError as exc:
        raise ComfyUIError(f"ComfyUI image fetch failed: {exc}") from exc
