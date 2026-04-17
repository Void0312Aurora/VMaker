from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from .config import resolve_comfyui_config
from .transport import _queue_prompt, _wait_for_history, upload_reference_image

DEFAULT_WD14_MODEL = "wd-v1-4-moat-tagger-v2"
DEFAULT_WD14_THRESHOLD = 0.35
DEFAULT_WD14_CHARACTER_THRESHOLD = 0.85


def _image_path_to_data_url(path: str | Path) -> str:
    payload = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


def _extract_tags_from_history(history: dict[str, Any]) -> str:
    outputs = history.get("outputs")
    if not isinstance(outputs, dict):
        raise RuntimeError("WD14 history missing outputs.")

    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        tags = node_output.get("tags")
        if isinstance(tags, list) and tags:
            text = str(tags[0]).strip()
            if text:
                return text
    raise RuntimeError("WD14 history did not contain any tags.")


def infer_danbooru_tags(
    image_path: str | Path,
    *,
    model: str = DEFAULT_WD14_MODEL,
    threshold: float = DEFAULT_WD14_THRESHOLD,
    character_threshold: float = DEFAULT_WD14_CHARACTER_THRESHOLD,
    replace_underscore: bool = False,
    trailing_comma: bool = False,
    exclude_tags: str = "",
    timeout: float = 300.0,
) -> str:
    config = resolve_comfyui_config()
    uploaded_name = upload_reference_image(config.base_url, _image_path_to_data_url(image_path))
    workflow = {
        "1": {
            "class_type": "LoadImage",
            "inputs": {
                "image": uploaded_name,
                "upload": "image",
            },
        },
        "2": {
            "class_type": "WD14Tagger|pysssss",
            "inputs": {
                "image": ["1", 0],
                "model": model,
                "threshold": threshold,
                "character_threshold": character_threshold,
                "replace_underscore": replace_underscore,
                "trailing_comma": trailing_comma,
                "exclude_tags": exclude_tags,
            },
        },
    }
    prompt_id = _queue_prompt(config.base_url, workflow)
    history = _wait_for_history(config.base_url, prompt_id, timeout=timeout)
    return _extract_tags_from_history(history)


def prepend_reference_tags(prompt: str, reference_tags: str) -> str:
    cleaned_tags = reference_tags.strip().strip(",")
    cleaned_prompt = prompt.strip().strip(",")
    if not cleaned_tags:
        return cleaned_prompt
    if not cleaned_prompt:
        return cleaned_tags
    return f"{cleaned_tags}, {cleaned_prompt}"
