from __future__ import annotations

from .workflows import (
    WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_MINIMAL,
    WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL,
)

def _prepend_trigger_words(prompt: str, trigger_words: str) -> str:
    prompt_text = prompt.strip()
    trigger_text = trigger_words.strip()
    if not trigger_text:
        return prompt_text
    if not prompt_text:
        return trigger_text
    if trigger_text.casefold() in prompt_text.casefold():
        return prompt_text
    return f"{trigger_text}, {prompt_text}"


def _prepend_trigger_phrases(prompt: str, trigger_phrases: list[str]) -> str:
    combined_prompt = prompt.strip()
    for phrase in trigger_phrases:
        combined_prompt = _prepend_trigger_words(combined_prompt, phrase)
    return combined_prompt

def _compose_prompt_parts(*parts: str) -> str:
    normalized: list[str] = []
    for part in parts:
        cleaned = " ".join(part.strip().split())
        if cleaned:
            normalized.append(cleaned)
    return ", ".join(normalized)


def _build_workflow_prompt_bundle(
    *,
    workflow_name: str | None,
    base_prompt: str,
    background_prompt: str,
    ground_prompt: str,
    has_pose: bool,
    has_style_reference: bool,
    has_style_lora: bool,
) -> dict[str, str]:
    workflow_prompts = {
        "base": base_prompt,
        "background": background_prompt,
        "ground": ground_prompt,
    }
    if not workflow_name:
        return workflow_prompts

    character_identity_parts: list[str] = []
    style_finish_parts: list[str] = []
    if workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_MINIMAL:
        character_identity_parts = [
            "reference-character fidelity",
            "matching hairstyle and outfit language",
            "preserve character identity cues",
        ]
    elif workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL:
        character_identity_parts = [
            "reference-character fidelity",
            "matching hairstyle and outfit language",
            "preserve character identity cues",
        ]
        style_finish_parts = [
            "vibrant anime palette",
            "clean school-uniform design details",
            "stylized key visual finish",
        ]

    scene_context = _compose_prompt_parts(
        f"background context: {background_prompt}",
        f"ground plane: {ground_prompt}",
    )
    structural_prompt = _compose_prompt_parts(
        base_prompt,
        "anime keyframe render",
        "full-scene composition",
        "coherent full-body character",
        "readable anatomy",
        "grounded feet",
        "clean silhouette",
        "natural camera perspective",
        "integrated character and environment",
        "clear contact shadow",
        "pose-accurate framing" if has_pose else "",
        *character_identity_parts,
        scene_context,
    )
    detail_prompt = _compose_prompt_parts(
        base_prompt,
        "masterpiece",
        "best quality",
        "polished anime illustration",
        "premium keyframe finish",
        "crisp lineart",
        "refined cel shading",
        "detailed face",
        "expressive eyes",
        "clean hands",
        "coherent lighting",
        "scene-consistent colors",
        "subtle contact shadow",
        "character design consistency",
        *character_identity_parts,
        "style-faithful rendering" if has_style_reference or has_style_lora else "",
        *style_finish_parts,
        scene_context,
    )
    workflow_prompts["external_pass1"] = structural_prompt
    workflow_prompts["external_pass2"] = detail_prompt
    return workflow_prompts
