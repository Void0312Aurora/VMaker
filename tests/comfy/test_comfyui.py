import base64
import io
from pathlib import Path

from PIL import Image

from keyframe_studio.comfy.client import (
    ActorCropRegion,
    _build_actor_free_init_image,
    _composite_actor_crop,
    _plan_actor_crop,
    _resolve_environment_denoise,
    build_actor_inpaint_workflow,
    build_environment_img2img_workflow,
    build_layered_img2img_workflow,
    list_available_checkpoints,
    list_available_loras,
)
from keyframe_studio.comfy.prompts import _build_workflow_prompt_bundle
from keyframe_studio.comfy.tags import _extract_tags_from_history, prepend_reference_tags
from keyframe_studio.comfy.workflows import (
    WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL,
    build_official_img2img_pose_minimal_workflow,
)


def _find_nodes(workflow: dict[str, dict[str, object]], class_type: str) -> list[tuple[str, dict[str, object]]]:
    return [(node_id, node) for node_id, node in workflow.items() if node["class_type"] == class_type]


def _find_node_by_input(
    workflow: dict[str, dict[str, object]],
    class_type: str,
    key: str,
    value: object,
) -> tuple[str, dict[str, object]]:
    for node_id, node in _find_nodes(workflow, class_type):
        if node["inputs"].get(key) == value:
            return node_id, node
    raise AssertionError(f"Could not find {class_type} node with {key}={value!r}")


def _to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def test_list_available_checkpoints_filters_placeholders(tmp_path: Path):
    checkpoints = tmp_path / "models" / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "Animagine_XL_4.safetensors").write_text("x", encoding="utf-8")
    (checkpoints / "put_checkpoints_here").write_text("x", encoding="utf-8")
    (checkpoints / "notes.txt").write_text("x", encoding="utf-8")

    result = list_available_checkpoints(tmp_path)

    assert result == ["Animagine_XL_4.safetensors"]


def test_list_available_loras_filters_placeholders(tmp_path: Path):
    loras = tmp_path / "models" / "loras"
    loras.mkdir(parents=True)
    (loras / "Blue_archive_style.safetensors").write_text("x", encoding="utf-8")
    (loras / "put_loras_here").write_text("x", encoding="utf-8")
    (loras / "notes.txt").write_text("x", encoding="utf-8")

    result = list_available_loras(tmp_path)

    assert result == ["Blue_archive_style.safetensors"]


def test_plan_actor_crop_expands_mask_region_and_scales_small_actor():
    mask = Image.new("L", (672, 1024), 0)
    for x in range(272, 400):
        for y in range(428, 636):
            mask.putpixel((x, y), 255)

    crop = _plan_actor_crop(_to_data_url(mask.convert("RGB")))

    assert crop is not None
    assert crop.left < 272
    assert crop.top < 428
    assert crop.right > 400
    assert crop.bottom > 636
    assert crop.resized_height >= crop.size[1]
    assert crop.resized_width >= crop.size[0]
    assert crop.resized_width % 8 == 0
    assert crop.resized_height % 8 == 0
    assert crop.crop_mask_ratio > crop.full_mask_ratio


def test_resolve_environment_denoise_caps_for_anime_style_transfer():
    assert _resolve_environment_denoise(0.90, 0.0) == 0.85
    assert _resolve_environment_denoise(0.90, 0.017) == 0.82
    assert _resolve_environment_denoise(0.90, 0.05) == 0.78
    assert _resolve_environment_denoise(0.25, 0.017) == 0.25


def test_build_workflow_prompt_bundle_strengthens_external_prompts():
    prompts = _build_workflow_prompt_bundle(
        workflow_name="official_img2img_pose_character_style_minimal",
        base_prompt="Blue archive style, 1girl, school uniform",
        background_prompt="anime campus background, bright daylight",
        ground_prompt="stone courtyard with contact shadow",
        has_pose=True,
        has_style_reference=True,
        has_style_lora=True,
    )

    assert prompts["base"] == "Blue archive style, 1girl, school uniform"
    assert "grounded feet" in prompts["external_pass1"]
    assert "pose-accurate framing" in prompts["external_pass1"]
    assert "reference-character fidelity" in prompts["external_pass1"]
    assert "masterpiece" in prompts["external_pass2"]
    assert "style-faithful rendering" in prompts["external_pass2"]
    assert "vibrant anime palette" in prompts["external_pass2"]


def test_extract_tags_from_history_reads_wd14_output():
    history = {
        "outputs": {
            "2": {
                "tags": ["1girl, blue_hair, halo, school_uniform"],
            }
        }
    }

    result = _extract_tags_from_history(history)

    assert result == "1girl, blue_hair, halo, school_uniform"


def test_prepend_reference_tags_keeps_all_tags():
    result = prepend_reference_tags(
        "full body, standing outdoors",
        "1girl, blue_hair, halo, school_uniform",
    )

    assert result == "1girl, blue_hair, halo, school_uniform, full body, standing outdoors"


def test_build_official_img2img_pose_minimal_workflow_runs_two_pass_refinement():
    workflow, metadata = build_official_img2img_pose_minimal_workflow(
        prompt="1girl, standing in plaza",
        refine_prompt="masterpiece, best quality, polished anime illustration",
        negative_prompt="blurry",
        checkpoint="Illustrious-XL-v1.1.safetensors",
        init_image_name="scene.png",
        pose_image_name="pose.png",
        depth_image_name="depth.png",
        reference_image_name="character.png",
        style_image_name="style.png",
        actor_mask_name="actor_mask.png",
        pose_controlnet_name="control-lora-openposeXL2-rank256.safetensors",
        depth_controlnet_name="controlnet-depth-sdxl-1.0-mid.safetensors",
        pose_strength=0.65,
        pose_start_percent=0.0,
        pose_end_percent=0.75,
        depth_strength=0.55,
        depth_start_percent=0.0,
        depth_end_percent=0.7,
        lora_name=None,
        lora_strength_model=1.0,
        lora_strength_clip=1.0,
        style_lora_name="Blue_archive_style.safetensors",
        style_lora_strength_model=0.8,
        style_lora_strength_clip=1.0,
        seed=42,
        steps=36,
        cfg=5.0,
        denoise=0.66,
        workflow_label=WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL,
    )

    ksamplers = [node for _, node in _find_nodes(workflow, "KSampler")]
    save_nodes = [node for _, node in _find_nodes(workflow, "SaveImage")]
    clip_text_nodes = [node for _, node in _find_nodes(workflow, "CLIPTextEncode")]
    precise_nodes = [node for _, node in _find_nodes(workflow, "IPAdapterPreciseComposition")]

    assert len(ksamplers) == 2
    assert ksamplers[0]["inputs"]["seed"] == 42
    assert ksamplers[0]["inputs"]["steps"] == 36
    assert ksamplers[1]["inputs"]["seed"] == 143
    assert ksamplers[1]["inputs"]["steps"] == 36
    assert ksamplers[1]["inputs"]["denoise"] == 0.3
    assert save_nodes[0]["inputs"]["filename_prefix"].endswith("_pass1")
    assert save_nodes[1]["inputs"]["filename_prefix"].endswith("_final")
    assert len(precise_nodes) == 1
    assert precise_nodes[0]["inputs"]["weight"] == 0.38
    assert precise_nodes[0]["inputs"]["end_at"] == 0.45
    assert any(node["inputs"]["text"] == "masterpiece, best quality, polished anime illustration" for node in clip_text_nodes)
    assert metadata["pass1_prompt"] == "1girl, standing in plaza"
    assert metadata["pass2_prompt"] == "masterpiece, best quality, polished anime illustration"
    assert metadata["pass1_ipadapter_enabled"] is True
    assert metadata["pass1_ip_adapter_weight"] == 0.38
    assert metadata["pass1_ip_adapter_end_at"] == 0.45
    assert metadata["ipadapter_enabled"] is False
    assert metadata["ip_adapter_weight"] == 0.0
    assert metadata["style_ip_adapter_weight_style"] == 0.0
    assert metadata["v4_refine_reference_disabled"] is True
    assert metadata["v4_refine_style_reference_disabled"] is True


def test_build_actor_free_init_image_uses_ground_and_background_row_colors():
    preview = Image.new("RGB", (96, 128), (48, 96, 160))
    for y in range(64, 128):
        for x in range(96):
            preview.putpixel((x, y), (124, 138, 152))
    actor_mask = Image.new("L", (96, 128), 0)
    for x in range(40, 56):
        for y in range(44, 104):
            actor_mask.putpixel((x, y), 255)
    for x in range(28, 68):
        for y in range(40, 52):
            actor_mask.putpixel((x, y), 255)
    ground_mask = Image.new("L", (96, 128), 0)
    for y in range(64, 128):
        for x in range(96):
            ground_mask.putpixel((x, y), 255)

    encoded = _build_actor_free_init_image(
        _to_data_url(preview.convert("RGBA")),
        _to_data_url(actor_mask.convert("RGB")),
        ground_mask_data_url=_to_data_url(ground_mask.convert("RGB")),
    )
    result = Image.open(io.BytesIO(base64.b64decode(encoded.split(",", 1)[1]))).convert("RGB")

    for sample, target in {
        (48, 50): (48, 96, 160),
        (48, 88): (124, 138, 152),
        (32, 46): (48, 96, 160),
        (52, 100): (124, 138, 152),
    }.items():
        pixel = result.getpixel(sample)
        assert all(abs(channel - expected) <= 24 for channel, expected in zip(pixel, target))


def test_composite_actor_crop_ignores_low_delta_pixels_outside_rendered_actor():
    base_image = Image.new("RGBA", (96, 96), (40, 90, 150, 255))
    actor_init_crop = Image.new("RGBA", (96, 96), (40, 90, 150, 255))
    rendered_crop = Image.new("RGBA", (96, 96), (48, 96, 156, 255))
    actor_mask = Image.new("L", (96, 96), 0)
    for y in range(18, 88):
        for x in range(24, 72):
            actor_mask.putpixel((x, y), 255)
    for y in range(34, 78):
        for x in range(38, 58):
            rendered_crop.putpixel((x, y), (220, 80, 100, 255))

    result = _composite_actor_crop(
        base_image,
        actor_init_crop,
        rendered_crop,
        actor_mask,
        ActorCropRegion(0, 0, 96, 96, 96, 96, 0.1, 0.2),
    ).convert("RGBA")

    assert result.getpixel((48, 56))[:3] == (220, 80, 100)
    assert result.getpixel((30, 24))[:3] == (40, 90, 150)


def test_build_environment_img2img_workflow_emits_environment_output():
    workflow = build_environment_img2img_workflow(
        init_image_name="scene.png",
        ground_mask_name="ground.png",
        background_mask_name="background.png",
        depth_image_name="depth.png",
        background_prompt="anime sky",
        ground_prompt="anime grass",
        negative_prompt="blurry",
        checkpoint="Illustrious-XL-v1.1.safetensors",
        lora_name="Blue_archive_style.safetensors",
        lora_strength_model=0.8,
        lora_strength_clip=1.0,
        depth_controlnet="controlnet-depth-sdxl-1.0-mid.safetensors",
        depth_strength=0.75,
        depth_start_percent=0.0,
        depth_end_percent=1.0,
        steps=20,
        cfg=5.0,
        background_denoise=0.28,
        ground_denoise=0.4,
        seed=909071,
        sampler_name="dpmpp_2m_sde",
        scheduler="karras",
        save_debug_intermediates=True,
    )

    ksamplers = [node for _, node in _find_nodes(workflow, "KSampler")]
    save_nodes = [node for _, node in _find_nodes(workflow, "SaveImage")]
    prefixes = [node["inputs"]["filename_prefix"] for node in save_nodes]

    assert len(ksamplers) == 2
    assert [node["inputs"]["seed"] for node in ksamplers] == [909071, 909072]
    assert prefixes == [
        "keyframe_studio_scene",
        "keyframe_studio_background",
        "keyframe_studio_ground",
        "keyframe_studio_environment",
    ]


def test_build_actor_inpaint_workflow_uses_crop_controls_for_actor_pass():
    workflow = build_actor_inpaint_workflow(
        init_image_name="actor_init.png",
        reference_image_name="character.png",
        actor_mask_name="actor_mask.png",
        depth_image_name="actor_depth.png",
        base_prompt="1girl",
        negative_prompt="blurry",
        checkpoint="Illustrious-XL-v1.1.safetensors",
        lora_name="Blue_archive_style.safetensors",
        lora_strength_model=0.8,
        lora_strength_clip=1.0,
        ip_adapter_enabled=True,
        ip_adapter_preset="PLUS (high strength)",
        ip_adapter_weight=0.7,
        ip_adapter_weight_type="ease out",
        ip_adapter_start_at=0.0,
        ip_adapter_end_at=0.7,
        ip_adapter_embeds_scaling="K+mean(V) w/ C penalty",
        depth_controlnet="controlnet-depth-sdxl-1.0-mid.safetensors",
        depth_strength=0.75,
        depth_start_percent=0.0,
        depth_end_percent=1.0,
        pose_image_name="actor_pose.png",
        pose_controlnet="control-lora-openposeXL2-rank256.safetensors",
        pose_strength=0.9,
        pose_start_percent=0.0,
        pose_end_percent=1.0,
        steps=20,
        cfg=5.0,
        denoise=0.5,
        seed=909073,
        sampler_name="dpmpp_2m_sde",
        scheduler="karras",
    )

    _, init_image = _find_node_by_input(workflow, "LoadImage", "image", "actor_init.png")
    _, depth_image = _find_node_by_input(workflow, "LoadImage", "image", "actor_depth.png")
    actor_mask_id, _ = _find_node_by_input(workflow, "LoadImageMask", "image", "actor_mask.png")
    _, reference_image = _find_node_by_input(workflow, "LoadImage", "image", "character.png")
    _, pose_image = _find_node_by_input(workflow, "LoadImage", "image", "actor_pose.png")
    ip_apply_id, ip_apply = _find_nodes(workflow, "IPAdapterAdvanced")[0]
    ksampler_id, ksampler = _find_nodes(workflow, "KSampler")[0]
    save_node = _find_nodes(workflow, "SaveImage")[0][1]

    assert init_image["inputs"]["image"] == "actor_init.png"
    assert depth_image["inputs"]["image"] == "actor_depth.png"
    assert reference_image["inputs"]["image"] == "character.png"
    assert pose_image["inputs"]["image"] == "actor_pose.png"
    assert ip_apply["inputs"]["attn_mask"] == [actor_mask_id, 0]
    assert ksampler["inputs"]["seed"] == 909073
    assert ksampler["inputs"]["model"] == [ip_apply_id, 0]
    assert save_node["inputs"]["filename_prefix"] == "keyframe_studio_actor"


def test_build_layered_img2img_workflow_uses_reference_image_masks_and_checkpoint():
    workflow = build_layered_img2img_workflow(
        init_image_name="ref.png",
        reference_image_name=None,
        actor_mask_name="actor.png",
        ground_mask_name="ground.png",
        background_mask_name="background.png",
        depth_image_name="depth.png",
        base_prompt="heroic pose, cinematic lighting",
        background_prompt="clear blue sky",
        ground_prompt="green grass field",
        negative_prompt="blurry",
        checkpoint="Animagine_XL_4.safetensors",
        lora_name=None,
        lora_strength_model=0.0,
        lora_strength_clip=0.0,
        ip_adapter_enabled=False,
        ip_adapter_preset="PLUS (high strength)",
        ip_adapter_weight=0.7,
        ip_adapter_weight_type="ease out",
        ip_adapter_start_at=0.0,
        ip_adapter_end_at=0.7,
        ip_adapter_embeds_scaling="K+mean(V) w/ C penalty",
        depth_controlnet="controlnet-depth-sdxl-1.0-mid.safetensors",
        depth_strength=0.65,
        depth_start_percent=0.0,
        depth_end_percent=1.0,
        steps=24,
        cfg=7.0,
        denoise=0.48,
        seed=1234,
        sampler_name="euler",
        scheduler="normal",
    )

    _, init_image = _find_node_by_input(workflow, "LoadImage", "image", "ref.png")
    _, depth_image = _find_node_by_input(workflow, "LoadImage", "image", "depth.png")
    _, checkpoint = _find_node_by_input(workflow, "CheckpointLoaderSimple", "ckpt_name", "Animagine_XL_4.safetensors")
    _, controlnet = _find_node_by_input(
        workflow,
        "ControlNetLoader",
        "control_net_name",
        "controlnet-depth-sdxl-1.0-mid.safetensors",
    )
    _, background_mask = _find_node_by_input(workflow, "LoadImageMask", "image", "background.png")
    _, ground_mask = _find_node_by_input(workflow, "LoadImageMask", "image", "ground.png")
    _, actor_mask = _find_node_by_input(workflow, "LoadImageMask", "image", "actor.png")
    ksamplers = [node for _, node in _find_nodes(workflow, "KSampler")]

    assert init_image["inputs"]["image"] == "ref.png"
    assert depth_image["inputs"]["image"] == "depth.png"
    assert checkpoint["inputs"]["ckpt_name"] == "Animagine_XL_4.safetensors"
    assert controlnet["inputs"]["control_net_name"] == "controlnet-depth-sdxl-1.0-mid.safetensors"
    assert background_mask["inputs"]["channel"] == "red"
    assert ground_mask["inputs"]["channel"] == "red"
    assert actor_mask["inputs"]["channel"] == "red"
    assert len(_find_nodes(workflow, "VAEEncode")) == 0
    assert len(ksamplers) == 3
    assert [node["inputs"]["seed"] for node in ksamplers] == [1234, 1235, 1236]
    assert all(node["inputs"]["denoise"] == 0.48 for node in ksamplers)
    assert len(_find_nodes(workflow, "ConditioningCombine")) == 0


def test_build_layered_img2img_workflow_uses_lora_model_and_clip_when_enabled():
    workflow = build_layered_img2img_workflow(
        init_image_name="ref.png",
        reference_image_name=None,
        actor_mask_name="actor.png",
        ground_mask_name="ground.png",
        background_mask_name="background.png",
        depth_image_name="depth.png",
        base_prompt="Blue archive style, 1girl, full body",
        background_prompt="Blue archive style, school courtyard",
        ground_prompt="Blue archive style, grass field",
        negative_prompt="blurry",
        checkpoint="Illustrious-XL-v1.1.safetensors",
        lora_name="Blue_archive_style.safetensors",
        lora_strength_model=0.8,
        lora_strength_clip=1.0,
        ip_adapter_enabled=False,
        ip_adapter_preset="PLUS (high strength)",
        ip_adapter_weight=0.7,
        ip_adapter_weight_type="ease out",
        ip_adapter_start_at=0.0,
        ip_adapter_end_at=0.7,
        ip_adapter_embeds_scaling="K+mean(V) w/ C penalty",
        depth_controlnet="controlnet-depth-sdxl-1.0-mid.safetensors",
        depth_strength=0.75,
        depth_start_percent=0.0,
        depth_end_percent=1.0,
        steps=28,
        cfg=5.5,
        denoise=0.5,
        seed=4321,
        sampler_name="dpmpp_2m_sde",
        scheduler="karras",
    )

    lora_id, lora = _find_node_by_input(workflow, "LoraLoader", "lora_name", "Blue_archive_style.safetensors")
    text_encoders = [node for _, node in _find_nodes(workflow, "CLIPTextEncode")]
    ksamplers = [node for _, node in _find_nodes(workflow, "KSampler")]
    save_nodes = _find_nodes(workflow, "SaveImage")

    assert lora["inputs"]["strength_model"] == 0.8
    assert lora["inputs"]["strength_clip"] == 1.0
    assert all(node["inputs"]["clip"] == [lora_id, 1] for node in text_encoders)
    assert all(node["inputs"]["model"] == [lora_id, 0] for node in ksamplers)
    assert len(save_nodes) == 1


def test_build_layered_img2img_workflow_uses_ipadapter_only_for_actor_pass():
    workflow = build_layered_img2img_workflow(
        init_image_name="scene.png",
        reference_image_name="character.png",
        actor_mask_name="actor.png",
        ground_mask_name="ground.png",
        background_mask_name="background.png",
        depth_image_name="depth.png",
        base_prompt="1girl, full body",
        background_prompt="anime sky",
        ground_prompt="anime grass",
        negative_prompt="blurry",
        checkpoint="Illustrious-XL-v1.1.safetensors",
        lora_name="Blue_archive_style.safetensors",
        lora_strength_model=0.8,
        lora_strength_clip=1.0,
        ip_adapter_enabled=True,
        ip_adapter_preset="PLUS (high strength)",
        ip_adapter_weight=0.7,
        ip_adapter_weight_type="ease out",
        ip_adapter_start_at=0.0,
        ip_adapter_end_at=0.7,
        ip_adapter_embeds_scaling="K+mean(V) w/ C penalty",
        depth_controlnet="controlnet-depth-sdxl-1.0-mid.safetensors",
        depth_strength=0.75,
        depth_start_percent=0.0,
        depth_end_percent=1.0,
        steps=20,
        cfg=5.0,
        denoise=0.5,
        seed=909071,
        sampler_name="dpmpp_2m_sde",
        scheduler="karras",
    )

    _, scene_image = _find_node_by_input(workflow, "LoadImage", "image", "scene.png")
    actor_mask_id, _ = _find_node_by_input(workflow, "LoadImageMask", "image", "actor.png")
    _, reference_image = _find_node_by_input(workflow, "LoadImage", "image", "character.png")
    ip_loader_id, ip_loader = _find_node_by_input(workflow, "IPAdapterUnifiedLoader", "preset", "PLUS (high strength)")
    ip_apply_id, ip_apply = _find_nodes(workflow, "IPAdapterAdvanced")[0]
    _, prep_image = _find_nodes(workflow, "PrepImageForClipVision")[0]
    ksampler_ids = [node_id for node_id, _ in _find_nodes(workflow, "KSampler")]
    actor_ksampler = workflow[ksampler_ids[-1]]

    assert scene_image["inputs"]["image"] == "scene.png"
    assert reference_image["inputs"]["image"] == "character.png"
    assert prep_image["inputs"]["crop_position"] == "pad"
    assert ip_loader["inputs"]["model"] == ["3", 0]
    assert ip_apply["inputs"]["weight_type"] == "ease out"
    assert ip_apply["inputs"]["attn_mask"] == [actor_mask_id, 0]
    assert ip_apply["inputs"]["model"] == [ip_loader_id, 0]
    assert actor_ksampler["inputs"]["model"] == [ip_apply_id, 0]


def test_build_layered_img2img_workflow_can_save_debug_intermediates():
    workflow = build_layered_img2img_workflow(
        init_image_name="scene.png",
        reference_image_name=None,
        actor_mask_name="actor.png",
        ground_mask_name="ground.png",
        background_mask_name="background.png",
        depth_image_name="depth.png",
        base_prompt="1girl",
        background_prompt="anime sky",
        ground_prompt="anime grass",
        negative_prompt="blurry",
        checkpoint="Illustrious-XL-v1.1.safetensors",
        lora_name=None,
        lora_strength_model=0.0,
        lora_strength_clip=0.0,
        ip_adapter_enabled=False,
        ip_adapter_preset="PLUS (high strength)",
        ip_adapter_weight=0.7,
        ip_adapter_weight_type="ease out",
        ip_adapter_start_at=0.0,
        ip_adapter_end_at=0.7,
        ip_adapter_embeds_scaling="K+mean(V) w/ C penalty",
        depth_controlnet="controlnet-depth-sdxl-1.0-mid.safetensors",
        depth_strength=0.75,
        depth_start_percent=0.0,
        depth_end_percent=1.0,
        steps=20,
        cfg=5.0,
        denoise=0.5,
        seed=909071,
        sampler_name="dpmpp_2m_sde",
        scheduler="karras",
        save_debug_intermediates=True,
    )

    save_nodes = [node for _, node in _find_nodes(workflow, "SaveImage")]
    prefixes = [node["inputs"]["filename_prefix"] for node in save_nodes]

    assert prefixes == [
        "keyframe_studio_scene",
        "keyframe_studio_background",
        "keyframe_studio_ground",
        "keyframe_studio_preview",
    ]


def test_build_layered_img2img_workflow_can_apply_pose_control_to_actor_pass():
    workflow = build_layered_img2img_workflow(
        init_image_name="scene.png",
        reference_image_name="character.png",
        actor_mask_name="actor.png",
        ground_mask_name="ground.png",
        background_mask_name="background.png",
        depth_image_name="depth.png",
        base_prompt="1girl",
        background_prompt="anime sky",
        ground_prompt="anime grass",
        negative_prompt="blurry",
        checkpoint="Illustrious-XL-v1.1.safetensors",
        lora_name="Blue_archive_style.safetensors",
        lora_strength_model=0.8,
        lora_strength_clip=1.0,
        ip_adapter_enabled=True,
        ip_adapter_preset="PLUS (high strength)",
        ip_adapter_weight=0.7,
        ip_adapter_weight_type="ease out",
        ip_adapter_start_at=0.0,
        ip_adapter_end_at=0.7,
        ip_adapter_embeds_scaling="K+mean(V) w/ C penalty",
        depth_controlnet="controlnet-depth-sdxl-1.0-mid.safetensors",
        depth_strength=0.75,
        depth_start_percent=0.0,
        depth_end_percent=1.0,
        pose_image_name="pose.png",
        pose_controlnet="control-lora-openposeXL2-rank256.safetensors",
        pose_strength=0.9,
        pose_start_percent=0.0,
        pose_end_percent=1.0,
        steps=20,
        cfg=5.0,
        denoise=0.5,
        seed=909071,
        sampler_name="dpmpp_2m_sde",
        scheduler="karras",
    )

    pose_image_id, pose_image = _find_node_by_input(workflow, "LoadImage", "image", "pose.png")
    pose_loader_id, pose_loader = _find_node_by_input(
        workflow,
        "ControlNetLoader",
        "control_net_name",
        "control-lora-openposeXL2-rank256.safetensors",
    )
    pose_apply_id, pose_apply = _find_nodes(workflow, "ControlNetApplyAdvanced")[-1]
    actor_inpaint_id, actor_inpaint = _find_nodes(workflow, "InpaintModelConditioning")[-1]
    ksampler_ids = [node_id for node_id, _ in _find_nodes(workflow, "KSampler")]
    actor_ksampler = workflow[ksampler_ids[-1]]

    assert pose_image["inputs"]["image"] == "pose.png"
    assert pose_loader["inputs"]["control_net_name"] == "control-lora-openposeXL2-rank256.safetensors"
    assert pose_apply["inputs"]["control_net"] == [pose_loader_id, 0]
    assert pose_apply["inputs"]["image"] == [pose_image_id, 0]
    assert pose_apply["inputs"]["strength"] == 0.9
    assert actor_inpaint["inputs"]["positive"] == [pose_apply_id, 0]
    assert actor_inpaint["inputs"]["negative"] == [pose_apply_id, 1]
    assert actor_ksampler["inputs"]["positive"] == [actor_inpaint_id, 0]
