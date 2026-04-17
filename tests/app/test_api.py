import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from keyframe_studio.app.api import create_app
from keyframe_studio.render.smpl_mesh import SMPLMesh
from keyframe_studio.workspace import create_sample_project


def test_health_and_validate_endpoints():
    client = TestClient(create_app())
    sample = create_sample_project()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    validate = client.post("/validate", json=sample.keyframe.model_dump(mode="json"))
    assert validate.status_code == 200
    data = validate.json()
    assert "score" in data
    assert data["score"] >= 0

    providers = client.get("/pose/providers")
    assert providers.status_code == 200
    assert "unipose" in providers.json()["providers"]


def test_pose_generate_endpoint_updates_pose_seed():
    client = TestClient(create_app())
    bundle = create_sample_project()
    response = client.post(
        "/pose/generate",
        json={
            "bundle": bundle.model_dump(mode="json"),
            "prompt": "角色挥手并抬起右手",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["actor_id"] == "actor_main"
    assert payload["provider"] == "unipose"
    assert payload["preset"] == "wave"
    assert payload["bundle"]["keyframe"]["actor"]["humanoid_pose"]["source"] == "model"
    assert payload["bundle"]["keyframe"]["actor"]["humanoid_pose"]["provider_name"] == "unipose"


def test_pose_refine_endpoint_uses_provider_architecture():
    client = TestClient(create_app())
    bundle = create_sample_project()
    response = client.post(
        "/pose/refine",
        json={
            "bundle": bundle.model_dump(mode="json"),
            "prompt": "让角色更像在伸手触碰前方",
            "provider": "unipose",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "unipose"
    assert payload["metadata"]["phase"] == "refine"


def test_render_endpoint_returns_mesh_previews(monkeypatch):
    client = TestClient(create_app())
    sample = create_sample_project()

    def fake_compute_mesh(_pose):
        return SMPLMesh(
            vertices=np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
            joints={"hips": (0.0, 0.96, 0.0), "head": (0.0, 1.8, 0.0)},
        )

    def fake_render_mesh_images(_mesh, *, width=1024, height=1024):
        image = Image.new("RGB", (width, height), (128, 128, 128))
        return {"front": image, "side": image, "top": image}

    monkeypatch.setattr("keyframe_studio.app.api.compute_smplh_mesh_from_pose_spec", fake_compute_mesh)
    monkeypatch.setattr("keyframe_studio.app.api.render_smpl_mesh_images", fake_render_mesh_images)

    response = client.post("/render", json=sample.keyframe.model_dump(mode="json"))
    assert response.status_code == 200
    payload = response.json()
    assert payload["preview_png_base64"]
    assert payload["actor_mask_png_base64"]
    assert payload["ground_mask_png_base64"]
    assert payload["background_mask_png_base64"]
    assert payload["mesh_front_png_base64"]
    assert payload["mesh_side_png_base64"]
    assert payload["mesh_top_png_base64"]
    assert payload["mesh_vertices"] == [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.0]]
    assert payload["mesh_faces"] == [[0, 1, 2]]
    assert payload["mesh_error"] is None


def test_vlm_config_endpoint(monkeypatch):
    from keyframe_studio.app.vlm_chat import ResolvedVLMConfig

    client = TestClient(create_app())
    monkeypatch.setattr(
        "keyframe_studio.app.api.resolve_vlm_config",
        lambda: ResolvedVLMConfig(
            config_path="configs/runtime/vlm_chat.yaml",
            source_section="vlm",
            backend="openai",
            model="grok-4-1-fast-reasoning",
            temperature=0.0,
            max_retries=3,
            base_url="https://example.test/v1",
            api_key="sk-test",
        ),
    )

    response = client.get("/vlm/config")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "grok-4-1-fast-reasoning"
    assert payload["api_key_configured"] is True


def test_comfy_status_endpoint(monkeypatch):
    from keyframe_studio.comfy.config import ResolvedComfyUIConfig

    client = TestClient(create_app())

    monkeypatch.setattr(
        "keyframe_studio.app.api.resolve_comfyui_config",
        lambda: ResolvedComfyUIConfig(
            config_path="configs/runtime/comfyui.yaml",
            base_url="http://127.0.0.1:8188",
            root_dir="/tmp/ComfyUI",
            conda_env="comfyui",
            checkpoint_default="Illustrious-XL-v1.1.safetensors",
            lora_default="Blue_archive_style.safetensors",
            lora_trigger_words_default="Blue archive style",
            lora_strength_model_default=0.8,
            lora_strength_clip_default=1.0,
            style_lora_enabled_default=True,
            style_lora_default="Blue_archive_style.safetensors",
            style_lora_trigger_words_default="Blue archive style",
            style_lora_strength_model_default=0.8,
            style_lora_strength_clip_default=1.0,
            ip_adapter_enabled_default=False,
            ip_adapter_preset_default="PLUS (high strength)",
            ip_adapter_weight_default=0.7,
            ip_adapter_weight_type_default="ease out",
            ip_adapter_start_at_default=0.0,
            ip_adapter_end_at_default=0.7,
            ip_adapter_embeds_scaling_default="K+mean(V) w/ C penalty",
            negative_prompt_default="low quality",
            steps_default=28,
            cfg_default=5.5,
            denoise_default=0.5,
            sampler_name="dpmpp_2m_sde",
            scheduler="karras",
            base_prompt_default="1girl, anime key visual",
            background_prompt_default="clear blue sky",
            ground_prompt_default="green grass",
            depth_controlnet_default="controlnet-depth-sdxl-1.0-mid.safetensors",
            depth_strength_default=0.75,
            depth_start_percent_default=0.0,
            depth_end_percent_default=1.0,
            pose_controlnet_default="control-lora-openposeXL2-rank256.safetensors",
            pose_strength_default=0.9,
            pose_start_percent_default=0.0,
            pose_end_percent_default=1.0,
        ),
    )
    monkeypatch.setattr(
        "keyframe_studio.app.api.list_available_checkpoints", lambda _root: ["Illustrious-XL-v1.1.safetensors"]
    )
    monkeypatch.setattr(
        "keyframe_studio.app.api.list_available_loras", lambda _root: ["Blue_archive_style.safetensors"]
    )
    monkeypatch.setattr("keyframe_studio.app.api.ping_comfyui", lambda _url: True)

    response = client.get("/comfy/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["online"] is True
    assert payload["available_checkpoints"] == ["Illustrious-XL-v1.1.safetensors"]
    assert payload["available_loras"] == ["Blue_archive_style.safetensors"]
    assert payload["lora_default"] == "Blue_archive_style.safetensors"


def test_comfy_render_preview_endpoint(monkeypatch):
    client = TestClient(create_app())

    monkeypatch.setattr(
        "keyframe_studio.app.api.render_img2img_preview",
        lambda **kwargs: {
            "prompt_id": "prompt-1",
            "image_png_base64": "ZmFrZQ==",
            "image_ref": {"filename": "preview.png", "subfolder": "", "type": "output"},
            "prompt": kwargs["prompt"],
            "checkpoint": kwargs["checkpoint"] or "Illustrious-XL-v1.1.safetensors",
            "lora_name": kwargs["lora_name"] or "Blue_archive_style.safetensors",
            "lora_trigger_words": kwargs["lora_trigger_words"] or "Blue archive style",
            "lora_strength_model": kwargs["lora_strength_model"] if kwargs["lora_strength_model"] is not None else 0.8,
            "lora_strength_clip": kwargs["lora_strength_clip"] if kwargs["lora_strength_clip"] is not None else 1.0,
            "negative_prompt": kwargs["negative_prompt"] or "low quality",
            "background_prompt": kwargs["background_prompt"] or "clear blue sky",
            "ground_prompt": kwargs["ground_prompt"] or "green grass",
            "depth_controlnet": kwargs["depth_controlnet"] or "controlnet-depth-sdxl-1.0-mid.safetensors",
            "depth_strength": kwargs["depth_strength"] if kwargs["depth_strength"] is not None else 0.75,
            "pose_controlnet": kwargs["pose_controlnet"] or "control-lora-openposeXL2-rank256.safetensors",
            "pose_strength": kwargs["pose_strength"] if kwargs["pose_strength"] is not None else 0.9,
            "pose_start_percent": kwargs["pose_start_percent"] if kwargs["pose_start_percent"] is not None else 0.0,
            "pose_end_percent": kwargs["pose_end_percent"] if kwargs["pose_end_percent"] is not None else 1.0,
            "steps": kwargs["steps"] or 28,
            "cfg": kwargs["cfg"] or 5.5,
            "denoise": kwargs["denoise"] if kwargs["denoise"] is not None else 0.5,
            "environment_denoise": 0.28,
            "ground_denoise": 0.4,
            "actor_free_init_applied": True,
            "prompt_ids": {"environment": "prompt-env", "actor": "prompt-1"},
            "actor_render_strategy": "instance_crop",
            "actor_crop_applied": True,
            "actor_mask_ratio": 0.0176,
            "actor_crop_box": [240, 320, 432, 720],
        },
    )

    response = client.post(
        "/comfy/render-preview",
        json={
            "prompt": "heroic pose, cinematic lighting",
            "reference_image_base64": "data:image/png;base64,ZmFrZQ==",
            "init_image_base64": "data:image/png;base64,ZmFrZQ==",
            "pose_image_base64": "data:image/png;base64,ZmFrZQ==",
            "actor_mask_base64": "data:image/png;base64,ZmFrZQ==",
            "ground_mask_base64": "data:image/png;base64,ZmFrZQ==",
            "background_mask_base64": "data:image/png;base64,ZmFrZQ==",
            "depth_image_base64": "data:image/png;base64,ZmFrZQ==",
            "checkpoint": "Illustrious-XL-v1.1.safetensors",
            "lora_name": "Blue_archive_style.safetensors",
            "lora_trigger_words": "Blue archive style",
            "lora_strength_model": 0.8,
            "lora_strength_clip": 1.0,
            "negative_prompt": "low quality",
            "background_prompt": "clear blue sky",
            "ground_prompt": "green grass field",
            "depth_controlnet": "controlnet-depth-sdxl-1.0-mid.safetensors",
            "depth_strength": 0.75,
            "pose_controlnet": "control-lora-openposeXL2-rank256.safetensors",
            "pose_strength": 0.9,
            "pose_start_percent": 0.0,
            "pose_end_percent": 1.0,
            "steps": 28,
            "cfg": 5.5,
            "denoise": 0.5,
            "seed": 1234,
            "save_debug_intermediates": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["prompt_id"] == "prompt-1"
    assert payload["image_png_base64"] == "ZmFrZQ=="
    assert payload["checkpoint"] == "Illustrious-XL-v1.1.safetensors"
    assert payload["lora_name"] == "Blue_archive_style.safetensors"
    assert payload["lora_trigger_words"] == "Blue archive style"
    assert payload["background_prompt"] == "clear blue sky"
    assert payload["ground_prompt"] == "green grass field"
    assert payload["depth_controlnet"] == "controlnet-depth-sdxl-1.0-mid.safetensors"
    assert payload["pose_controlnet"] == "control-lora-openposeXL2-rank256.safetensors"
    assert payload["pose_strength"] == 0.9
    assert payload["pose_image_supplied"] is True
    assert payload["actor_free_init_applied"] is True
    assert payload["environment_denoise"] == 0.28
    assert payload["ground_denoise"] == 0.4
    assert payload["prompt_ids"] == {"environment": "prompt-env", "actor": "prompt-1"}
    assert payload["actor_render_strategy"] == "instance_crop"
    assert payload["actor_crop_applied"] is True
    assert payload["actor_crop_box"] == [240, 320, 432, 720]
    assert payload["debug_images"] == {}


def test_vlm_chat_endpoint(monkeypatch):
    from keyframe_studio.app.vlm_chat import ResolvedVLMConfig, VLMChatMessage, VLMToolTrace

    client = TestClient(create_app())
    bundle = create_sample_project()

    def fake_run(messages, request_bundle):
        assert messages[-1].content == "test question"
        assert request_bundle.keyframe.actor.actor_id == "actor_main"
        return (
            VLMChatMessage(role="assistant", content="test reply"),
            ResolvedVLMConfig(
                config_path="configs/runtime/vlm_chat.yaml",
                source_section="vlm",
                backend="openai",
                model="grok-4-1-fast-reasoning",
                temperature=0.0,
                max_retries=3,
                base_url="https://example.test/v1",
                api_key="sk-test",
            ),
            request_bundle,
            [VLMToolTrace(tool_name="list_entities", arguments={}, output={"entities": []})],
        )

    monkeypatch.setattr("keyframe_studio.app.api.run_vlm_chat", fake_run)

    response = client.post(
        "/vlm/chat",
        json={
            "bundle": bundle.model_dump(mode="json"),
            "messages": [{"role": "user", "content": "test question"}],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["message"]["content"] == "test reply"
    assert payload["config"]["backend"] == "openai"
    assert payload["bundle"]["keyframe"]["actor"]["actor_id"] == "actor_main"
    assert payload["tool_trace"][0]["tool_name"] == "list_entities"


def test_agent_tools_endpoints(monkeypatch):
    client = TestClient(create_app())
    sample = create_sample_project()

    tools = client.get("/agent/tools")
    assert tools.status_code == 200
    assert any(tool["name"] == "capture_camera_image" for tool in tools.json())

    call = client.post(
        "/agent/tools/call",
        json={
            "bundle": sample.model_dump(mode="json"),
            "tool_name": "list_entities",
            "arguments": {},
        },
    )
    assert call.status_code == 200
    payload = call.json()
    assert payload["tool_name"] == "list_entities"
    assert any(item["type"] == "actor" for item in payload["output"]["entities"])


def test_agent_tool_pose_generate_endpoint(monkeypatch):
    client = TestClient(create_app())
    sample = create_sample_project()

    class Result:
        actor_id = "actor_main"
        provider = "unipose"
        preset = "wave"
        summary = "generated"
        matched_tokens = ["wave"]
        metadata = {"phase": "generate"}
        bundle = sample

    class Provider:
        def generate(self, bundle, prompt):
            assert prompt == "raise the right hand"
            return Result()

    monkeypatch.setattr("keyframe_studio.agent_tools.get_pose_provider", lambda _provider: Provider())

    call = client.post(
        "/agent/tools/call",
        json={
            "bundle": sample.model_dump(mode="json"),
            "tool_name": "unipose_generate_pose",
            "arguments": {"prompt": "raise the right hand"},
        },
    )
    assert call.status_code == 200
    payload = call.json()
    assert payload["output"]["preset"] == "wave"

def test_validate_endpoint_reports_pose_penetration(monkeypatch):
    client = TestClient(create_app())
    sample = create_sample_project()

    monkeypatch.setattr(
        "keyframe_studio.render.validator.build_penetration_report",
        lambda _actor: {
            "summary": {
                "collision_count": 2,
                "max_overlap": 0.12,
                "worst_pair": {"pair": ["left_lower_arm", "torso_upper"]},
            }
        },
    )

    response = client.post("/validate", json=sample.keyframe.model_dump(mode="json"))
    assert response.status_code == 200
    issues = response.json()["issues"]
    assert any(issue["id"] == "pose_self_penetration" for issue in issues)


def test_vlm_chat_stream_endpoint(monkeypatch):
    from keyframe_studio.app.vlm_chat import StreamEvent, StreamEventType

    client = TestClient(create_app())
    bundle = create_sample_project()

    def fake_stream(messages, request_bundle):
        assert messages[-1].content == "test question"
        assert request_bundle.keyframe.actor.actor_id == "actor_main"
        yield StreamEvent(StreamEventType.TEXT_DELTA, {"text": "hello"})
        yield StreamEvent(StreamEventType.DONE, {"content": "hello", "bundle": request_bundle.model_dump(mode="json")})

    monkeypatch.setattr("keyframe_studio.app.api.run_vlm_chat_stream", fake_stream)

    with client.stream(
        "POST",
        "/vlm/chat/stream",
        json={
            "bundle": bundle.model_dump(mode="json"),
            "messages": [{"role": "user", "content": "test question"}],
        },
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    assert "event: text_delta" in body
    assert '\"text\": \"hello\"' in body
    assert "event: done" in body
