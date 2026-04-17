from __future__ import annotations

import base64
import io
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..agent_tools import execute_agent_tool, list_agent_tools
from ..comfy.client import (
    ComfyUIError,
    list_available_checkpoints,
    list_available_loras,
    ping_comfyui,
    render_img2img_preview,
    resolve_comfyui_config,
)
from ..models import KeyframeSpec, ProjectBundle, ValidationReport
from ..pose_providers import DEFAULT_POSE_PROVIDER, get_pose_provider, list_pose_providers
from ..render.proxy import ProxyRenderer
from ..render.smpl_mesh import (
    SMPLMeshUnavailable,
    compute_smplh_mesh_from_pose_spec,
    render_smpl_mesh_images,
)
from ..render.validator import KeyframeValidator
from .vlm_chat import (
    ResolvedVLMConfig,
    VLMChatMessage,
    resolve_vlm_config,
    run_vlm_chat,
    run_vlm_chat_stream,
)
from ..workspace import create_sample_project


class PoseGenerateRequest(BaseModel):
    bundle: ProjectBundle
    prompt: str
    provider: str | None = None


class PoseGenerateResponse(BaseModel):
    bundle: ProjectBundle
    actor_id: str
    provider: str
    preset: str
    matched_tokens: list[str]
    summary: str
    metadata: dict[str, Any]


class RenderResponse(BaseModel):
    preview_png_base64: str
    pose_png_base64: str
    layout_png_base64: str
    depth_png_base64: str
    actor_mask_png_base64: str | None = None
    ground_mask_png_base64: str | None = None
    background_mask_png_base64: str | None = None
    mesh_front_png_base64: str | None = None
    mesh_side_png_base64: str | None = None
    mesh_top_png_base64: str | None = None
    mesh_vertices: list[list[float]] | None = None
    mesh_faces: list[list[int]] | None = None
    mesh_joint_positions: dict[str, list[float]] | None = None
    mesh_error: str | None = None


class VLMConfigResponse(BaseModel):
    config_path: str
    source_section: str
    backend: str
    model: str
    temperature: float
    max_retries: int
    base_url: str | None = None
    api_key_configured: bool


class VLMChatMessagePayload(BaseModel):
    role: str
    content: str


class VLMChatRequest(BaseModel):
    bundle: ProjectBundle
    messages: list[VLMChatMessagePayload]


class VLMChatResponse(BaseModel):
    message: VLMChatMessagePayload
    config: VLMConfigResponse
    bundle: ProjectBundle
    tool_trace: list[dict[str, Any]]


class AgentToolSpecResponse(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class AgentToolCallRequest(BaseModel):
    bundle: ProjectBundle
    tool_name: str
    arguments: dict[str, Any] = {}


class AgentToolCallResponse(BaseModel):
    tool_name: str
    bundle: ProjectBundle
    output: dict[str, Any]


class ComfyStatusResponse(BaseModel):
    config_path: str
    base_url: str
    root_dir: str
    conda_env: str | None = None
    checkpoint_default: str | None = None
    lora_default: str | None = None
    lora_trigger_words_default: str
    lora_strength_model_default: float
    lora_strength_clip_default: float
    style_lora_enabled_default: bool
    style_lora_default: str | None = None
    style_lora_trigger_words_default: str
    style_lora_strength_model_default: float
    style_lora_strength_clip_default: float
    ip_adapter_enabled_default: bool
    ip_adapter_preset_default: str
    ip_adapter_weight_default: float
    ip_adapter_weight_type_default: str
    ip_adapter_start_at_default: float
    ip_adapter_end_at_default: float
    ip_adapter_embeds_scaling_default: str
    negative_prompt_default: str
    steps_default: int
    cfg_default: float
    denoise_default: float
    sampler_name: str
    scheduler: str
    base_prompt_default: str
    background_prompt_default: str
    ground_prompt_default: str
    depth_controlnet_default: str | None = None
    depth_strength_default: float
    depth_start_percent_default: float
    depth_end_percent_default: float
    pose_controlnet_default: str | None = None
    pose_strength_default: float
    pose_start_percent_default: float
    pose_end_percent_default: float
    available_checkpoints: list[str]
    available_loras: list[str]
    online: bool


class ComfyRenderRequest(BaseModel):
    prompt: str
    workflow_name: str | None = None
    reference_image_base64: str
    style_reference_image_base64: str | None = None
    init_image_base64: str | None = None
    pose_image_base64: str | None = None
    actor_mask_base64: str
    ground_mask_base64: str
    background_mask_base64: str
    depth_image_base64: str
    checkpoint: str | None = None
    lora_name: str | None = None
    lora_trigger_words: str | None = None
    lora_strength_model: float | None = None
    lora_strength_clip: float | None = None
    style_lora_enabled: bool | None = None
    style_lora_name: str | None = None
    style_lora_trigger_words: str | None = None
    style_lora_strength_model: float | None = None
    style_lora_strength_clip: float | None = None
    negative_prompt: str | None = None
    background_prompt: str | None = None
    ground_prompt: str | None = None
    depth_controlnet: str | None = None
    depth_strength: float | None = None
    depth_start_percent: float | None = None
    depth_end_percent: float | None = None
    pose_controlnet: str | None = None
    pose_strength: float | None = None
    pose_start_percent: float | None = None
    pose_end_percent: float | None = None
    steps: int | None = None
    cfg: float | None = None
    denoise: float | None = None
    seed: int | None = None
    save_debug_intermediates: bool = False


class ComfyRenderResponse(BaseModel):
    prompt_id: str
    image_png_base64: str
    image_ref: dict[str, str]
    workflow_name: str | None = None
    prompt_ids: dict[str, str] = Field(default_factory=dict)
    prompt: str
    checkpoint: str | None = None
    lora_name: str | None = None
    lora_trigger_words: str
    style_lora_name: str | None = None
    style_lora_trigger_words: str = ""
    lora_strength_model: float
    lora_strength_clip: float
    ip_adapter_enabled: bool = False
    ip_adapter_preset: str | None = None
    ip_adapter_weight: float = 0.0
    ip_adapter_weight_type: str = ""
    ip_adapter_start_at: float = 0.0
    ip_adapter_end_at: float = 0.0
    negative_prompt: str
    background_prompt: str
    ground_prompt: str
    depth_controlnet: str
    depth_strength: float
    pose_controlnet: str | None = None
    pose_strength: float = 0.0
    pose_start_percent: float = 0.0
    pose_end_percent: float = 0.0
    steps: int
    cfg: float
    denoise: float
    pass2_steps: int = 0
    pass2_cfg: float = 0.0
    pass2_denoise: float = 0.0
    environment_denoise: float = 0.0
    ground_denoise: float = 0.0
    pose_image_supplied: bool = False
    actor_free_init_applied: bool = False
    actor_render_strategy: str = "environment_only"
    actor_crop_applied: bool = False
    actor_mask_ratio: float = 0.0
    actor_crop_box: list[int] | None = None
    workflow_prompts: dict[str, str] = Field(default_factory=dict)
    external_workflow_meta: dict[str, Any] = Field(default_factory=dict)
    debug_images: dict[str, str] = Field(default_factory=dict)


def _public_vlm_config(config: ResolvedVLMConfig) -> VLMConfigResponse:
    return VLMConfigResponse(**config.public_dict())


renderer = ProxyRenderer()
validator = KeyframeValidator()


def create_app() -> FastAPI:
    app = FastAPI(title="Keyframe Studio API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/sample-project", response_model=ProjectBundle)
    def sample_project() -> ProjectBundle:
        return create_sample_project()

    @app.get("/pose/providers")
    def pose_providers() -> dict[str, object]:
        return {
            "default": DEFAULT_POSE_PROVIDER,
            "providers": list_pose_providers(),
        }

    @app.get("/vlm/config", response_model=VLMConfigResponse)
    def vlm_config() -> VLMConfigResponse:
        try:
            config = resolve_vlm_config()
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=500, detail=str(error)) from error
        return _public_vlm_config(config)

    @app.post("/vlm/chat", response_model=VLMChatResponse)
    def vlm_chat(request: VLMChatRequest) -> VLMChatResponse:
        try:
            reply, config, next_bundle, tool_trace = run_vlm_chat(
                [VLMChatMessage(role=message.role, content=message.content) for message in request.messages],
                request.bundle,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return VLMChatResponse(
            message=VLMChatMessagePayload(role=reply.role, content=reply.content),
            config=_public_vlm_config(config),
            bundle=next_bundle,
            tool_trace=[
                {
                    "tool_name": item.tool_name,
                    "arguments": item.arguments,
                    "output": item.output,
                }
                for item in tool_trace
            ],
        )

    @app.post("/vlm/chat/stream")
    def vlm_chat_stream(request: VLMChatRequest) -> StreamingResponse:
        """Stream VLM chat responses with real-time tool call updates.

        Yields Server-Sent Events with the following event types:
        - text_delta: incremental text content {"text": "..."}
        - tool_call_start: tool call begins {"index": 0, "tool_name": "...", "tool_call_id": "..."}
        - tool_call_args: streaming argument chunks {"index": 0, "args_delta": "..."}
        - tool_call_end: tool call complete {"index": 0, "tool_name": "...", "arguments": "..."}
        - tool_result: tool execution result {"index": 0, "tool_name": "...", "output": {...}}
        - bundle_update: updated bundle state {"bundle": {...}}
        - done: final message complete {"content": "...", "bundle": {...}}
        - error: error occurred {"message": "..."}
        """
        messages = [VLMChatMessage(role=message.role, content=message.content) for message in request.messages]

        def event_generator():
            for event in run_vlm_chat_stream(messages, request.bundle):
                yield event.to_sse()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/agent/tools", response_model=list[AgentToolSpecResponse])
    def agent_tools() -> list[AgentToolSpecResponse]:
        return [AgentToolSpecResponse(**tool) for tool in list_agent_tools()]

    @app.post("/agent/tools/call", response_model=AgentToolCallResponse)
    def agent_tool_call(request: AgentToolCallRequest) -> AgentToolCallResponse:
        try:
            next_bundle, output = execute_agent_tool(request.tool_name, request.bundle, request.arguments)
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return AgentToolCallResponse(
            tool_name=request.tool_name,
            bundle=next_bundle,
            output=output,
        )

    @app.get("/comfy/status", response_model=ComfyStatusResponse)
    def comfy_status() -> ComfyStatusResponse:
        try:
            config = resolve_comfyui_config()
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=500, detail=str(error)) from error
        return ComfyStatusResponse(
            **config.public_dict(),
            available_checkpoints=list_available_checkpoints(config.root_dir),
            available_loras=list_available_loras(config.root_dir),
            online=ping_comfyui(config.base_url),
        )

    @app.post("/comfy/render-preview", response_model=ComfyRenderResponse)
    def comfy_render_preview(request: ComfyRenderRequest) -> ComfyRenderResponse:
        try:
            result = render_img2img_preview(
                prompt=request.prompt,
                reference_image_base64=request.reference_image_base64,
                style_reference_image_base64=request.style_reference_image_base64,
                init_image_base64=request.init_image_base64,
                actor_mask_base64=request.actor_mask_base64,
                ground_mask_base64=request.ground_mask_base64,
                background_mask_base64=request.background_mask_base64,
                depth_image_base64=request.depth_image_base64,
                checkpoint=request.checkpoint,
                lora_name=request.lora_name,
                lora_trigger_words=request.lora_trigger_words,
                lora_strength_model=request.lora_strength_model,
                lora_strength_clip=request.lora_strength_clip,
                style_lora_enabled=request.style_lora_enabled,
                style_lora_name=request.style_lora_name,
                style_lora_trigger_words=request.style_lora_trigger_words,
                style_lora_strength_model=request.style_lora_strength_model,
                style_lora_strength_clip=request.style_lora_strength_clip,
                negative_prompt=request.negative_prompt,
                background_prompt=request.background_prompt,
                ground_prompt=request.ground_prompt,
                depth_controlnet=request.depth_controlnet,
                depth_strength=request.depth_strength,
                depth_start_percent=request.depth_start_percent,
                depth_end_percent=request.depth_end_percent,
                pose_image_base64=request.pose_image_base64,
                pose_controlnet=request.pose_controlnet,
                pose_strength=request.pose_strength,
                pose_start_percent=request.pose_start_percent,
                pose_end_percent=request.pose_end_percent,
                steps=request.steps,
                cfg=request.cfg,
                denoise=request.denoise,
                seed=request.seed,
                workflow_name=request.workflow_name,
                save_debug_intermediates=request.save_debug_intermediates,
            )
        except (FileNotFoundError, ValueError, ComfyUIError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return ComfyRenderResponse(
            **result,
            pose_image_supplied=bool(request.pose_image_base64),
        )

    @app.post("/validate", response_model=ValidationReport)
    def validate(spec: KeyframeSpec) -> ValidationReport:
        return validator.validate(spec)

    @app.post("/pose/generate", response_model=PoseGenerateResponse)
    def generate_pose(request: PoseGenerateRequest) -> PoseGenerateResponse:
        try:
            provider = get_pose_provider(request.provider)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        result = provider.generate(request.bundle, request.prompt)
        return PoseGenerateResponse(
            bundle=result.bundle,
            actor_id=result.actor_id,
            provider=result.provider,
            preset=result.preset,
            matched_tokens=result.matched_tokens,
            summary=result.summary,
            metadata=result.metadata,
        )

    @app.post("/pose/refine", response_model=PoseGenerateResponse)
    def refine_pose(request: PoseGenerateRequest) -> PoseGenerateResponse:
        try:
            provider = get_pose_provider(request.provider)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        result = provider.refine(request.bundle, request.prompt)
        return PoseGenerateResponse(
            bundle=result.bundle,
            actor_id=result.actor_id,
            provider=result.provider,
            preset=result.preset,
            matched_tokens=result.matched_tokens,
            summary=result.summary,
            metadata=result.metadata,
        )

    @app.post("/render", response_model=RenderResponse)
    def render(spec: KeyframeSpec) -> RenderResponse:
        artifacts = renderer.render(spec)
        payload = {}
        for name, image in {
            "preview": artifacts.preview,
            "pose": artifacts.pose,
            "layout": artifacts.layout,
            "depth": artifacts.depth,
            "actor_mask": artifacts.actor_mask,
            "ground_mask": artifacts.ground_mask,
            "background_mask": artifacts.background_mask,
        }.items():
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            payload[name] = base64.b64encode(buffer.getvalue()).decode("ascii")

        mesh_front_png: str | None = None
        mesh_side_png: str | None = None
        mesh_top_png: str | None = None
        mesh_vertices: list[list[float]] | None = None
        mesh_faces: list[list[int]] | None = None
        mesh_joint_positions: dict[str, list[float]] | None = None
        mesh_error: str | None = None
        actor = spec.actor
        try:
            mesh = compute_smplh_mesh_from_pose_spec(actor.humanoid_pose)
            mesh_images = render_smpl_mesh_images(mesh)
            for key, image in mesh_images.items():
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                if key == "front":
                    mesh_front_png = base64.b64encode(buffer.getvalue()).decode("ascii")
                elif key == "side":
                    mesh_side_png = base64.b64encode(buffer.getvalue()).decode("ascii")
                elif key == "top":
                    mesh_top_png = base64.b64encode(buffer.getvalue()).decode("ascii")
            mesh_vertices = [
                [round(float(value), 6) for value in vertex]
                for vertex in mesh.vertices.tolist()
            ]
            mesh_faces = [
                [int(index) for index in face]
                for face in mesh.faces.tolist()
            ]
            mesh_joint_positions = (
                {name: [float(value) for value in position] for name, position in mesh.joints.items()}
                if mesh.joints
                else None
            )
        except (SMPLMeshUnavailable, FileNotFoundError, ImportError, ValueError) as error:
            mesh_error = str(error)

        return RenderResponse(
            preview_png_base64=payload["preview"],
            pose_png_base64=payload["pose"],
            layout_png_base64=payload["layout"],
            depth_png_base64=payload["depth"],
            actor_mask_png_base64=payload["actor_mask"],
            ground_mask_png_base64=payload["ground_mask"],
            background_mask_png_base64=payload["background_mask"],
            mesh_front_png_base64=mesh_front_png,
            mesh_side_png_base64=mesh_side_png,
            mesh_top_png_base64=mesh_top_png,
            mesh_vertices=mesh_vertices,
            mesh_faces=mesh_faces,
            mesh_joint_positions=mesh_joint_positions,
            mesh_error=mesh_error,
        )

    return app


app = create_app()
