export type Vec2 = [number, number]
export type Vec3 = [number, number, number]

export interface CreativeIntent {
  narrative_goal: string
  emotional_tone: string
  style_keywords: string[]
  user_notes: string[]
}

export interface SceneActor {
  id: string
  role: string
  proxy_type: 'rigged_humanoid'
  rig_profile: 'humanoid_v1' | 'vrm_humanoid'
  asset_format: 'vrm' | 'glb' | 'gltf' | null
  asset_uri: string | null
}

export interface SceneSpec {
  id: string
  template: string
  environment: {
    location_type: 'indoor' | 'outdoor'
    time_of_day: 'day' | 'dusk' | 'night'
  }
  actor: SceneActor
}

export interface ShotSpec {
  shot_type: 'wide' | 'medium' | 'closeup'
  camera_angle: 'eye_level' | 'low_angle' | 'high_angle'
}

export interface CameraSpec {
  position_3d: Vec3
  look_at_3d: Vec3
  focal_length: number
}

export interface HumanoidPoseSpec {
  rig_type: 'humanoid_v1'
  source: 'preset' | 'manual' | 'model' | 'ik'
  provider_name: string | null
  preset: string
  root_normalized: boolean
  root_orientation_3d: Vec3
  joint_rotations: Record<string, Vec3>
  joint_positions_3d: Record<string, Vec3>
  ik_targets: Record<string, Vec3>
}

export interface ActorState {
  actor_id: string
  position_3d: Vec3
  rotation_3d: Vec3
  scale_3d: Vec3
  pose_id: string
  humanoid_pose: HumanoidPoseSpec
}

export interface LightingSpec {
  preset: string
  key_light_direction: string
}

export interface KeyframeSpec {
  id: string
  scene_id: string
  shot: ShotSpec
  camera: CameraSpec
  actor: ActorState
  lighting: LightingSpec
  focal_point_2d: Vec2
}

export interface ProjectBundle {
  intent: CreativeIntent
  scene: SceneSpec
  keyframe: KeyframeSpec
}

export interface PoseProviderRegistry {
  default: string
  providers: string[]
}

export interface VLMConfig {
  config_path: string
  source_section: string
  backend: string
  model: string
  temperature: number
  max_retries: number
  base_url: string | null
  api_key_configured: boolean
}

export interface ComfyStatus {
  config_path: string
  base_url: string
  root_dir: string
  conda_env: string | null
  checkpoint_default: string | null
  lora_default: string | null
  lora_trigger_words_default: string
  lora_strength_model_default: number
  lora_strength_clip_default: number
  style_lora_enabled_default: boolean
  style_lora_default: string | null
  style_lora_trigger_words_default: string
  style_lora_strength_model_default: number
  style_lora_strength_clip_default: number
  ip_adapter_enabled_default: boolean
  ip_adapter_preset_default: string
  ip_adapter_weight_default: number
  ip_adapter_weight_type_default: string
  ip_adapter_start_at_default: number
  ip_adapter_end_at_default: number
  ip_adapter_embeds_scaling_default: string
  negative_prompt_default: string
  steps_default: number
  cfg_default: number
  denoise_default: number
  sampler_name: string
  scheduler: string
  base_prompt_default: string
  background_prompt_default: string
  ground_prompt_default: string
  depth_controlnet_default: string | null
  depth_strength_default: number
  depth_start_percent_default: number
  depth_end_percent_default: number
  pose_controlnet_default: string | null
  pose_strength_default: number
  pose_start_percent_default: number
  pose_end_percent_default: number
  available_checkpoints: string[]
  available_loras: string[]
  online: boolean
}

export interface ComfyRenderResponse {
  prompt_id: string
  image_png_base64: string
  image_ref: Record<string, string>
  workflow_name?: string | null
  prompt_ids?: Record<string, string>
  prompt: string
  checkpoint: string | null
  lora_name: string | null
  lora_trigger_words: string
  style_lora_name?: string | null
  style_lora_trigger_words?: string
  lora_strength_model: number
  lora_strength_clip: number
  ip_adapter_enabled?: boolean
  ip_adapter_preset?: string | null
  ip_adapter_weight?: number
  ip_adapter_weight_type?: string
  ip_adapter_start_at?: number
  ip_adapter_end_at?: number
  negative_prompt: string
  background_prompt: string
  ground_prompt: string
  depth_controlnet: string
  depth_strength: number
  pose_controlnet?: string | null
  pose_strength?: number
  pose_start_percent?: number
  pose_end_percent?: number
  steps: number
  cfg: number
  denoise: number
  pass2_steps?: number
  pass2_cfg?: number
  pass2_denoise?: number
  environment_denoise?: number
  ground_denoise?: number
  pose_image_supplied?: boolean
  actor_free_init_applied?: boolean
  actor_render_strategy?: string
  actor_crop_applied?: boolean
  actor_mask_ratio?: number
  actor_crop_box?: number[] | null
  workflow_prompts?: Record<string, string>
  external_workflow_meta?: Record<string, unknown>
  debug_images?: Record<string, string>
}

export interface VLMChatMessage {
  role: 'system' | 'user' | 'assistant'
  content: string
}

export interface VLMChatResponse {
  message: VLMChatMessage
  config: VLMConfig
  bundle: ProjectBundle
  tool_trace: VLMToolTrace[]
}

export interface VLMToolTrace {
  tool_name: string
  arguments: Record<string, unknown>
  output: Record<string, unknown>
}

export interface PoseRuntimeMetadata {
  mode?: string
  phase?: string
  device?: string
  runtime_prompt?: string
  fallback_provider?: string
  root_normalized?: boolean
  [key: string]: unknown
}

export interface RenderResponse {
  preview_png_base64: string
  pose_png_base64: string
  layout_png_base64: string
  depth_png_base64: string
  actor_mask_png_base64?: string | null
  ground_mask_png_base64?: string | null
  background_mask_png_base64?: string | null
  mesh_front_png_base64?: string | null
  mesh_side_png_base64?: string | null
  mesh_top_png_base64?: string | null
  mesh_vertices?: Vec3[] | null
  mesh_faces?: [number, number, number][] | null
  mesh_joint_positions?: Record<string, Vec3> | null
  mesh_error?: string | null
}

export interface PoseGenerateResponse {
  bundle: ProjectBundle
  actor_id: string
  provider: string
  preset: string
  matched_tokens: string[]
  summary: string
  metadata: PoseRuntimeMetadata
}

export type Selection =
  | { kind: 'none' }
  | { kind: 'actor'; id: string }
  | { kind: 'bone'; actorId: string; boneId: string }
  | { kind: 'ik_target'; actorId: string; targetId: string }

// Streaming event types for VLM chat
export type StreamEventType =
  | 'text_delta'
  | 'tool_call_start'
  | 'tool_call_args'
  | 'tool_call_end'
  | 'tool_result'
  | 'bundle_update'
  | 'done'
  | 'error'

export interface StreamEvent {
  event_type: StreamEventType
  data: Record<string, unknown>
}

export interface StreamingToolCall {
  id: string
  name: string
  arguments: string
  index: number
}

export interface StreamingChatState {
  text: string
  toolCalls: Map<number, StreamingToolCall>
  bundle: ProjectBundle | null
  error: string | null
}
