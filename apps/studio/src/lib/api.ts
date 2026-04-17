import type {
  ComfyRenderResponse,
  ComfyStatus,
  KeyframeSpec,
  PoseGenerateResponse,
  PoseProviderRegistry,
  ProjectBundle,
  RenderResponse,
  StreamEvent,
  VLMChatMessage,
  VLMConfig,
} from '../types'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
    ...init,
  })
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    const suffix = detail ? ` - ${detail}` : ''
    throw new Error(`API request failed: ${response.status} ${response.statusText}${suffix}`)
  }
  return response.json() as Promise<T>
}

export function getApiBaseUrl(): string {
  return API_BASE_URL
}

export function fetchPoseProviders(): Promise<PoseProviderRegistry> {
  return fetchJson<PoseProviderRegistry>('/pose/providers')
}

export function fetchVlmConfig(): Promise<VLMConfig> {
  return fetchJson<VLMConfig>('/vlm/config')
}

export function fetchSampleProject(): Promise<ProjectBundle> {
  return fetchJson<ProjectBundle>('/sample-project')
}

export function fetchComfyStatus(): Promise<ComfyStatus> {
  return fetchJson<ComfyStatus>('/comfy/status')
}

export function renderComfyPreview(payload: {
  prompt: string
  reference_image_base64: string
  init_image_base64?: string
  pose_image_base64?: string
  actor_mask_base64: string
  ground_mask_base64: string
  background_mask_base64: string
  depth_image_base64: string
  checkpoint?: string | null
  lora_name?: string | null
  lora_trigger_words?: string
  lora_strength_model?: number
  lora_strength_clip?: number
  negative_prompt?: string
  background_prompt?: string
  ground_prompt?: string
  depth_controlnet?: string | null
  depth_strength?: number
  depth_start_percent?: number
  depth_end_percent?: number
  pose_controlnet?: string | null
  pose_strength?: number
  pose_start_percent?: number
  pose_end_percent?: number
  steps?: number
  cfg?: number
  denoise?: number
  seed?: number | null
  save_debug_intermediates?: boolean
}): Promise<ComfyRenderResponse> {
  return fetchJson<ComfyRenderResponse>('/comfy/render-preview', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function renderKeyframe(keyframe: KeyframeSpec): Promise<RenderResponse> {
  return fetchJson<RenderResponse>('/render', {
    method: 'POST',
    body: JSON.stringify(keyframe),
  })
}

export function generatePose(
  bundle: ProjectBundle,
  prompt: string,
  provider: string,
  actorId: string,
  mode: 'generate' | 'refine' = 'generate',
): Promise<PoseGenerateResponse> {
  return fetchJson<PoseGenerateResponse>(`/pose/${mode}`, {
    method: 'POST',
    body: JSON.stringify({ bundle, prompt, provider }),
  })
}

/**
 * Stream VLM chat responses with real-time tool call updates.
 *
 * @param bundle - Current project bundle
 * @param messages - Chat messages to send
 * @param onEvent - Callback for each stream event
 * @returns Promise that resolves when streaming is complete
 */
export async function streamVlmChat(
  bundle: ProjectBundle,
  messages: VLMChatMessage[],
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/vlm/chat/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ bundle, messages }),
    signal,
  })

  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    const suffix = detail ? ` - ${detail}` : ''
    throw new Error(`Stream request failed: ${response.status} ${response.statusText}${suffix}`)
  }

  const reader = response.body?.getReader()
  if (!reader) {
    throw new Error('Response body is not readable')
  }

  const decoder = new TextDecoder()
  let buffer = ''

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })

      // Parse SSE events from buffer
      const events = buffer.split('\n\n')
      buffer = events.pop() || '' // Keep incomplete event in buffer

      for (const eventStr of events) {
        if (!eventStr.trim()) continue

        // Parse SSE format: "event: <type>\ndata: <json>"
        const lines = eventStr.split('\n')
        let eventType: string | null = null
        let dataStr: string | null = null

        for (const line of lines) {
          if (line.startsWith('event: ')) {
            eventType = line.slice(7).trim()
          } else if (line.startsWith('data: ')) {
            dataStr = line.slice(6)
          }
        }

        if (eventType && dataStr) {
          try {
            const data = JSON.parse(dataStr) as Record<string, unknown>
            onEvent({
              event_type: eventType as StreamEvent['event_type'],
              data,
            })
          } catch {
            console.warn('Failed to parse SSE data:', dataStr)
          }
        }
      }
    }
  } finally {
    reader.releaseLock()
  }
}
