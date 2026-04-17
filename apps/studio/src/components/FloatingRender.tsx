import { useCallback, useEffect, useMemo, useState } from 'react'

import { fetchComfyStatus, renderComfyPreview } from '../lib/api'
import type { ComfyRenderResponse, ComfyStatus, RenderResponse } from '../types'

interface FloatingRenderProps {
  captureCurrentFrame: (() => string | null) | null
  cameraReady: boolean
  renderResponse: RenderResponse | null
}

export function FloatingRender({ captureCurrentFrame, cameraReady, renderResponse }: FloatingRenderProps) {
  const [open, setOpen] = useState(false)
  const [status, setStatus] = useState<ComfyStatus | null>(null)
  const [loadingStatus, setLoadingStatus] = useState(false)
  const [loadingPreview, setLoadingPreview] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<ComfyRenderResponse | null>(null)
  const [prompt, setPrompt] = useState('')
  const [negativePrompt, setNegativePrompt] = useState('')
  const [backgroundPrompt, setBackgroundPrompt] = useState('')
  const [groundPrompt, setGroundPrompt] = useState('')
  const [depthControlnet, setDepthControlnet] = useState('')
  const [checkpoint, setCheckpoint] = useState('')
  const [loraName, setLoraName] = useState('')
  const [loraTriggerWords, setLoraTriggerWords] = useState('')
  const [loraStrengthModel, setLoraStrengthModel] = useState(0.8)
  const [loraStrengthClip, setLoraStrengthClip] = useState(1)
  const [steps, setSteps] = useState(20)
  const [cfg, setCfg] = useState(6.5)
  const [denoise, setDenoise] = useState(0.55)
  const [depthStrength, setDepthStrength] = useState(0.7)
  const [seed, setSeed] = useState('')
  const [referencePreview, setReferencePreview] = useState<string | null>(null)

  const loadStatus = useCallback(async () => {
    setLoadingStatus(true)
    setError(null)
    try {
      const nextStatus = await fetchComfyStatus()
      setStatus(nextStatus)
      setCheckpoint((current) => {
        if (current) return current
        return nextStatus.checkpoint_default ?? nextStatus.available_checkpoints[0] ?? ''
      })
      setNegativePrompt((current) => current || nextStatus.negative_prompt_default)
      setPrompt((current) => current || nextStatus.base_prompt_default)
      setBackgroundPrompt((current) => current || nextStatus.background_prompt_default)
      setGroundPrompt((current) => current || nextStatus.ground_prompt_default)
      setDepthControlnet((current) => current || nextStatus.depth_controlnet_default || '')
      setLoraName((current) => current || nextStatus.lora_default || '')
      setLoraTriggerWords((current) => current || nextStatus.lora_trigger_words_default)
      setLoraStrengthModel(nextStatus.lora_strength_model_default)
      setLoraStrengthClip(nextStatus.lora_strength_clip_default)
      setSteps(nextStatus.steps_default)
      setCfg(nextStatus.cfg_default)
      setDenoise(nextStatus.denoise_default)
      setDepthStrength(nextStatus.depth_strength_default)
    } catch (nextError) {
      setError(nextError instanceof Error ? nextError.message : 'Failed to load ComfyUI status.')
    } finally {
      setLoadingStatus(false)
    }
  }, [])

  useEffect(() => {
    if (!open) return
    void loadStatus()
  }, [loadStatus, open])

  const blockedReason = useMemo(() => {
    if (loadingStatus) return 'Waiting for ComfyUI status…'
    if (!status?.online) return 'ComfyUI is offline.'
    if (!cameraReady) return 'Scene camera is not ready yet.'
    if (!renderResponse?.actor_mask_png_base64 || !renderResponse.ground_mask_png_base64 || !renderResponse.background_mask_png_base64) {
      return 'Control passes are not ready yet.'
    }
    if (!renderResponse.depth_png_base64) return 'Depth pass is not ready yet.'
    if (!depthControlnet) return 'Depth ControlNet is not configured.'
    if (!checkpoint) return 'No checkpoint selected.'
    if (!prompt.trim()) return 'Enter a prompt first.'
    return null
  }, [cameraReady, checkpoint, depthControlnet, loadingStatus, prompt, renderResponse, status?.online])

  const canGenerate = useMemo(() => Boolean(captureCurrentFrame) && !blockedReason, [blockedReason, captureCurrentFrame])

  const handleGenerate = async () => {
    if (!canGenerate || !captureCurrentFrame) return
    const referenceImage = captureCurrentFrame()
    if (!referenceImage) {
      setError('Scene camera frame is not ready yet.')
      return
    }
    setLoadingPreview(true)
    setError(null)
    try {
      setReferencePreview(referenceImage)
      const nextResult = await renderComfyPreview({
        prompt: prompt.trim(),
        reference_image_base64: referenceImage,
        init_image_base64: referenceImage,
        pose_image_base64: `data:image/png;base64,${renderResponse?.pose_png_base64 ?? ''}`,
        actor_mask_base64: `data:image/png;base64,${renderResponse?.actor_mask_png_base64 ?? ''}`,
        ground_mask_base64: `data:image/png;base64,${renderResponse?.ground_mask_png_base64 ?? ''}`,
        background_mask_base64: `data:image/png;base64,${renderResponse?.background_mask_png_base64 ?? ''}`,
        depth_image_base64: `data:image/png;base64,${renderResponse?.depth_png_base64 ?? ''}`,
        checkpoint,
        lora_name: loraName || undefined,
        lora_trigger_words: loraTriggerWords.trim(),
        lora_strength_model: loraStrengthModel,
        lora_strength_clip: loraStrengthClip,
        negative_prompt: negativePrompt,
        background_prompt: backgroundPrompt.trim(),
        ground_prompt: groundPrompt.trim(),
        depth_controlnet: depthControlnet,
        depth_strength: depthStrength,
        steps,
        cfg,
        denoise,
        seed: seed.trim() ? Number(seed.trim()) : undefined,
        save_debug_intermediates: true,
      })
      setResult(nextResult)
    } catch (nextError) {
      setError(nextError instanceof Error ? nextError.message : 'ComfyUI render failed.')
    } finally {
      setLoadingPreview(false)
    }
  }

  return (
    <div className="floating-render-shell">
      {open ? (
        <div className="floating-render-panel">
          <div className="floating-render-header">
            <div>
              <h2>Comfy Render</h2>
              <p>Layered img2img preview from the current scene camera frame.</p>
            </div>
            <button type="button" className="floating-chat-close" onClick={() => setOpen(false)} aria-label="Close render panel">
              ×
            </button>
          </div>

          <div className="floating-render-body">
            <div className="floating-render-status">
              <span className={`render-status-pill ${status?.online ? 'online' : 'offline'}`}>
                {loadingStatus ? 'Checking…' : status?.online ? 'ComfyUI Online' : 'ComfyUI Offline'}
              </span>
              <span>{checkpoint || 'No checkpoint selected'}</span>
              <span>{loraName || 'No LoRA'}</span>
              <button type="button" className="render-status-action" onClick={() => void loadStatus()} disabled={loadingStatus}>
                {loadingStatus ? 'Refreshing…' : 'Refresh'}
              </button>
            </div>

            {blockedReason ? <div className="floating-render-hint">{blockedReason}</div> : null}

            <label className="floating-render-field">
              <span>Base Prompt</span>
              <textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder="Describe the rendered keyframe…" rows={4} />
            </label>

            <label className="floating-render-field">
              <span>Negative Prompt</span>
              <textarea value={negativePrompt} onChange={(event) => setNegativePrompt(event.target.value)} rows={3} />
            </label>

            <div className="floating-render-grid">
              <label className="floating-render-field">
                <span>Background Prompt</span>
                <textarea value={backgroundPrompt} onChange={(event) => setBackgroundPrompt(event.target.value)} rows={3} />
              </label>
              <label className="floating-render-field">
                <span>Ground Prompt</span>
                <textarea value={groundPrompt} onChange={(event) => setGroundPrompt(event.target.value)} rows={3} />
              </label>
            </div>

            <div className="floating-render-grid">
              <label className="floating-render-field">
                <span>Checkpoint</span>
                <select value={checkpoint} onChange={(event) => setCheckpoint(event.target.value)}>
                  {status?.available_checkpoints.map((item) => (
                    <option key={item} value={item}>
                      {item}
                    </option>
                  ))}
                </select>
              </label>

              <label className="floating-render-field">
                <span>LoRA</span>
                <select value={loraName} onChange={(event) => setLoraName(event.target.value)}>
                  <option value="">Disabled</option>
                  {status?.available_loras.map((item) => (
                    <option key={item} value={item}>
                      {item}
                    </option>
                  ))}
                </select>
              </label>

              <label className="floating-render-field">
                <span>LoRA Trigger</span>
                <input value={loraTriggerWords} onChange={(event) => setLoraTriggerWords(event.target.value)} placeholder="Blue archive style" />
              </label>

              <label className="floating-render-field">
                <span>LoRA Model</span>
                <input
                  type="number"
                  min={-2}
                  max={2}
                  step={0.05}
                  value={loraStrengthModel}
                  onChange={(event) => setLoraStrengthModel(Number(event.target.value) || 0)}
                />
              </label>

              <label className="floating-render-field">
                <span>LoRA CLIP</span>
                <input
                  type="number"
                  min={-2}
                  max={2}
                  step={0.05}
                  value={loraStrengthClip}
                  onChange={(event) => setLoraStrengthClip(Number(event.target.value) || 0)}
                />
              </label>

              <label className="floating-render-field">
                <span>Depth ControlNet</span>
                <input value={depthControlnet} onChange={(event) => setDepthControlnet(event.target.value)} placeholder="controlnet model filename" />
              </label>

              <label className="floating-render-field">
                <span>Seed</span>
                <input value={seed} onChange={(event) => setSeed(event.target.value)} placeholder="random" />
              </label>

              <label className="floating-render-field">
                <span>Steps</span>
                <input type="number" min={1} max={80} value={steps} onChange={(event) => setSteps(Number(event.target.value) || 1)} />
              </label>

              <label className="floating-render-field">
                <span>CFG</span>
                <input type="number" min={1} max={20} step={0.5} value={cfg} onChange={(event) => setCfg(Number(event.target.value) || 1)} />
              </label>

              <label className="floating-render-field">
                <span>Denoise</span>
                <input type="number" min={0} max={1} step={0.05} value={denoise} onChange={(event) => setDenoise(Number(event.target.value) || 0)} />
              </label>

              <label className="floating-render-field">
                <span>Depth Strength</span>
                <input type="number" min={0} max={2} step={0.05} value={depthStrength} onChange={(event) => setDepthStrength(Number(event.target.value) || 0)} />
              </label>
            </div>

            <div className="floating-render-reference">
              <div className="floating-render-section-title">Reference</div>
              {referencePreview ? <img src={referencePreview} alt="Captured scene camera reference" /> : <div className="floating-render-empty">The current scene camera frame will be captured automatically when rendering.</div>}
            </div>

            <div className="floating-render-reference">
              <div className="floating-render-section-title">Control Passes</div>
              <div className="floating-render-pass-grid">
                {renderResponse?.actor_mask_png_base64 ? (
                  <div className="floating-render-pass-card">
                    <span>Actor</span>
                    <img src={`data:image/png;base64,${renderResponse.actor_mask_png_base64}`} alt="Actor mask" />
                  </div>
                ) : null}
                {renderResponse?.ground_mask_png_base64 ? (
                  <div className="floating-render-pass-card">
                    <span>Ground</span>
                    <img src={`data:image/png;base64,${renderResponse.ground_mask_png_base64}`} alt="Ground mask" />
                  </div>
                ) : null}
                {renderResponse?.background_mask_png_base64 ? (
                  <div className="floating-render-pass-card">
                    <span>Background</span>
                    <img src={`data:image/png;base64,${renderResponse.background_mask_png_base64}`} alt="Background mask" />
                  </div>
                ) : null}
                {renderResponse?.depth_png_base64 ? (
                  <div className="floating-render-pass-card">
                    <span>Depth</span>
                    <img src={`data:image/png;base64,${renderResponse.depth_png_base64}`} alt="Depth pass" />
                  </div>
                ) : null}
              </div>
              <div className="floating-render-hint">Workflow order: LoRA-conditioned depth-guided background inpaint → depth-guided ground inpaint → depth-guided actor inpaint. Trigger words are prepended to all positive prompts while LoRA is active.</div>
            </div>

            <button type="button" className="camera-action-button" onClick={() => void handleGenerate()} disabled={!canGenerate || loadingPreview}>
              {loadingPreview ? 'Rendering…' : 'Generate Preview'}
            </button>

            {error ? <div className="floating-render-error">{error}</div> : null}

            <div className="floating-render-reference">
              <div className="floating-render-section-title">Preview Output</div>
              {result?.image_png_base64 ? (
                <img src={`data:image/png;base64,${result.image_png_base64}`} alt="ComfyUI preview output" />
              ) : (
                <div className="floating-render-empty">Rendered preview will appear here.</div>
              )}
            </div>

            {result?.workflow_prompts && Object.keys(result.workflow_prompts).length > 0 ? (
              <div className="floating-render-reference">
                <div className="floating-render-section-title">Workflow Prompts</div>
                <pre className="floating-render-empty">{JSON.stringify(result.workflow_prompts, null, 2)}</pre>
              </div>
            ) : null}

            {result?.external_workflow_meta && Object.keys(result.external_workflow_meta).length > 0 ? (
              <div className="floating-render-reference">
                <div className="floating-render-section-title">Workflow Runtime</div>
                <pre className="floating-render-empty">{JSON.stringify(result.external_workflow_meta, null, 2)}</pre>
              </div>
            ) : null}
          </div>
        </div>
      ) : null}

      <button
        type="button"
        className={`floating-render-trigger ${open ? 'open' : ''}`}
        onClick={() => setOpen((current) => !current)}
        aria-label="Toggle comfy render panel"
      >
        ✨
      </button>
    </div>
  )
}
