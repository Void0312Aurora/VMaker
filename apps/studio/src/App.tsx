import { useCallback, useEffect, useRef, useState } from 'react'

import { FloatingCamera } from './components/FloatingCamera'
import { FloatingChat } from './components/FloatingChat'
import { FloatingRender } from './components/FloatingRender'
import { SceneViewport3D } from './components/SceneViewport3D'
import { useStudioStore } from './store/useStudioStore'

export default function App() {
  const sceneCameraCaptureRef = useRef<(() => string | null) | null>(null)
  const [sceneCameraReady, setSceneCameraReady] = useState(false)
  const {
    bundle,
    selection,
    renderResponse,
    error,
    loadSample,
    refreshRender,
    applyExternalBundle,
    setSelection,
    updateActorPosition,
    updateActorRotation,
    updateActorScale,
  } = useStudioStore()

  const handleSceneCameraCaptureReady = useCallback((capture: (() => string | null) | null) => {
    sceneCameraCaptureRef.current = capture
    setSceneCameraReady(Boolean(capture))
  }, [])

  const captureCurrentSceneCameraFrame = useCallback(() => sceneCameraCaptureRef.current?.() ?? null, [])

  useEffect(() => {
    void loadSample()
  }, [loadSample])

  useEffect(() => {
    if (!bundle) return
    const timer = window.setTimeout(() => {
      void refreshRender()
    }, 180)
    return () => window.clearTimeout(timer)
  }, [bundle, refreshRender])

  if (!bundle) {
    return <main className="loading-screen">Loading pose workspace…</main>
  }

  return (
    <main className="studio-root fullscreen">
      {error ? <div className="error-toast">{error}</div> : null}

      <SceneViewport3D
        scene={bundle.scene}
        keyframe={bundle.keyframe}
        renderResponse={renderResponse}
        selection={selection}
        onSelect={setSelection}
        onActorMove={updateActorPosition}
        onActorRotate={updateActorRotation}
        onActorScale={updateActorScale}
      />
      <FloatingCamera
        scene={bundle.scene}
        keyframe={bundle.keyframe}
        renderResponse={renderResponse}
        onCaptureReady={handleSceneCameraCaptureReady}
      />
      <FloatingRender captureCurrentFrame={captureCurrentSceneCameraFrame} cameraReady={sceneCameraReady} renderResponse={renderResponse} />
      <FloatingChat bundle={bundle} onBundleUpdate={applyExternalBundle} />
    </main>
  )
}
