import { Canvas, useThree } from '@react-three/fiber'
import { useCallback, useEffect, useMemo, useState } from 'react'
import * as THREE from 'three'

import { degreeVectorToEuler } from '../lib/humanoidRig'
import type { KeyframeSpec, RenderResponse, SceneSpec, Vec3 } from '../types'

const ROOM_WIDTH = 10
const ROOM_DEPTH = 10
const ROOM_HEIGHT = 4

function RuntimeMesh({
  vertices,
  faces,
}: {
  vertices: Vec3[]
  faces: [number, number, number][]
}) {
  const geometry = useMemo(() => {
    if (!vertices.length || !faces.length) return null
    const nextGeometry = new THREE.BufferGeometry()
    nextGeometry.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(vertices.flatMap((vertex) => vertex), 3),
    )
    nextGeometry.setIndex(faces.flatMap((face) => face))
    nextGeometry.computeVertexNormals()
    nextGeometry.computeBoundingSphere()
    return nextGeometry
  }, [faces, vertices])

  useEffect(() => () => {
    geometry?.dispose()
  }, [geometry])

  if (!geometry) return null

  return (
    <mesh geometry={geometry} castShadow receiveShadow>
      <meshStandardMaterial color="#dde2e8" roughness={0.82} metalness={0.03} />
    </mesh>
  )
}

function EnvironmentShell({ scene }: { scene: SceneSpec }) {
  if (scene.environment.location_type === 'outdoor') {
    return (
      <group>
        <mesh rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
          <planeGeometry args={[ROOM_WIDTH * 2, ROOM_DEPTH * 2]} />
          <meshStandardMaterial color="#3b4656" roughness={0.94} />
        </mesh>
        <gridHelper args={[ROOM_WIDTH * 2, 40, '#66778c', '#324151']} position={[0, 0.01, 0]} />
      </group>
    )
  }
  return (
    <group>
      <mesh rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <planeGeometry args={[ROOM_WIDTH, ROOM_DEPTH]} />
        <meshStandardMaterial color="#394553" roughness={0.92} />
      </mesh>
      <mesh position={[0, ROOM_HEIGHT / 2, -ROOM_DEPTH / 2]} receiveShadow>
        <boxGeometry args={[ROOM_WIDTH, ROOM_HEIGHT, 0.1]} />
        <meshStandardMaterial color="#313c48" roughness={0.95} />
      </mesh>
      <mesh position={[-ROOM_WIDTH / 2, ROOM_HEIGHT / 2, 0]} receiveShadow>
        <boxGeometry args={[0.1, ROOM_HEIGHT, ROOM_DEPTH]} />
        <meshStandardMaterial color="#2b3440" roughness={0.95} />
      </mesh>
      <gridHelper args={[ROOM_WIDTH, 20, '#506176', '#2a3441']} position={[0, 0.01, 0]} />
    </group>
  )
}

function SceneCameraRig({ keyframe }: { keyframe: KeyframeSpec }) {
  const { camera } = useThree()

  useEffect(() => {
    const fov = THREE.MathUtils.clamp(75 - keyframe.camera.focal_length * 0.6, 18, 70)
    camera.position.set(...keyframe.camera.position_3d)
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.fov = fov
    }
    camera.near = 0.01
    camera.far = 100
    camera.lookAt(...keyframe.camera.look_at_3d)
    camera.updateProjectionMatrix()
  }, [camera, keyframe])

  return null
}

function SceneCameraCaptureBridge({ onReady }: { onReady: (capture: (() => string | null) | null) => void }) {
  const { camera, gl, invalidate, scene } = useThree()

  useEffect(() => {
    onReady(() => {
      invalidate()
      gl.render(scene, camera)
      return gl.domElement.toDataURL('image/png')
    })
    return () => onReady(null)
  }, [camera, gl, invalidate, onReady, scene])

  return null
}

interface FloatingCameraProps {
  scene: SceneSpec
  keyframe: KeyframeSpec
  renderResponse: RenderResponse | null
  onCaptureReady: (capture: (() => string | null) | null) => void
}

export function FloatingCamera({ scene, keyframe, renderResponse, onCaptureReady }: FloatingCameraProps) {
  const [open, setOpen] = useState(false)
  const hasRuntimeMesh = Boolean(renderResponse?.mesh_vertices?.length && renderResponse?.mesh_faces?.length)
  const handleCaptureReady = useCallback(
    (capture: (() => string | null) | null) => {
      onCaptureReady(capture)
    },
    [onCaptureReady],
  )

  return (
    <div className="floating-camera-shell">
      <div className={`floating-camera-panel ${open ? 'open' : 'collapsed'}`} aria-hidden={!open}>
        <div className="floating-camera-header">
          <div>
            <h2>Scene Camera</h2>
            <p>Preview from the in-scene shot camera.</p>
          </div>
          <button type="button" className="floating-chat-close" onClick={() => setOpen(false)} aria-label="Close scene camera panel">
            ×
          </button>
        </div>

        <div className="floating-camera-stage floating-scene-camera-stage">
          <Canvas shadows dpr={[1, 1.5]} gl={{ preserveDrawingBuffer: true }}>
            <SceneCameraRig keyframe={keyframe} />
            <SceneCameraCaptureBridge onReady={handleCaptureReady} />
            <ambientLight intensity={0.78} />
            <hemisphereLight intensity={0.32} groundColor="#202830" color="#dce8f4" />
            <directionalLight position={[6, 8, 4]} intensity={1.25} castShadow shadow-mapSize-width={1024} shadow-mapSize-height={1024} />
            <EnvironmentShell scene={scene} />
            <group position={keyframe.actor.position_3d} rotation={degreeVectorToEuler(keyframe.actor.rotation_3d)} scale={keyframe.actor.scale_3d}>
              {renderResponse?.mesh_vertices?.length && renderResponse?.mesh_faces?.length ? (
                <RuntimeMesh vertices={renderResponse.mesh_vertices} faces={renderResponse.mesh_faces} />
              ) : (
                <mesh castShadow>
                  <capsuleGeometry args={[0.18, 1.0, 8, 16]} />
                  <meshStandardMaterial color="#d7dade" roughness={0.84} metalness={0.02} />
                </mesh>
              )}
            </group>
          </Canvas>
          {!hasRuntimeMesh ? (
            <div className="floating-camera-placeholder floating-camera-overlay-note">
              <span>Preview fallback</span>
              <p>Runtime mesh is unavailable, showing a simple in-scene body proxy.</p>
            </div>
          ) : null}
        </div>
        </div>

      <button
        type="button"
        className={`floating-camera-trigger ${open ? 'open' : ''}`}
        onClick={() => setOpen((current) => !current)}
        aria-label="Toggle scene camera preview"
      >
        🎥
      </button>
    </div>
  )
}
