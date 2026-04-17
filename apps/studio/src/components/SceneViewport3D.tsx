import { Html, OrbitControls, TransformControls } from '@react-three/drei'
import { Canvas, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react'
import * as THREE from 'three'

import { VRMActor } from './actors/VRMActor'
import {
  buildHumanoidSkeleton,
  degreeVectorToEuler,
  eulerToDegreeVector,
  type HumanoidBoneId,
} from '../lib/humanoidRig'
import type { ActorState, KeyframeSpec, RenderResponse, SceneActor, SceneSpec, Selection, Vec3 } from '../types'

interface SceneViewport3DProps {
  scene: SceneSpec
  keyframe: KeyframeSpec
  renderResponse: RenderResponse | null
  selection: Selection
  onSelect: (selection: Selection) => void
  onActorMove: (id: string, position: [number, number, number]) => void
  onActorRotate: (id: string, rotation: [number, number, number]) => void
  onActorScale: (id: string, scale: [number, number, number]) => void
}

type ViewportRenderMode = 'skeleton' | 'mesh' | 'overlay'
type TransformMode = 'translate' | 'rotate' | 'scale'

interface RuntimeMeshData {
  vertices: Vec3[]
  faces: [number, number, number][]
}

type RuntimeJointMap = Record<string, Vec3>

const RUNTIME_SKELETON_PARENTS: Record<string, HumanoidBoneId | null> = {
  hips: null,
  spine: 'hips',
  chest: 'spine',
  upperChest: 'chest',
  neck: 'upperChest',
  head: 'neck',
  leftShoulder: 'upperChest',
  leftUpperArm: 'leftShoulder',
  leftLowerArm: 'leftUpperArm',
  leftHand: 'leftLowerArm',
  rightShoulder: 'upperChest',
  rightUpperArm: 'rightShoulder',
  rightLowerArm: 'rightUpperArm',
  rightHand: 'rightLowerArm',
  leftUpperLeg: 'hips',
  leftLowerLeg: 'leftUpperLeg',
  leftFoot: 'leftLowerLeg',
  leftToes: 'leftFoot',
  rightUpperLeg: 'hips',
  rightLowerLeg: 'rightUpperLeg',
  rightFoot: 'rightLowerLeg',
  rightToes: 'rightFoot',
}

const ROOM_WIDTH = 10
const ROOM_DEPTH = 10
const ROOM_HEIGHT = 4

function environmentBackground(scene: SceneSpec): string {
  if (scene.environment.location_type === 'outdoor') {
    return scene.environment.time_of_day === 'night' ? '#0b1420' : '#15314f'
  }
  return '#121821'
}

function NodeLabel({ text, position }: { text: string; position: [number, number, number] }) {
  return (
    <Html position={position} center distanceFactor={10} transform>
      <div className="node-tag">{text}</div>
    </Html>
  )
}

function Limb({
  start,
  end,
  radius,
  color,
  opacity = 1,
  onClick,
}: {
  start: [number, number, number]
  end: [number, number, number]
  radius: number
  color: string
  opacity?: number
  onClick?: (event: ThreeEvent<MouseEvent>) => void
}) {
  const { center, length, quaternion } = useMemo(() => {
    const startVec = new THREE.Vector3(...start)
    const endVec = new THREE.Vector3(...end)
    const direction = endVec.clone().sub(startVec)
    const length = Math.max(direction.length(), 0.001)
    const center = startVec.clone().add(endVec).multiplyScalar(0.5)
    const quaternion = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      direction.clone().normalize(),
    )
    return { center: center.toArray() as [number, number, number], length, quaternion }
  }, [end, start])

  return (
    <mesh position={center} quaternion={quaternion} castShadow onClick={onClick}>
      <cylinderGeometry args={[radius, radius, length, 12]} />
      <meshStandardMaterial color={color} roughness={0.58} metalness={0.08} transparent={opacity < 1} opacity={opacity} />
    </mesh>
  )
}

function JointMarker({
  position,
  radius,
  color,
  opacity = 1,
  onClick,
}: {
  position: [number, number, number]
  radius: number
  color: string
  opacity?: number
  onClick?: (event: ThreeEvent<MouseEvent>) => void
}) {
  return (
    <mesh position={position} castShadow onClick={onClick}>
      <sphereGeometry args={[radius, 14, 14]} />
      <meshStandardMaterial color={color} roughness={0.72} metalness={0.02} transparent={opacity < 1} opacity={opacity} />
    </mesh>
  )
}

function buildRuntimeDisplaySkeleton(runtimeJoints: RuntimeJointMap) {
  return Object.entries(runtimeJoints).map(([id, position]) => ({
    id: id as HumanoidBoneId,
    parentId: RUNTIME_SKELETON_PARENTS[id] ?? null,
    position,
    quaternion: new THREE.Quaternion(),
    rotation: [0, 0, 0] as Vec3,
    radius: id === 'head' ? 0.09 : 0.055,
  }))
}


function RuntimeMeshProxy({
  runtimeMesh,
  selectable,
  onSelectActor,
  opacity,
}: {
  runtimeMesh: RuntimeMeshData
  selectable: boolean
  onSelectActor: () => void
  opacity: number
}) {
  const geometry = useMemo(() => {
    if (!runtimeMesh.vertices.length || !runtimeMesh.faces.length) return null
    const bufferGeometry = new THREE.BufferGeometry()
    bufferGeometry.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(runtimeMesh.vertices.flatMap((vertex) => vertex), 3),
    )
    bufferGeometry.setIndex(runtimeMesh.faces.flatMap((face) => face))
    bufferGeometry.computeVertexNormals()
    bufferGeometry.computeBoundingSphere()
    return bufferGeometry
  }, [runtimeMesh])

  useEffect(() => () => {
    geometry?.dispose()
  }, [geometry])

  if (!geometry) return null

  return (
    <mesh
      geometry={geometry}
      castShadow
      receiveShadow
      onClick={selectable ? (event) => {
        event.stopPropagation()
        onSelectActor()
      } : undefined}
    >
      <meshStandardMaterial color="#d7dade" roughness={0.82} metalness={0.03} transparent opacity={opacity} />
    </mesh>
  )
}

function ActorProxy({
  actor,
  actorMeta,
  actorSelected,
  selectedBoneId,
  runtimeMesh,
  runtimeJoints,
  viewMode,
  showLabel,
  onSelectActor,
  onSelectBone,
  applyActorTransform = true,
}: {
  actor: ActorState
  actorMeta?: SceneActor
  actorSelected: boolean
  selectedBoneId?: HumanoidBoneId
  runtimeMesh?: RuntimeMeshData | null
  runtimeJoints?: RuntimeJointMap | null
  viewMode: ViewportRenderMode
  showLabel?: boolean
  onSelectActor: () => void
  onSelectBone: (boneId: HumanoidBoneId) => void
  applyActorTransform?: boolean
}) {
  // When SMPL mesh is unavailable (no UniPose runtime), fall back to the
  // frontend FK skeleton so pose changes are always visible in the viewport.
  const displaySkeleton = useMemo(
    () => (runtimeJoints ? buildRuntimeDisplaySkeleton(runtimeJoints) : buildHumanoidSkeleton(actor)),
    [runtimeJoints, actor],
  )
  const jointMap = useMemo(() => new Map(displaySkeleton.map((joint) => [joint.id, joint])), [displaySkeleton])
  const active = actorSelected || Boolean(selectedBoneId)
  const baseBoneColor = active ? '#d7e9ff' : '#d0d7e2'
  const accentBoneColor = '#5cb4ff'
  const jointColor = active ? '#9ccaff' : '#7f8ea0'
  const headPosition = jointMap.get('head')?.position ?? [0, 1.76, 0]
  const hasRuntimeMesh = Boolean(runtimeMesh?.vertices.length && runtimeMesh?.faces.length)
  const hasRuntimeSkeleton = displaySkeleton.length > 0
  const showSurface = hasRuntimeMesh && (viewMode === 'mesh' || viewMode === 'overlay')
  const showSkeleton = hasRuntimeSkeleton && (viewMode === 'skeleton' || viewMode === 'overlay')
  const isOverlayMode = viewMode === 'overlay'
  // In overlay mode the skeleton is semi-transparent when drawn on top of a
  // SMPL mesh surface.  Without a mesh (FK-only fallback) use full opacity so
  // the pose is clearly readable.
  const defaultBoneOpacity = isOverlayMode && hasRuntimeMesh ? 0.35 : 1
  const defaultJointOpacity = isOverlayMode && hasRuntimeMesh ? 0.28 : 1
  const meshOpacity = isOverlayMode ? 0.88 : active ? 0.96 : 0.92

  return (
    <group rotation={applyActorTransform ? degreeVectorToEuler(actor.rotation_3d) : undefined} scale={applyActorTransform ? actor.scale_3d : undefined}>
      {actorMeta?.asset_format === 'vrm' && actorMeta.asset_uri ? (
        <VRMActor assetUri={actorMeta.asset_uri} actor={actor} />
      ) : null}

      {showSurface ? (
        hasRuntimeMesh && runtimeMesh ? (
          <RuntimeMeshProxy
            runtimeMesh={runtimeMesh}
            selectable={viewMode === 'mesh'}
            onSelectActor={onSelectActor}
            opacity={meshOpacity}
          />
        ) : null
      ) : null}

      <mesh
        position={[0, 0.03, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        onClick={(event) => {
          event.stopPropagation()
          onSelectActor()
        }}
      >
        <ringGeometry args={[0.26, 0.36, 40]} />
        <meshBasicMaterial color={active ? '#5cb4ff' : '#506176'} side={THREE.DoubleSide} />
      </mesh>

      {showSkeleton ? displaySkeleton.map((joint) => {
        if (!joint.parentId) return null
        const parent = jointMap.get(joint.parentId)
        if (!parent) return null
        const isSelected = selectedBoneId === joint.id
        return (
          <Limb
            key={`${joint.parentId}-${joint.id}`}
            start={parent.position}
            end={joint.position}
            radius={isSelected ? joint.radius * 0.9 : joint.radius * 0.72}
            color={isSelected ? accentBoneColor : baseBoneColor}
            opacity={isSelected ? 1 : defaultBoneOpacity}
            onClick={(event) => {
              event.stopPropagation()
              onSelectBone(joint.id)
            }}
          />
        )
      }) : null}

      {showSkeleton ? displaySkeleton.map((joint) => {
        const isSelected = selectedBoneId === joint.id
        const radius = joint.id === 'head' ? joint.radius * 1.18 : isSelected ? joint.radius * 1.1 : joint.radius
        return (
          <JointMarker
            key={joint.id}
            position={joint.position}
            radius={radius}
            color={isSelected ? accentBoneColor : joint.id === 'head' ? '#e5ecf5' : jointColor}
            opacity={isSelected ? 1 : defaultJointOpacity}
            onClick={(event) => {
              event.stopPropagation()
              onSelectBone(joint.id)
            }}
          />
        )
      }) : null}

      {showLabel ? <NodeLabel text={actor.actor_id} position={[headPosition[0], headPosition[1] + 0.34, headPosition[2]]} /> : null}
    </group>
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
      <axesHelper args={[2.8]} position={[-4.3, 0.02, 4.3]} />
    </group>
  )
}

function ShotCameraHelper({ keyframe, focusPosition }: { keyframe: KeyframeSpec; focusPosition?: [number, number, number] }) {
  const position = keyframe.camera.position_3d
  const lookAt = keyframe.camera.look_at_3d
  const direction = new THREE.Vector3(lookAt[0] - position[0], lookAt[1] - position[1], lookAt[2] - position[2]).normalize()
  const quaternion = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, -1), direction)
  return (
    <group>
      <mesh position={position} quaternion={quaternion}>
        <coneGeometry args={[0.18, 0.45, 4]} />
        <meshStandardMaterial color="#7aa6ff" emissive="#36558f" emissiveIntensity={0.4} />
      </mesh>
      <line>
        <bufferGeometry attach="geometry">
          <bufferAttribute attach="attributes-position" array={new Float32Array([...position, ...lookAt])} count={2} itemSize={3} />
        </bufferGeometry>
        <lineBasicMaterial attach="material" color="#7aa6ff" linewidth={2} />
      </line>
      <mesh position={lookAt}>
        <sphereGeometry args={[0.08, 10, 10]} />
        <meshBasicMaterial color="#7aa6ff" />
      </mesh>
      {focusPosition ? (
        <mesh position={focusPosition} rotation={[-Math.PI / 2, 0, 0]}>
          <torusGeometry args={[0.26, 0.014, 10, 48]} />
          <meshBasicMaterial color="#ff7b72" />
        </mesh>
      ) : null}
    </group>
  )
}

function SceneContent({
  scene,
  keyframe,
  renderResponse,
  selection,
  viewMode,
  transformMode,
  onSelect,
  onActorMove,
  onActorRotate,
  onActorScale,
}: Omit<SceneViewport3DProps, 'posePrompt' | 'poseSummary' | 'poseProvider' | 'poseProviderOptions' | 'loading' | 'canUndo' | 'canRedo' | 'onPosePromptChange' | 'onPoseProviderChange' | 'onGenerate' | 'onRefine' | 'onUndo' | 'onRedo' | 'onReload'> & { viewMode: ViewportRenderMode; transformMode: TransformMode }) {
  const [transforming, setTransforming] = useState(false)
  const selectedActorId =
    selection.kind === 'actor'
      ? selection.id
      : selection.kind === 'bone'
        ? selection.actorId
        : null
  const actor = keyframe.actor
  const actorMeta = scene.actor
  const selectedRootRef = useRef<THREE.Group>(null)

  const focusSubject = actor ? { kind: 'actor' as const, id: actor.actor_id, position: actor.position_3d } : undefined
  const runtimeMesh = useMemo<RuntimeMeshData | null>(() => {
    if (!renderResponse?.mesh_vertices?.length || !renderResponse.mesh_faces?.length) return null
    return {
      vertices: renderResponse.mesh_vertices,
      faces: renderResponse.mesh_faces,
    }
  }, [renderResponse])
  const runtimeJoints = useMemo<RuntimeJointMap | null>(() => renderResponse?.mesh_joint_positions ?? null, [renderResponse])

  const commitActorTransform = () => {
    if (!actor || !selectedRootRef.current) return
    onActorMove(actor.actor_id, [
      Number(selectedRootRef.current.position.x.toFixed(3)),
      Number(selectedRootRef.current.position.y.toFixed(3)),
      Number(selectedRootRef.current.position.z.toFixed(3)),
    ])
    onActorRotate(
      actor.actor_id,
      eulerToDegreeVector(selectedRootRef.current.rotation).map((value) => Number(value.toFixed(3))) as Vec3,
    )
    onActorScale(actor.actor_id, [
      Number(selectedRootRef.current.scale.x.toFixed(3)),
      Number(selectedRootRef.current.scale.y.toFixed(3)),
      Number(selectedRootRef.current.scale.z.toFixed(3)),
    ])
  }

  return (
    <>
      <ambientLight intensity={0.75} />
      <hemisphereLight intensity={0.35} groundColor="#202830" color="#dce8f4" />
      <directionalLight position={[6, 8, 4]} intensity={1.35} castShadow shadow-mapSize-width={2048} shadow-mapSize-height={2048} />
      <EnvironmentShell scene={scene} />

      {actor ? (
        <group>
          <group
            ref={selectedRootRef}
            position={actor.position_3d}
            rotation={degreeVectorToEuler(actor.rotation_3d)}
            scale={actor.scale_3d}
          >
            <ActorProxy
              actor={actor}
              actorMeta={actorMeta}
              actorSelected={selectedActorId === actor.actor_id}
              selectedBoneId={selection.kind === 'bone' ? (selection.boneId as HumanoidBoneId) : undefined}
              runtimeMesh={runtimeMesh}
              runtimeJoints={runtimeJoints}
              viewMode={viewMode}
              showLabel={false}
              applyActorTransform={false}
              onSelectActor={() => onSelect({ kind: 'actor', id: actor.actor_id })}
              onSelectBone={(boneId) => onSelect({ kind: 'bone', actorId: actor.actor_id, boneId })}
            />
          </group>

          {selection.kind === 'actor' ? (
            <TransformControls
              object={selectedRootRef as MutableRefObject<THREE.Object3D>}
              mode={transformMode}
              size={1.1}
              showX
              showY={transformMode !== 'translate' ? true : false}
              showZ
              onMouseDown={() => setTransforming(true)}
              onMouseUp={() => {
                setTransforming(false)
                commitActorTransform()
              }}
            />
          ) : null}
        </group>
      ) : null}

      <ShotCameraHelper keyframe={keyframe} focusPosition={focusSubject?.position} />

      <OrbitControls enabled={!transforming} makeDefault target={[0, 1.1, 0]} minDistance={3.4} maxDistance={16} maxPolarAngle={Math.PI / 2.08} />
    </>
  )
}

const VIEW_MODES: ViewportRenderMode[] = ['skeleton', 'mesh', 'overlay']
const VIEW_MODE_LABELS: Record<ViewportRenderMode, string> = {
  skeleton: '骨架',
  mesh: '网格',
  overlay: '叠加',
}
const TRANSFORM_MODES: TransformMode[] = ['translate', 'rotate', 'scale']
const TRANSFORM_MODE_LABELS: Record<TransformMode, string> = {
  translate: '平移',
  rotate: '旋转',
  scale: '缩放',
}

export function SceneViewport3D(props: SceneViewport3DProps) {
  const [viewMode, setViewMode] = useState<ViewportRenderMode>('overlay')
  const [showViewMenu, setShowViewMenu] = useState(false)
  const [transformMode, setTransformMode] = useState<TransformMode>('translate')

  const cycleViewMode = () => {
    const currentIndex = VIEW_MODES.indexOf(viewMode)
    const nextIndex = (currentIndex + 1) % VIEW_MODES.length
    setViewMode(VIEW_MODES[nextIndex])
    setShowViewMenu(false)
  }

  return (
    <div className="viewport-fullscreen">
      <div className="viewport-toolbar-simple">
        <h1>Pose Studio</h1>

        <div className="transform-mode-group" role="group" aria-label="Transform mode">
          {TRANSFORM_MODES.map((mode) => (
            <button
              key={mode}
              type="button"
              className={`transform-mode-button ${transformMode === mode ? 'active' : ''}`}
              onClick={() => setTransformMode(mode)}
            >
              {TRANSFORM_MODE_LABELS[mode]}
            </button>
          ))}
        </div>

        <div className="view-toggle-group">
          <button className="view-toggle-main" onClick={cycleViewMode}>
            {VIEW_MODE_LABELS[viewMode]}
          </button>
          <button
            className={`view-toggle-dropdown ${showViewMenu ? 'active' : ''}`}
            onClick={() => setShowViewMenu(!showViewMenu)}
          >
            ▾
          </button>
          {showViewMenu && (
            <div className="view-menu">
              {VIEW_MODES.map((mode) => (
                <button
                  key={mode}
                  className={`view-menu-item ${mode === viewMode ? 'active' : ''}`}
                  onClick={() => {
                    setViewMode(mode)
                    setShowViewMenu(false)
                  }}
                >
                  {VIEW_MODE_LABELS[mode]}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="scene-viewport-shell">
        <Canvas shadows dpr={[1, 1.75]} camera={{ position: [6.2, 4.4, 7.6], fov: 42 }} onPointerMissed={() => props.onSelect({ kind: 'none' })}>
          <color attach="background" args={[environmentBackground(props.scene)]} />
          <fog attach="fog" args={[environmentBackground(props.scene), 11, 22]} />
          <SceneContent {...props} viewMode={viewMode} transformMode={transformMode} />
        </Canvas>
      </div>
    </div>
  )
}
