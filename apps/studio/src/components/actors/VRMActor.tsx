import { useFrame } from '@react-three/fiber'
import { useEffect, useMemo, useState } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { VRMLoaderPlugin, type VRM } from '@pixiv/three-vrm'

import {
  computeHumanoidPose,
  degreeVectorToEuler,
  HUMANOID_BONE_ORDER,
  type HumanoidBoneId,
} from '../../lib/humanoidRig'
import type { ActorState } from '../../types'

const VRM_BONE_MAP: Record<HumanoidBoneId, string> = {
  hips: 'hips',
  spine: 'spine',
  chest: 'chest',
  upperChest: 'upperChest',
  neck: 'neck',
  head: 'head',
  leftShoulder: 'leftShoulder',
  leftUpperArm: 'leftUpperArm',
  leftLowerArm: 'leftLowerArm',
  leftHand: 'leftHand',
  rightShoulder: 'rightShoulder',
  rightUpperArm: 'rightUpperArm',
  rightLowerArm: 'rightLowerArm',
  rightHand: 'rightHand',
  leftUpperLeg: 'leftUpperLeg',
  leftLowerLeg: 'leftLowerLeg',
  leftFoot: 'leftFoot',
  leftToes: 'leftToes',
  rightUpperLeg: 'rightUpperLeg',
  rightLowerLeg: 'rightLowerLeg',
  rightFoot: 'rightFoot',
  rightToes: 'rightToes',
}

function applyHumanoidPoseToVRM(vrm: VRM, actor: ActorState) {
  const solved = computeHumanoidPose(actor).solvedLocalRotations
  const humanoid = vrm.humanoid
  if (!humanoid) {
    return
  }

  HUMANOID_BONE_ORDER.forEach((boneId) => {
    const boneNode = humanoid.getNormalizedBoneNode(VRM_BONE_MAP[boneId] as never)
    if (!boneNode) {
      return
    }
    boneNode.rotation.copy(degreeVectorToEuler(solved[boneId] ?? [0, 0, 0]))
    boneNode.updateMatrixWorld()
  })
}

export function VRMActor({
  assetUri,
  actor,
  visible = true,
}: {
  assetUri: string
  actor: ActorState
  visible?: boolean
}) {
  const [vrm, setVrm] = useState<VRM | null>(null)
  const [error, setError] = useState<string | null>(null)

  const loader = useMemo(() => {
    const next = new GLTFLoader()
    next.register((parser) => new VRMLoaderPlugin(parser))
    return next
  }, [])

  useEffect(() => {
    let cancelled = false
    setError(null)
    setVrm(null)

    loader.load(
      assetUri,
      (gltf) => {
        if (cancelled) {
          return
        }
        const nextVrm = gltf.userData.vrm as VRM | undefined
        if (!nextVrm) {
          setError('Loaded asset is not a VRM humanoid.')
          return
        }
        nextVrm.scene.traverse((child) => {
          child.frustumCulled = false
          child.castShadow = true
          child.receiveShadow = true
        })
        setVrm(nextVrm)
      },
      undefined,
      (loadError) => {
        if (cancelled) {
          return
        }
        setError(loadError instanceof Error ? loadError.message : 'Failed to load VRM asset.')
      },
    )

    return () => {
      cancelled = true
    }
  }, [assetUri, loader])

  useEffect(() => {
    if (!vrm) {
      return
    }
    applyHumanoidPoseToVRM(vrm, actor)
  }, [actor, vrm])

  useFrame((_, delta) => {
    vrm?.update(delta)
  })

  if (!visible || !assetUri) {
    return null
  }

  if (error || !vrm) {
    return (
      <group>
        <mesh position={[0, 1.2, 0]} castShadow>
          <capsuleGeometry args={[0.2, 1.0, 6, 12]} />
          <meshStandardMaterial color={error ? '#7a4b4b' : '#4f6478'} transparent opacity={0.24} />
        </mesh>
      </group>
    )
  }

  return (
    <group>
      <primitive object={vrm.scene} />
    </group>
  )
}
