import * as THREE from 'three'

import type { ActorState, HumanoidPoseSpec, Vec3 } from '../types'

export const HUMANOID_BONE_ORDER = [
  'hips',
  'spine',
  'chest',
  'upperChest',
  'neck',
  'head',
  'leftShoulder',
  'leftUpperArm',
  'leftLowerArm',
  'leftHand',
  'rightShoulder',
  'rightUpperArm',
  'rightLowerArm',
  'rightHand',
  'leftUpperLeg',
  'leftLowerLeg',
  'leftFoot',
  'leftToes',
  'rightUpperLeg',
  'rightLowerLeg',
  'rightFoot',
  'rightToes',
] as const

export const IK_TARGET_IDS = ['leftHand', 'rightHand', 'leftFoot', 'rightFoot'] as const

export type HumanoidBoneId = (typeof HUMANOID_BONE_ORDER)[number]
export type IKTargetId = (typeof IK_TARGET_IDS)[number]

type BoneDefinition = {
  id: HumanoidBoneId
  parentId: HumanoidBoneId | null
  offset: Vec3
  radius?: number
}

type ChainDefinition = {
  targetId: IKTargetId
  parentId: HumanoidBoneId
  upperId: HumanoidBoneId
  lowerId: HumanoidBoneId
  endId: HumanoidBoneId
  bendNormal: Vec3
}

export type HumanoidJointTransform = {
  id: HumanoidBoneId
  parentId: HumanoidBoneId | null
  position: Vec3
  quaternion: THREE.Quaternion
  rotation: Vec3
  radius: number
}

const DEFAULT_BONE_RADIUS = 0.055

const HUMANOID_BONES: BoneDefinition[] = [
  { id: 'hips', parentId: null, offset: [0, 1.0, 0], radius: 0.08 },
  { id: 'spine', parentId: 'hips', offset: [0, 0.24, 0], radius: 0.07 },
  { id: 'chest', parentId: 'spine', offset: [0, 0.22, 0], radius: 0.075 },
  { id: 'upperChest', parentId: 'chest', offset: [0, 0.18, 0], radius: 0.07 },
  { id: 'neck', parentId: 'upperChest', offset: [0, 0.14, 0], radius: 0.058 },
  { id: 'head', parentId: 'neck', offset: [0, 0.24, 0], radius: 0.09 },
  { id: 'leftShoulder', parentId: 'upperChest', offset: [-0.15, 0.04, 0], radius: 0.05 },
  { id: 'leftUpperArm', parentId: 'leftShoulder', offset: [-0.30, -0.04, 0], radius: 0.055 },
  { id: 'leftLowerArm', parentId: 'leftUpperArm', offset: [-0.30, 0, 0], radius: 0.05 },
  { id: 'leftHand', parentId: 'leftLowerArm', offset: [-0.18, 0, 0], radius: 0.045 },
  { id: 'rightShoulder', parentId: 'upperChest', offset: [0.15, 0.04, 0], radius: 0.05 },
  { id: 'rightUpperArm', parentId: 'rightShoulder', offset: [0.30, -0.04, 0], radius: 0.055 },
  { id: 'rightLowerArm', parentId: 'rightUpperArm', offset: [0.30, 0, 0], radius: 0.05 },
  { id: 'rightHand', parentId: 'rightLowerArm', offset: [0.18, 0, 0], radius: 0.045 },
  { id: 'leftUpperLeg', parentId: 'hips', offset: [-0.12, -0.46, 0], radius: 0.065 },
  { id: 'leftLowerLeg', parentId: 'leftUpperLeg', offset: [0, -0.46, 0.02], radius: 0.06 },
  { id: 'leftFoot', parentId: 'leftLowerLeg', offset: [0, -0.08, 0.16], radius: 0.05 },
  { id: 'leftToes', parentId: 'leftFoot', offset: [0, 0, 0.18], radius: 0.04 },
  { id: 'rightUpperLeg', parentId: 'hips', offset: [0.12, -0.46, 0], radius: 0.065 },
  { id: 'rightLowerLeg', parentId: 'rightUpperLeg', offset: [0, -0.46, -0.02], radius: 0.06 },
  { id: 'rightFoot', parentId: 'rightLowerLeg', offset: [0, -0.08, 0.16], radius: 0.05 },
  { id: 'rightToes', parentId: 'rightFoot', offset: [0, 0, 0.18], radius: 0.04 },
]

const IK_CHAINS: ChainDefinition[] = [
  {
    targetId: 'leftHand',
    parentId: 'leftShoulder',
    upperId: 'leftUpperArm',
    lowerId: 'leftLowerArm',
    endId: 'leftHand',
    bendNormal: [0, 0, 1],
  },
  {
    targetId: 'rightHand',
    parentId: 'rightShoulder',
    upperId: 'rightUpperArm',
    lowerId: 'rightLowerArm',
    endId: 'rightHand',
    bendNormal: [0, 0, -1],
  },
  {
    targetId: 'leftFoot',
    parentId: 'hips',
    upperId: 'leftUpperLeg',
    lowerId: 'leftLowerLeg',
    endId: 'leftFoot',
    bendNormal: [1, 0, 0],
  },
  {
    targetId: 'rightFoot',
    parentId: 'hips',
    upperId: 'rightUpperLeg',
    lowerId: 'rightLowerLeg',
    endId: 'rightFoot',
    bendNormal: [-1, 0, 0],
  },
]

export const HUMANOID_POSE_PRESETS: Record<string, Partial<Record<HumanoidBoneId, Vec3>>> = {
  standing: {},
  lean_forward: {
    spine: [-14, 0, 0],
    chest: [-10, 0, 0],
    upperChest: [-8, 0, 0],
    neck: [10, 0, 0],
    head: [8, 0, 0],
    leftUpperArm: [-12, 0, 14],
    leftLowerArm: [-8, 0, 8],
    rightUpperArm: [-24, 0, -20],
    rightLowerArm: [-12, 0, -8],
    leftUpperLeg: [8, 0, 4],
    rightUpperLeg: [4, 0, -6],
    leftLowerLeg: [6, 0, 0],
    rightLowerLeg: [6, 0, 0],
  },
  seated: {
    spine: [-8, 0, 0],
    chest: [6, 0, 0],
    upperChest: [4, 0, 0],
    leftUpperLeg: [88, 0, 0],
    rightUpperLeg: [88, 0, 0],
    leftLowerLeg: [-92, 0, 0],
    rightLowerLeg: [-92, 0, 0],
    leftFoot: [18, 0, 0],
    rightFoot: [18, 0, 0],
  },
  reach_forward: {
    spine: [-6, 0, 0],
    chest: [-4, 0, 0],
    leftUpperArm: [-14, -4, 28],
    leftLowerArm: [-12, 0, 10],
    rightUpperArm: [-34, 8, -8],
    rightLowerArm: [-18, 0, -6],
  },
  reach_up: {
    spine: [4, 0, 0],
    chest: [6, 0, 0],
    leftUpperArm: [-118, 0, 8],
    leftLowerArm: [-8, 0, 0],
    rightUpperArm: [-122, 0, -8],
    rightLowerArm: [-8, 0, 0],
  },
  wave: {
    rightUpperArm: [-102, 0, -18],
    rightLowerArm: [-34, 0, -18],
    leftUpperArm: [-6, 0, 8],
    leftLowerArm: [-6, 0, 4],
    neck: [6, 10, 0],
    head: [8, 12, 0],
  },
  crouch: {
    spine: [14, 0, 0],
    chest: [8, 0, 0],
    leftUpperLeg: [58, 0, 0],
    rightUpperLeg: [58, 0, 0],
    leftLowerLeg: [-84, 0, 0],
    rightLowerLeg: [-84, 0, 0],
    leftFoot: [24, 0, 0],
    rightFoot: [24, 0, 0],
    leftUpperArm: [18, 0, 12],
    rightUpperArm: [18, 0, -12],
  },
}

const BONE_BY_ID = new Map(HUMANOID_BONES.map((bone) => [bone.id, bone]))

export function getHumanoidPosePreset(actor: ActorState): string {
  return actor.humanoid_pose?.preset || actor.pose_id || 'standing'
}

export function createDefaultHumanoidPose(preset = 'standing'): HumanoidPoseSpec {
  const presetRotations = HUMANOID_POSE_PRESETS[preset] ?? HUMANOID_POSE_PRESETS.standing
  return {
    rig_type: 'humanoid_v1',
    source: 'preset',
    provider_name: null,
    preset,
    root_normalized: false,
    root_orientation_3d: [0, 0, 0],
    joint_rotations: { ...presetRotations },
    joint_positions_3d: {},
    ik_targets: {},
  }
}

export function degreeVectorToEuler(vector: Vec3): THREE.Euler {
  return new THREE.Euler(
    THREE.MathUtils.degToRad(vector[0]),
    THREE.MathUtils.degToRad(vector[1]),
    THREE.MathUtils.degToRad(vector[2]),
    'XYZ',
  )
}

export function eulerToDegreeVector(euler: THREE.Euler): Vec3 {
  return [
    THREE.MathUtils.radToDeg(euler.x),
    THREE.MathUtils.radToDeg(euler.y),
    THREE.MathUtils.radToDeg(euler.z),
  ]
}

export function getBoneRotation(actor: ActorState, boneId: HumanoidBoneId): Vec3 {
  const explicitRotation = actor.humanoid_pose?.joint_rotations?.[boneId]
  if (explicitRotation) {
    return explicitRotation as Vec3
  }
  const preset = getHumanoidPosePreset(actor)
  return (HUMANOID_POSE_PRESETS[preset]?.[boneId] ?? [0, 0, 0]) as Vec3
}

export function getBoneOverride(actor: ActorState, boneId: HumanoidBoneId): Vec3 {
  return (actor.humanoid_pose?.joint_rotations?.[boneId] ?? [0, 0, 0]) as Vec3
}

export function setBoneOverride(
  jointRotations: Record<string, Vec3>,
  boneId: HumanoidBoneId,
  value: Vec3,
): Record<string, Vec3> {
  return {
    ...jointRotations,
    [boneId]: value,
  }
}

export function setIkTarget(
  targets: Record<string, Vec3>,
  targetId: IKTargetId,
  value: Vec3,
): Record<string, Vec3> {
  return {
    ...targets,
    [targetId]: value,
  }
}

function getBaseLocalRotations(actor: ActorState): Record<HumanoidBoneId, Vec3> {
  return Object.fromEntries(HUMANOID_BONE_ORDER.map((boneId) => [boneId, getBoneRotation(actor, boneId)])) as Record<HumanoidBoneId, Vec3>
}

function buildSkeletonFromLocalRotations(localRotations: Record<HumanoidBoneId, Vec3>): Map<HumanoidBoneId, HumanoidJointTransform> {
  const transforms = new Map<HumanoidBoneId, HumanoidJointTransform>()

  HUMANOID_BONES.forEach((bone) => {
    const localEuler = degreeVectorToEuler(localRotations[bone.id] ?? [0, 0, 0])
    const localQuaternion = new THREE.Quaternion().setFromEuler(localEuler)

    if (!bone.parentId) {
      transforms.set(bone.id, {
        id: bone.id,
        parentId: null,
        position: bone.offset,
        quaternion: localQuaternion,
        rotation: localRotations[bone.id] ?? [0, 0, 0],
        radius: bone.radius ?? DEFAULT_BONE_RADIUS,
      })
      return
    }

    const parent = transforms.get(bone.parentId)
    if (!parent) {
      return
    }
    const position = new THREE.Vector3(...bone.offset)
      .applyQuaternion(parent.quaternion)
      .add(new THREE.Vector3(...parent.position))
    const quaternion = parent.quaternion.clone().multiply(localQuaternion)
    transforms.set(bone.id, {
      id: bone.id,
      parentId: bone.parentId,
      position: position.toArray() as Vec3,
      quaternion,
      rotation: localRotations[bone.id] ?? [0, 0, 0],
      radius: bone.radius ?? DEFAULT_BONE_RADIUS,
    })
  })

  return transforms
}

function solveTwoBoneLocal(
  root: THREE.Vector3,
  target: THREE.Vector3,
  upperRest: THREE.Vector3,
  lowerRest: THREE.Vector3,
  bendNormal: THREE.Vector3,
) {
  const upperLength = upperRest.length()
  const lowerLength = lowerRest.length()
  const toTarget = target.clone().sub(root)
  const distance = THREE.MathUtils.clamp(toTarget.length(), 0.001, upperLength + lowerLength - 0.0001)
  const ex = toTarget.clone().normalize()
  let bend = bendNormal.clone().projectOnPlane(ex)
  if (bend.lengthSq() < 1e-6) {
    bend = new THREE.Vector3(0, 0, 1).projectOnPlane(ex)
  }
  if (bend.lengthSq() < 1e-6) {
    bend = new THREE.Vector3(1, 0, 0).projectOnPlane(ex)
  }
  bend.normalize()

  const cosAngle = THREE.MathUtils.clamp(
    (upperLength * upperLength + distance * distance - lowerLength * lowerLength) / (2 * upperLength * distance),
    -1,
    1,
  )
  const sinAngle = Math.sqrt(Math.max(0, 1 - cosAngle * cosAngle))
  const mid = root.clone()
    .add(ex.clone().multiplyScalar(cosAngle * upperLength))
    .add(bend.clone().multiplyScalar(sinAngle * upperLength))

  const upperDir = mid.clone().sub(root).normalize()
  const lowerDir = target.clone().sub(mid).normalize()

  const upperLocalQuat = new THREE.Quaternion().setFromUnitVectors(upperRest.clone().normalize(), upperDir)
  const lowerDirInUpper = lowerDir.clone().applyQuaternion(upperLocalQuat.clone().invert())
  const lowerLocalQuat = new THREE.Quaternion().setFromUnitVectors(lowerRest.clone().normalize(), lowerDirInUpper.normalize())

  return { upperLocalQuat, lowerLocalQuat }
}

function applyIkTargets(actor: ActorState, localRotations: Record<HumanoidBoneId, Vec3>): Record<HumanoidBoneId, Vec3> {
  const next = { ...localRotations }

  for (const chain of IK_CHAINS) {
    const target = actor.humanoid_pose.ik_targets[chain.targetId]
    if (!target) {
      continue
    }
    const transforms = buildSkeletonFromLocalRotations(next)
    const parent = transforms.get(chain.parentId)
    const upper = BONE_BY_ID.get(chain.upperId)
    const lower = BONE_BY_ID.get(chain.lowerId)
    const end = BONE_BY_ID.get(chain.endId)
    if (!parent || !upper || !lower || !end) {
      continue
    }

    const parentPosition = new THREE.Vector3(...parent.position)
    const parentQuaternion = parent.quaternion.clone()
    const targetInParent = new THREE.Vector3(...target)
      .sub(parentPosition)
      .applyQuaternion(parentQuaternion.clone().invert())

    const result = solveTwoBoneLocal(
      new THREE.Vector3(...upper.offset),
      targetInParent,
      new THREE.Vector3(...lower.offset),
      new THREE.Vector3(...end.offset),
      new THREE.Vector3(...chain.bendNormal),
    )

    next[chain.upperId] = eulerToDegreeVector(new THREE.Euler().setFromQuaternion(result.upperLocalQuat, 'XYZ'))
    next[chain.lowerId] = eulerToDegreeVector(new THREE.Euler().setFromQuaternion(result.lowerLocalQuat, 'XYZ'))
  }

  return next
}

export function computeHumanoidPose(actor: ActorState) {
  const baseLocalRotations = getBaseLocalRotations(actor)
  const solvedLocalRotations = applyIkTargets(actor, baseLocalRotations)
  const transforms = buildSkeletonFromLocalRotations(solvedLocalRotations)
  const joints = HUMANOID_BONE_ORDER.map((id) => transforms.get(id)).filter(Boolean) as HumanoidJointTransform[]
  const jointPositions = Object.fromEntries(joints.map((joint) => [joint.id, joint.position])) as Record<string, Vec3>
  return {
    joints,
    solvedLocalRotations,
    jointPositions,
  }
}

export function buildHumanoidSkeleton(actor: ActorState): HumanoidJointTransform[] {
  return computeHumanoidPose(actor).joints
}

export function getIkTargetPosition(actor: ActorState, targetId: IKTargetId): Vec3 {
  const target = actor.humanoid_pose.ik_targets[targetId]
  if (target) {
    return target
  }
  const derived = computeHumanoidPose(actor).jointPositions[targetId]
  return (derived ?? [0, 0, 0]) as Vec3
}

export function syncActorHumanoidPose(
  actor: ActorState,
  options?: { bakeSolvedRotations?: boolean },
): ActorState {
  const derived = computeHumanoidPose(actor)
  actor.humanoid_pose.joint_positions_3d = derived.jointPositions
  if (options?.bakeSolvedRotations) {
    actor.humanoid_pose.joint_rotations = derived.solvedLocalRotations
  }
  return actor
}
