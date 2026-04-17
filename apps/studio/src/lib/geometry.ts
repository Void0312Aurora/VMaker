import type { CameraSpec, KeyframeSpec, Vec3 } from '../types'

export interface ViewportSize {
  width: number
  height: number
}

export interface ProjectedPoint {
  x: number
  y: number
  depth: number
  visible: boolean
}

type Basis = {
  forward: Vec3
  right: Vec3
  up: Vec3
}

function subtract(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]
}

function norm(a: Vec3): number {
  return Math.sqrt(dot(a, a))
}

function normalize(a: Vec3): Vec3 {
  const length = Math.max(norm(a), 1e-6)
  return [a[0] / length, a[1] / length, a[2] / length]
}

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

function scale(a: Vec3, value: number): Vec3 {
  return [a[0] * value, a[1] * value, a[2] * value]
}

export function getCameraBasis(camera: CameraSpec): Basis {
  const forward = normalize(subtract(camera.look_at_3d, camera.position_3d))
  let upGuess: Vec3 = [0, 1, 0]
  if (Math.abs(dot(forward, upGuess)) > 0.98) {
    upGuess = [0, 0, 1]
  }
  const right = normalize(cross(forward, upGuess))
  const up = normalize(cross(right, forward))
  return { forward, right, up }
}

export function projectPoint(point: Vec3, camera: CameraSpec, viewport: ViewportSize): ProjectedPoint {
  const basis = getCameraBasis(camera)
  const relative = subtract(point, camera.position_3d)
  const xCam = dot(relative, basis.right)
  const yCam = dot(relative, basis.up)
  const zCam = dot(relative, basis.forward)
  if (zCam <= 0.05) {
    return { x: 0, y: 0, depth: zCam, visible: false }
  }
  const focalPx = Math.max(camera.focal_length, 1) * 12
  const x = viewport.width / 2 + (xCam / zCam) * focalPx
  const y = viewport.height / 2 - (yCam / zCam) * focalPx
  return {
    x,
    y,
    depth: zCam,
    visible: x >= 0 && x <= viewport.width && y >= 0 && y <= viewport.height,
  }
}

export function unprojectAtDepth(
  screenX: number,
  screenY: number,
  depth: number,
  camera: CameraSpec,
  viewport: ViewportSize,
): Vec3 {
  const basis = getCameraBasis(camera)
  const focalPx = Math.max(camera.focal_length, 1) * 12
  const xCam = ((screenX - viewport.width / 2) / focalPx) * depth
  const yCam = -((screenY - viewport.height / 2) / focalPx) * depth
  const world = add(
    camera.position_3d,
    add(scale(basis.forward, depth), add(scale(basis.right, xCam), scale(basis.up, yCam))),
  )
  return world
}

export function projectActor(keyframe: KeyframeSpec, viewport: ViewportSize) {
  const actor = keyframe.actor
  return {
    kind: 'actor' as const,
    id: actor.actor_id,
    state: actor,
    projected: projectPoint(actor.position_3d, keyframe.camera, viewport),
  }
}