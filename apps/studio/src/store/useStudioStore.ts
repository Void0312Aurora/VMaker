import { create } from 'zustand'

import {
  fetchPoseProviders,
  fetchSampleProject,
  generatePose,
  renderKeyframe,
} from '../lib/api'
import {
  createDefaultHumanoidPose,
  setBoneOverride,
  setIkTarget,
  syncActorHumanoidPose,
  type HumanoidBoneId,
  type IKTargetId,
} from '../lib/humanoidRig'
import type {
  PoseRuntimeMetadata,
  ProjectBundle,
  RenderResponse,
  Selection,
  Vec3,
} from '../types'

type StudioState = {
  bundle: ProjectBundle | null
  selection: Selection
  renderResponse: RenderResponse | null
  posePrompt: string
  poseSummary: string | null
  poseMetadata: PoseRuntimeMetadata | null
  poseProvider: string
  poseProviderOptions: string[]
  loading: boolean
  error: string | null
  historyPast: ProjectBundle[]
  historyFuture: ProjectBundle[]
  canUndo: boolean
  canRedo: boolean
  loadSample: () => Promise<void>
  setSelection: (selection: Selection) => void
  setPosePrompt: (prompt: string) => void
  setPoseProvider: (provider: string) => void
  generatePoseSeed: () => Promise<void>
  refinePoseSeed: () => Promise<void>
  refreshRender: () => Promise<void>
  applyExternalBundle: (bundle: ProjectBundle) => Promise<void>
  undo: () => void
  redo: () => void
  updateActorPosition: (id: string, position: Vec3) => void
  updateActorRotation: (id: string, rotation: Vec3) => void
  updateActorScale: (id: string, scale: Vec3) => void
  updateActorBoneRotation: (actorId: string, boneId: HumanoidBoneId, index: number, value: number) => void
  updateActorIkTarget: (actorId: string, targetId: IKTargetId, position: Vec3) => void
}

function historyFlags(historyPast: ProjectBundle[], historyFuture: ProjectBundle[]) {
  return {
    historyPast,
    historyFuture,
    canUndo: historyPast.length > 0,
    canRedo: historyFuture.length > 0,
  }
}

function normalizeBundle(bundle: ProjectBundle): ProjectBundle {
  if (!bundle?.keyframe?.actor) {
    throw new Error('Invalid project bundle: missing `keyframe.actor`.')
  }
  const nextBundle = structuredClone(bundle)
  syncActorHumanoidPose(nextBundle.keyframe.actor)
  return nextBundle
}

function createRenderableKeyframe(bundle: ProjectBundle) {
  const keyframe = structuredClone(bundle.keyframe)
  syncActorHumanoidPose(keyframe.actor, { bakeSolvedRotations: true })
  return keyframe
}

export const useStudioStore = create<StudioState>((set, get) => {
  const commitBundle = (
    nextBundle: ProjectBundle,
    options?: { pushHistory?: boolean; selection?: Selection },
  ) => {
    const normalized = normalizeBundle(nextBundle)
    set((state) => {
      const pushHistory = options?.pushHistory ?? true
      const historyPast = pushHistory && state.bundle ? [...state.historyPast, structuredClone(state.bundle)] : state.historyPast
      const historyFuture = pushHistory ? [] : state.historyFuture
      return {
        bundle: normalized,
        renderResponse: null,
        selection: options?.selection ?? state.selection,
        ...historyFlags(historyPast, historyFuture),
      }
    })
  }

  const mutateBundle = (mutator: (bundle: ProjectBundle) => void, options?: { selection?: Selection }) => {
    const current = get().bundle
    if (!current) {
      return
    }
    const nextBundle = structuredClone(current)
    mutator(nextBundle)
    commitBundle(nextBundle, { selection: options?.selection })
  }

  return {
    bundle: null,
    selection: { kind: 'none' },
    renderResponse: null,
    posePrompt: '',
    poseSummary: null,
    poseMetadata: null,
    poseProvider: 'unipose',
    poseProviderOptions: ['unipose', 'heuristic'],
    loading: false,
    error: null,
    historyPast: [],
    historyFuture: [],
    canUndo: false,
    canRedo: false,

    async loadSample() {
      set({ loading: true, error: null })
      try {
        const [sample, registry] = await Promise.all([
          fetchSampleProject(),
          fetchPoseProviders().catch(() => ({ default: 'unipose', providers: ['unipose', 'heuristic'] })),
        ])
        const bundle = normalizeBundle(sample)
        const actorId = bundle.keyframe.actor?.actor_id
        set((state) => ({
          bundle,
          selection: actorId ? { kind: 'actor', id: actorId } : { kind: 'none' },
          poseSummary: null,
          poseMetadata: null,
          poseProviderOptions: registry.providers,
          poseProvider: registry.providers.includes(state.poseProvider) ? state.poseProvider : registry.default,
          ...historyFlags([], []),
        }))
        await get().refreshRender()
      } catch (error) {
        set({ error: error instanceof Error ? error.message : 'Failed to load sample project.' })
      } finally {
        set({ loading: false })
      }
    },

    setSelection(selection) {
      set({ selection })
    },

    setPosePrompt(prompt) {
      set({ posePrompt: prompt })
    },

    setPoseProvider(provider) {
      set({ poseProvider: provider })
    },

    async generatePoseSeed() {
      const bundle = get().bundle
      const prompt = get().posePrompt.trim()
      const provider = get().poseProvider
      const actorId = bundle?.keyframe.actor?.actor_id
      if (!bundle || !prompt || !actorId) {
        return
      }
      set({ loading: true, error: null })
      try {
        const response = await generatePose(bundle, prompt, provider, actorId)
        commitBundle(response.bundle, { selection: { kind: 'actor', id: response.actor_id } })
        set({ poseSummary: response.summary, poseMetadata: response.metadata, poseProvider: response.provider })
        await get().refreshRender()
      } catch (error) {
        set({ error: error instanceof Error ? error.message : 'Pose model request failed.' })
      } finally {
        set({ loading: false })
      }
    },

    async refinePoseSeed() {
      const bundle = get().bundle
      const prompt = get().posePrompt.trim()
      const provider = get().poseProvider
      const actorId = bundle?.keyframe.actor?.actor_id
      if (!bundle || !prompt || !actorId) {
        return
      }
      set({ loading: true, error: null })
      try {
        const response = await generatePose(bundle, prompt, provider, actorId, 'refine')
        commitBundle(response.bundle, { selection: { kind: 'actor', id: response.actor_id } })
        set({ poseSummary: response.summary, poseMetadata: response.metadata, poseProvider: response.provider })
        await get().refreshRender()
      } catch (error) {
        set({ error: error instanceof Error ? error.message : 'Pose refine request failed.' })
      } finally {
        set({ loading: false })
      }
    },

    async refreshRender() {
      const bundle = get().bundle
      if (!bundle) return
      try {
        const renderResponse = await renderKeyframe(createRenderableKeyframe(bundle))
        set({ renderResponse })
      } catch (error) {
        set({ error: error instanceof Error ? error.message : 'Render request failed.' })
      }
    },

    async applyExternalBundle(bundle) {
      if (!bundle?.keyframe?.actor) {
        throw new Error('Cannot apply external bundle: response is missing `keyframe.actor`.')
      }
      commitBundle(bundle, { pushHistory: true })
      await get().refreshRender()
    },

    undo() {
      set((state) => {
        if (!state.bundle || state.historyPast.length === 0) {
          return state
        }
        const previous = structuredClone(state.historyPast[state.historyPast.length - 1])
        const historyPast = state.historyPast.slice(0, -1)
        const historyFuture = [structuredClone(state.bundle), ...state.historyFuture]
        return {
          bundle: previous,
          renderResponse: null,
          ...historyFlags(historyPast, historyFuture),
        }
      })
    },

    redo() {
      set((state) => {
        if (!state.bundle || state.historyFuture.length === 0) {
          return state
        }
        const [nextBundle, ...historyFuture] = state.historyFuture
        const historyPast = [...state.historyPast, structuredClone(state.bundle)]
        return {
          bundle: structuredClone(nextBundle),
          renderResponse: null,
          ...historyFlags(historyPast, historyFuture),
        }
      })
    },

    updateActorPosition(id, position) {
      mutateBundle((bundle) => {
        if (bundle.keyframe.actor.actor_id === id) {
          bundle.keyframe.actor.position_3d = position
        }
      })
    },

    updateActorRotation(id, rotation) {
      mutateBundle((bundle) => {
        if (bundle.keyframe.actor.actor_id === id) {
          bundle.keyframe.actor.rotation_3d = rotation
        }
      })
    },

    updateActorScale(id, scale) {
      mutateBundle((bundle) => {
        if (bundle.keyframe.actor.actor_id === id) {
          bundle.keyframe.actor.scale_3d = scale
        }
      })
    },

    updateActorBoneRotation(actorId, boneId, index, value) {
      mutateBundle((bundle) => {
        if (bundle.keyframe.actor.actor_id !== actorId) return
        const actor = bundle.keyframe.actor
        const current = (actor.humanoid_pose.joint_rotations[boneId] ?? [0, 0, 0]) as Vec3
        actor.humanoid_pose.source = 'manual'
        actor.humanoid_pose.joint_rotations = setBoneOverride(
          actor.humanoid_pose.joint_rotations,
          boneId,
          current.map((item, i) => (i === index ? value : item)) as Vec3,
        )
      })
    },

    updateActorIkTarget(actorId, targetId, position) {
      mutateBundle(
        (bundle) => {
          if (bundle.keyframe.actor.actor_id !== actorId) return
          const actor = bundle.keyframe.actor
          actor.humanoid_pose.source = 'ik'
          actor.humanoid_pose.ik_targets = setIkTarget(actor.humanoid_pose.ik_targets, targetId, position)
        },
        { selection: { kind: 'ik_target', actorId, targetId } },
      )
    },
  }
})
