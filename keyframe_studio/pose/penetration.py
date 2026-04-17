from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from ..models import ActorState, Vector3
from ..render.smpl_mesh import SMPLMeshUnavailable, compute_smplh_mesh_from_pose_spec


@dataclass(frozen=True, slots=True)
class CapsuleSegment:
    name: str
    start_joint: str
    end_joint: str
    radius: float
    group: str


CAPSULE_SEGMENTS: tuple[CapsuleSegment, ...] = (
    CapsuleSegment('torso_lower', 'hips', 'spine', 0.17, 'torso'),
    CapsuleSegment('torso_mid', 'spine', 'chest', 0.16, 'torso'),
    CapsuleSegment('torso_upper', 'chest', 'upperChest', 0.15, 'torso'),
    CapsuleSegment('neck', 'upperChest', 'neck', 0.07, 'torso'),
    CapsuleSegment('head', 'neck', 'head', 0.10, 'head'),
    CapsuleSegment('left_upper_arm', 'leftShoulder', 'leftUpperArm', 0.06, 'arm'),
    CapsuleSegment('left_lower_arm', 'leftUpperArm', 'leftLowerArm', 0.05, 'arm'),
    CapsuleSegment('left_hand', 'leftLowerArm', 'leftHand', 0.045, 'arm'),
    CapsuleSegment('right_upper_arm', 'rightShoulder', 'rightUpperArm', 0.06, 'arm'),
    CapsuleSegment('right_lower_arm', 'rightUpperArm', 'rightLowerArm', 0.05, 'arm'),
    CapsuleSegment('right_hand', 'rightLowerArm', 'rightHand', 0.045, 'arm'),
    CapsuleSegment('left_thigh', 'hips', 'leftUpperLeg', 0.09, 'leg'),
    CapsuleSegment('left_calf', 'leftUpperLeg', 'leftLowerLeg', 0.075, 'leg'),
    CapsuleSegment('left_foot', 'leftLowerLeg', 'leftFoot', 0.06, 'leg'),
    CapsuleSegment('right_thigh', 'hips', 'rightUpperLeg', 0.09, 'leg'),
    CapsuleSegment('right_calf', 'rightUpperLeg', 'rightLowerLeg', 0.075, 'leg'),
    CapsuleSegment('right_foot', 'rightLowerLeg', 'rightFoot', 0.06, 'leg'),
)

MONITORED_PAIRS = {
    frozenset({'torso_lower', 'left_lower_arm'}),
    frozenset({'torso_lower', 'left_hand'}),
    frozenset({'torso_lower', 'right_lower_arm'}),
    frozenset({'torso_lower', 'right_hand'}),
    frozenset({'torso_mid', 'left_lower_arm'}),
    frozenset({'torso_mid', 'left_hand'}),
    frozenset({'torso_mid', 'right_lower_arm'}),
    frozenset({'torso_mid', 'right_hand'}),
    frozenset({'torso_upper', 'left_upper_arm'}),
    frozenset({'torso_upper', 'left_lower_arm'}),
    frozenset({'torso_upper', 'left_hand'}),
    frozenset({'torso_upper', 'right_upper_arm'}),
    frozenset({'torso_upper', 'right_lower_arm'}),
    frozenset({'torso_upper', 'right_hand'}),
    frozenset({'head', 'left_lower_arm'}),
    frozenset({'head', 'left_hand'}),
    frozenset({'head', 'right_lower_arm'}),
    frozenset({'head', 'right_hand'}),
    frozenset({'left_lower_arm', 'right_lower_arm'}),
    frozenset({'left_lower_arm', 'right_hand'}),
    frozenset({'left_hand', 'right_lower_arm'}),
    frozenset({'left_hand', 'right_hand'}),
    frozenset({'left_thigh', 'right_thigh'}),
    frozenset({'left_calf', 'right_thigh'}),
    frozenset({'left_thigh', 'right_calf'}),
    frozenset({'left_calf', 'right_calf'}),
    frozenset({'left_foot', 'right_calf'}),
    frozenset({'left_calf', 'right_foot'}),
    frozenset({'left_foot', 'right_foot'}),
}


def build_penetration_report(actor: ActorState) -> dict[str, object]:
    joints, source, mesh_error = _load_joint_map(actor)
    capsules = _build_capsules(joints)
    pairs = []
    for index, first in enumerate(capsules):
        for second in capsules[index + 1:]:
            if _should_ignore_pair(first, second):
                continue
            distance = _segment_distance(first['start'], first['end'], second['start'], second['end'])
            radius_sum = first['radius'] + second['radius']
            clearance = distance - radius_sum
            overlap = max(0.0, -clearance)
            pairs.append({
                'pair': [first['name'], second['name']],
                'distance': round(distance, 6),
                'radius_sum': round(radius_sum, 6),
                'clearance': round(clearance, 6),
                'overlap': round(overlap, 6),
                'groups': [first['group'], second['group']],
            })
    pairs.sort(key=lambda item: (item['clearance'], -item['overlap']))
    collisions = [item for item in pairs if float(item['overlap']) > 0]
    summary = {
        'joint_source': source,
        'joint_count': len(joints),
        'capsule_count': len(capsules),
        'pair_count': len(pairs),
        'collision_count': len(collisions),
        'min_clearance': round(float(min((item['clearance'] for item in pairs), default=0.0)), 6),
        'max_overlap': round(float(max((item['overlap'] for item in pairs), default=0.0)), 6),
        'mesh_error': mesh_error,
        'worst_pair': pairs[0] if pairs else None,
    }
    return {
        'summary': summary,
        'capsules': [{
            'name': capsule['name'],
            'group': capsule['group'],
            'radius': capsule['radius'],
            'start_joint': capsule['start_joint'],
            'end_joint': capsule['end_joint'],
            'start': [round(float(v), 6) for v in capsule['start']],
            'end': [round(float(v), 6) for v in capsule['end']],
        } for capsule in capsules],
        'collisions': collisions[:24],
        'all_pairs': pairs,
    }


def save_penetration_report(report: dict[str, object], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return destination


def _load_joint_map(actor: ActorState) -> tuple[dict[str, Vector3], str, str | None]:
    try:
        mesh = compute_smplh_mesh_from_pose_spec(actor.humanoid_pose)
        if mesh.joints:
            return mesh.joints, 'smplh_mesh_joints', None
    except (SMPLMeshUnavailable, FileNotFoundError, ImportError, ValueError) as error:
        if actor.humanoid_pose.joint_positions_3d:
            return actor.humanoid_pose.joint_positions_3d, 'pose_joint_positions_fallback', str(error)
        raise
    if actor.humanoid_pose.joint_positions_3d:
        return actor.humanoid_pose.joint_positions_3d, 'pose_joint_positions_fallback', None
    return {}, 'empty', None


def _build_capsules(joints: dict[str, Vector3]) -> list[dict[str, object]]:
    capsules: list[dict[str, object]] = []
    for segment in CAPSULE_SEGMENTS:
        start = joints.get(segment.start_joint)
        end = joints.get(segment.end_joint)
        if start is None or end is None:
            continue
        capsules.append({
            'name': segment.name,
            'group': segment.group,
            'radius': segment.radius,
            'start_joint': segment.start_joint,
            'end_joint': segment.end_joint,
            'start': np.asarray(start, dtype=np.float64),
            'end': np.asarray(end, dtype=np.float64),
        })
    return capsules


def _should_ignore_pair(first: dict[str, object], second: dict[str, object]) -> bool:
    pair = frozenset({str(first['name']), str(second['name'])})
    if pair not in MONITORED_PAIRS:
        return True
    joints_first = {str(first['start_joint']), str(first['end_joint'])}
    joints_second = {str(second['start_joint']), str(second['end_joint'])}
    if joints_first & joints_second:
        return True
    return False


def _segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    small = 1e-8
    D = a * c - b * b
    sN = 0.0
    sD = D
    tN = 0.0
    tD = D

    if D < small:
        sN = 0.0
        sD = 1.0
        tN = e
        tD = c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a

    sc = 0.0 if abs(sN) < small else sN / sD
    tc = 0.0 if abs(tN) < small else tN / tD
    dP = w + (sc * u) - (tc * v)
    return math.sqrt(float(np.dot(dP, dP)))
