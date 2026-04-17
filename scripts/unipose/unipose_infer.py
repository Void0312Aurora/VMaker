from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from keyframe_studio.pose_providers.unipose_runtime import (
    extract_unipose_root_orientation_axis_angle,
    normalize_unipose_body_pose,
)

UNIPOSE_SMPLH_JOINT_ORDER = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

UNIPOSE_TO_CANONICAL = {
    "pelvis": "hips",
    "left_hip": "leftUpperLeg",
    "right_hip": "rightUpperLeg",
    "spine1": "spine",
    "left_knee": "leftLowerLeg",
    "right_knee": "rightLowerLeg",
    "spine2": "chest",
    "left_ankle": "leftFoot",
    "right_ankle": "rightFoot",
    "spine3": "upperChest",
    "left_foot": "leftToes",
    "right_foot": "rightToes",
    "neck": "neck",
    "left_collar": "leftShoulder",
    "right_collar": "rightShoulder",
    "head": "head",
    "left_shoulder": "leftUpperArm",
    "right_shoulder": "rightUpperArm",
    "left_elbow": "leftLowerArm",
    "right_elbow": "rightLowerArm",
    "left_wrist": "leftHand",
    "right_wrist": "rightHand",
}


def _patch_numpy_legacy_aliases() -> None:
    legacy_aliases = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for name, value in legacy_aliases.items():
        if not hasattr(np, name):
            setattr(np, name, value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unipose-root", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--pose-a-rotmat")
    parser.add_argument("--pose-b-rotmat")
    args = parser.parse_args()

    root_dir = os.path.abspath(args.unipose_root)
    os.chdir(root_dir)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    _patch_numpy_legacy_aliases()

    from inference import hmr_transform, load_pretrained_model  # type: ignore
    from llava import conversation as conversation_lib  # type: ignore
    from posegpt.models.posegpt import PoseGPTModel  # type: ignore
    import posegpt.models.pose_vqvae as pose_vqvae_module  # type: ignore
    from posegpt.utils import Config  # type: ignore

    used_dummy_hmr = _configure_dummy_hmr_if_needed(PoseGPTModel, root_dir=root_dir, image_paths=args.image)
    used_dummy_body_model = _configure_dummy_smplh_if_needed(pose_vqvae_module, root_dir=root_dir)

    config = Config.fromfile(args.config)
    local_rank = 0
    if args.device.startswith("cuda:") and torch.cuda.is_available():
        try:
            local_rank = int(args.device.split(":")[1])
        except (IndexError, ValueError):
            local_rank = 0
        device = f"cuda:{local_rank}"
        torch_dtype = torch.bfloat16
    else:
        device = "cpu"
        torch_dtype = torch.float32

    conversation_lib.default_conversation = conversation_lib.conv_templates["mistral_instruct"]
    model, image_processor = load_pretrained_model(
        config,
        args.model_path,
        args.model_base,
        torch_dtype=torch_dtype,
        device_map={"": local_rank} if device.startswith("cuda") else "cpu",
        **config,
    )
    hmr_image_processor = hmr_transform(n_px=256)

    image_a = torch.zeros((3, 336, 336))
    image_b = torch.zeros((3, 336, 336))
    hmr_image_a = torch.zeros((3, 256, 256))
    hmr_image_b = torch.zeros((3, 256, 256))

    image_paths = list(args.image[:2])
    if image_paths:
        image_a = _load_image_tensor(image_paths[0], image_processor)
        hmr_image_a = hmr_image_processor(Image.open(image_paths[0]))
    if len(image_paths) > 1:
        image_b = _load_image_tensor(image_paths[1], image_processor)
        hmr_image_b = hmr_image_processor(Image.open(image_paths[1]))

    body_pose_a_rotmat = torch.zeros((22, 3, 3))
    body_pose_b_rotmat = torch.zeros((22, 3, 3))
    if args.pose_a_rotmat:
        body_pose_a_rotmat = torch.from_numpy(np.load(args.pose_a_rotmat)).to(torch.float32)
    if args.pose_b_rotmat:
        body_pose_b_rotmat = torch.from_numpy(np.load(args.pose_b_rotmat)).to(torch.float32)

    batch = dict(
        body_poseA_rotmat=body_pose_a_rotmat.to(torch_dtype).to(device).unsqueeze(0),
        body_poseB_rotmat=body_pose_b_rotmat.to(torch_dtype).to(device).unsqueeze(0),
        images=torch.stack([image_a, image_b], dim=0).to(torch_dtype).to(device),
        hmr_images=torch.stack([hmr_image_a, hmr_image_b], dim=0).to(torch_dtype).to(device),
        tasks=[{"input": args.prompt}],
        caption=[""],
    )

    with torch.no_grad():
        output = model.evaluate(**batch)

    text = output.get("text")
    body_pose = output.get("body_pose")
    if body_pose is not None:
        body_pose = body_pose.to(torch.float32).cpu().numpy()

    provider_joint_positions_raw = None
    provider_joint_positions_normalized = None
    normalized_body_pose = None
    root_orientation_axis_angle = None
    if body_pose is not None:
        normalized_body_pose = normalize_unipose_body_pose(body_pose)
        root_orientation_axis_angle = extract_unipose_root_orientation_axis_angle(body_pose)
    if body_pose is not None and not used_dummy_body_model:
        provider_joint_positions_raw = _compute_body_joints_from_body_pose(
            body_pose=body_pose,
            root_dir=root_dir,
        )
        provider_joint_positions_normalized = _compute_body_joints_from_body_pose(
            body_pose=normalized_body_pose,
            root_dir=root_dir,
        )

    payload = {
        "text": text[0] if text else None,
        "body_pose_axis_angle": body_pose.tolist() if body_pose is not None else None,
        "body_pose_axis_angle_normalized": normalized_body_pose.tolist() if normalized_body_pose is not None else None,
        "body_joints_3d": provider_joint_positions_normalized,
        "body_joints_3d_raw": provider_joint_positions_raw,
        "body_joints_3d_normalized": provider_joint_positions_normalized,
        "root_orientation_axis_angle": root_orientation_axis_angle,
        "prompt": args.prompt,
        "images": image_paths,
        "pose_a_rotmat_path": args.pose_a_rotmat,
        "pose_b_rotmat_path": args.pose_b_rotmat,
        "device": device,
        "used_dummy_hmr": used_dummy_hmr,
        "used_dummy_body_model": used_dummy_body_model,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def _load_image_tensor(path: str, image_processor: object) -> torch.Tensor:
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]


def _configure_dummy_hmr_if_needed(model_cls: type[object], *, root_dir: str, image_paths: list[str]) -> bool:
    checkpoint = os.path.join(root_dir, "cache", "tokenhmr_model.ckpt")
    if os.path.exists(checkpoint):
        return False
    if image_paths:
        raise FileNotFoundError(
            "tokenhmr_model.ckpt is missing; image-conditioned UniPose inference cannot start without it."
        )

    class DummyHMRBackbone(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch = int(x.shape[0])
            return torch.zeros((batch, 1280, 16, 12), dtype=x.dtype, device=x.device)

    def load_hmr_vit_backbone(self, hmr_vit_ckp_path: str, **kwargs: object) -> None:  # type: ignore[override]
        backbone = DummyHMRBackbone()
        backbone.eval()
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        self.hmr_vit_backbone = backbone

    model_cls.load_hmr_vit_backbone = load_hmr_vit_backbone  # type: ignore[attr-defined]
    print(
        "[warn] tokenhmr_model.ckpt is missing; using zero-feature dummy HMR backbone for text-only inference.",
        file=sys.stderr,
        flush=True,
    )
    return True


def _configure_dummy_smplh_if_needed(module: object, *, root_dir: str) -> bool:
    checkpoint = os.path.join(root_dir, "cache", "smpl_models", "smplh", "SMPLH_NEUTRAL.npz")
    if os.path.exists(checkpoint):
        return False

    class DummyBodyOutput:
        def __init__(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
            self.v = torch.zeros((batch_size, 1, 3), device=device, dtype=dtype)
            self.Jtr = torch.zeros((batch_size, 22, 3), device=device, dtype=dtype)

    class DummyBodyModel(nn.Module):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__()
            self.f = np.zeros((0, 3), dtype=np.int32)

        def forward(self, root_orient: torch.Tensor, pose_body: torch.Tensor) -> DummyBodyOutput:
            return DummyBodyOutput(
                batch_size=int(root_orient.shape[0]),
                device=root_orient.device,
                dtype=root_orient.dtype,
            )

        __call__ = forward

    module.BodyModel = DummyBodyModel  # type: ignore[attr-defined]
    print(
        "[warn] SMPLH_NEUTRAL.npz is missing; using dummy BodyModel for text-only inference.",
        file=sys.stderr,
        flush=True,
    )
    return True


def _compute_body_joints_from_body_pose(*, body_pose: np.ndarray, root_dir: str) -> dict[str, list[float]]:
    try:
        from posegpt.utils import BodyModel  # type: ignore
    except Exception:
        class DummyBodyOutput:
            def __init__(self, batch_size: int) -> None:
                self.Jtr = torch.zeros((batch_size, 22, 3), dtype=torch.float64)

        class BodyModel(nn.Module):  # type: ignore[no-redef]
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__()

            def forward(self, pose_body: torch.Tensor, root_orient: torch.Tensor) -> DummyBodyOutput:
                return DummyBodyOutput(int(root_orient.shape[0]))

            __call__ = forward

    smplh_path = Path(root_dir) / "cache" / "smpl_models" / "smplh" / "SMPLH_NEUTRAL.npz"
    pose = np.asarray(body_pose, dtype=np.float64)
    if pose.ndim == 3 and pose.shape[0] == 1:
        pose = pose[0]
    if pose.ndim == 2 and pose.shape == (1, 66):
        pose = pose.reshape(66)
    if pose.ndim == 2 and pose.shape == (22, 3):
        pose = pose.reshape(66)
    if pose.ndim != 1 or pose.size != 66:
        raise ValueError(f"Unsupported body pose shape for BodyModel conversion: {pose.shape}")

    pose_tensor = torch.from_numpy(pose).to(torch.float64)
    root_orient = pose_tensor[:3].reshape(1, 3)
    pose_body = pose_tensor[3:66].reshape(1, 63)

    body_model = BodyModel(str(smplh_path), dtype=torch.float64)
    output = body_model.forward(pose_body=pose_body, root_orient=root_orient)
    joints = output.Jtr[0, :22].detach().cpu().numpy()
    return {
        UNIPOSE_TO_CANONICAL[joint_name]: [round(float(value), 6) for value in joint]
        for joint_name, joint in zip(UNIPOSE_SMPLH_JOINT_ORDER, joints, strict=True)
        if joint_name in UNIPOSE_TO_CANONICAL
    }


if __name__ == "__main__":
    raise SystemExit(main())
