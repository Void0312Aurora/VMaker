import socket

import pytest

from keyframe_studio.app.dev_launcher import (
    LauncherConfig,
    PROJECT_VENV_PYTHON,
    UniPoseRuntimeStatus,
    build_backend_command,
    build_comfyui_env,
    build_frontend_command,
    build_unipose_server_command,
    ensure_port_available,
    frontend_install_command,
    inspect_unipose_runtime_status,
    main,
)


def test_build_backend_command_uses_current_python():
    command = build_backend_command(LauncherConfig())
    expected_python = str(PROJECT_VENV_PYTHON) if PROJECT_VENV_PYTHON.exists() else command[0]
    assert command[0] == expected_python
    assert command[:3] == [command[0], "-m", "keyframe_studio.app.cli"]
    assert command[3:] == ["serve", "--host", "127.0.0.1", "--port", "8000"]


def test_build_backend_command_appends_reload_flag():
    command = build_backend_command(LauncherConfig(backend_reload=True))
    assert command[-1] == "--reload"


def test_build_frontend_command_sets_host_and_port():
    config = LauncherConfig(frontend_host="0.0.0.0", frontend_port=4173)
    command = build_frontend_command(config)
    assert command == ["npm", "run", "dev", "--", "--host", "0.0.0.0", "--port", "4173"]


def test_build_comfyui_env_removes_python_virtualenv_markers(monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/fake-venv")
    monkeypatch.setenv("PYTHONPATH", "/tmp/pythonpath")
    monkeypatch.setenv("PYTHONHOME", "/tmp/pythonhome")

    env = build_comfyui_env()

    assert "VIRTUAL_ENV" not in env
    assert "PYTHONPATH" not in env
    assert "PYTHONHOME" not in env


def test_frontend_install_command_prefers_npm_ci(tmp_path):
    (tmp_path / "package-lock.json").write_text("{}", encoding="utf-8")
    assert frontend_install_command(tmp_path) == ["npm", "ci"]


def test_ensure_port_available_rejects_bound_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        host, port = sock.getsockname()
        with pytest.raises(RuntimeError):
            ensure_port_available(host, port, "Test")


def test_main_returns_nonzero_when_backend_port_is_busy():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        _, port = sock.getsockname()
        assert main(["--backend-port", str(port), "--skip-frontend-install"]) == 1


def test_inspect_unipose_runtime_status_reports_fallback_without_env(monkeypatch):
    monkeypatch.delenv("KEYFRAME_STUDIO_UNIPOSE_ROOT", raising=False)
    monkeypatch.delenv("KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH", raising=False)
    monkeypatch.delenv("KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE", raising=False)
    monkeypatch.delenv("KEYFRAME_STUDIO_UNIPOSE_CONFIG", raising=False)
    status = inspect_unipose_runtime_status({})
    assert status.mode == "fallback"
    assert "KEYFRAME_STUDIO_UNIPOSE_ROOT" in status.missing_env


def test_inspect_unipose_runtime_status_reports_runtime_when_paths_exist(tmp_path):
    root = tmp_path / "UniPose"
    (root / "cache" / "unipose").mkdir(parents=True)
    (root / "cache" / "llava-v1.6-mistral-7b").mkdir(parents=True)
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "inference.py").write_text("cfg = {}", encoding="utf-8")

    env = {
        "KEYFRAME_STUDIO_UNIPOSE_ROOT": str(root),
        "KEYFRAME_STUDIO_UNIPOSE_PYTHON": "python",
        "KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH": str(root / "cache" / "unipose"),
        "KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE": str(root / "cache" / "llava-v1.6-mistral-7b"),
        "KEYFRAME_STUDIO_UNIPOSE_CONFIG": str(root / "configs" / "inference.py"),
    }
    status = inspect_unipose_runtime_status(env)
    assert status.mode == "runtime"
    assert status.missing_paths == []


def test_build_unipose_server_command_includes_gpu_residency_flags():
    status = UniPoseRuntimeStatus(
        mode="runtime",
        summary="ok",
        root_dir="/tmp/unipose",
        python_bin="python",
        model_path="/tmp/unipose/cache/unipose",
        model_base="/tmp/unipose/cache/base",
        config_path="/tmp/unipose/configs/inference.py",
        device="cuda:0",
        gpu_residency="on_demand",
        cpu_cache=True,
        missing_env=[],
        missing_paths=[],
    )
    command = build_unipose_server_command(status, port=19999)
    assert "--gpu-residency" in command
    assert "on_demand" in command
    assert "--cpu-cache" in command
    assert command[-1] == "19999"


def test_inspect_unipose_runtime_status_reads_residency_settings(tmp_path):
    root = tmp_path / "UniPose"
    (root / "cache" / "unipose").mkdir(parents=True)
    (root / "cache" / "llava-v1.6-mistral-7b").mkdir(parents=True)
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "inference.py").write_text("cfg = {}", encoding="utf-8")
    env = {
        "KEYFRAME_STUDIO_UNIPOSE_ROOT": str(root),
        "KEYFRAME_STUDIO_UNIPOSE_PYTHON": "python",
        "KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH": str(root / "cache" / "unipose"),
        "KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE": str(root / "cache" / "llava-v1.6-mistral-7b"),
        "KEYFRAME_STUDIO_UNIPOSE_CONFIG": str(root / "configs" / "inference.py"),
        "KEYFRAME_STUDIO_UNIPOSE_GPU_RESIDENCY": "on_demand",
        "KEYFRAME_STUDIO_UNIPOSE_CPU_CACHE": "1",
    }
    status = inspect_unipose_runtime_status(env)
    assert status.gpu_residency == "on_demand"
    assert status.cpu_cache is True
