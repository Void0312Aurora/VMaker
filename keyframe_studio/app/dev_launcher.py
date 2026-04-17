from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

from ..comfy.client import ResolvedComfyUIConfig, ping_comfyui, resolve_comfyui_config

ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT_DIR / "apps" / "studio"
LOG_DIR = ROOT_DIR / "outputs" / "dev_logs"
THIRD_PARTY_UNIPOSE_DIR = ROOT_DIR / "third_party" / "UniPose"
PROJECT_VENV_PYTHON = ROOT_DIR / ".venv" / "bin" / "python"


class LauncherError(RuntimeError):
    pass


@dataclass(slots=True)
class LauncherConfig:
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    frontend_host: str = "127.0.0.1"
    frontend_port: int = 5173
    startup_timeout: float = 30.0
    backend_reload: bool = False
    skip_frontend_install: bool = False
    force_frontend_install: bool = False
    require_unipose_runtime: bool = False


@dataclass(slots=True)
class ManagedProcess:
    name: str
    process: subprocess.Popen[str]
    thread: threading.Thread
    log_handle: TextIO
    log_path: Path


@dataclass(slots=True)
class UniPoseRuntimeStatus:
    mode: str
    summary: str
    root_dir: str | None
    python_bin: str | None
    model_path: str | None
    model_base: str | None
    config_path: str | None
    device: str | None
    gpu_residency: str
    cpu_cache: bool
    missing_env: list[str]
    missing_paths: list[str]

    @property
    def is_ready(self) -> bool:
        return self.mode == "runtime"

    def as_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "summary": self.summary,
            "root_dir": self.root_dir,
            "python_bin": self.python_bin,
            "model_path": self.model_path,
            "model_base": self.model_base,
            "config_path": self.config_path,
            "device": self.device,
            "gpu_residency": self.gpu_residency,
            "cpu_cache": self.cpu_cache,
            "missing_env": self.missing_env,
            "missing_paths": self.missing_paths,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="keyframe-studio-dev",
        description="Start the Keyframe Studio backend and frontend in one command.",
    )
    parser.add_argument("--backend-host", default="127.0.0.1")
    parser.add_argument("--backend-port", type=int, default=8000)
    parser.add_argument("--frontend-host", default="127.0.0.1")
    parser.add_argument("--frontend-port", type=int, default=5173)
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    parser.add_argument("--backend-reload", action="store_true")
    parser.add_argument("--skip-frontend-install", action="store_true")
    parser.add_argument("--force-frontend-install", action="store_true")
    parser.add_argument(
        "--require-unipose-runtime",
        action="store_true",
        help="Fail startup if UniPose runtime is not configured and ready.",
    )
    return parser


def build_unipose_server_command(status: "UniPoseRuntimeStatus", port: int = 18765) -> list[str]:
    return [
        status.python_bin,
        str(ROOT_DIR / "scripts" / "unipose" / "unipose_server.py"),
        "--unipose-root", status.root_dir,
        "--model-path", status.model_path,
        "--model-base", status.model_base,
        "--config", status.config_path,
        "--device", status.device or "cuda:0",
        "--gpu-residency", status.gpu_residency,
        *( ["--cpu-cache"] if status.cpu_cache else ["--no-cpu-cache"] ),
        "--port", str(port),
    ]


def wait_for_port_open(host: str, port: int, timeout: float, process: "subprocess.Popen[str]") -> bool:
    """Return True once TCP connection to host:port succeeds, False on timeout/exit."""
    import socket as _socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            try:
                s.connect((host, port))
                return True
            except (ConnectionRefusedError, _socket.timeout, OSError):
                pass
        time.sleep(0.3)
    return False


def build_backend_command(config: LauncherConfig) -> list[str]:
    python_bin = str(PROJECT_VENV_PYTHON) if PROJECT_VENV_PYTHON.exists() else sys.executable
    command = [
        python_bin,
        "-m",
        "keyframe_studio.app.cli",
        "serve",
        "--host",
        config.backend_host,
        "--port",
        str(config.backend_port),
    ]
    if config.backend_reload:
        command.append("--reload")
    return command


def build_frontend_command(config: LauncherConfig) -> list[str]:
    return [
        "npm",
        "run",
        "dev",
        "--",
        "--host",
        config.frontend_host,
        "--port",
        str(config.frontend_port),
    ]


def build_comfyui_command(config: ResolvedComfyUIConfig) -> list[str]:
    parsed = urlparse(config.base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8188
    root_dir = Path(config.root_dir).expanduser().resolve()
    main_py = root_dir / "main.py"
    if not main_py.exists():
        raise LauncherError(f"ComfyUI entrypoint not found: {main_py}")

    if config.conda_env:
        python_bin = resolve_conda_env_python(config.conda_env)
        return [
            python_bin,
            "main.py",
            "--listen",
            host,
            "--port",
            str(port),
            "--disable-auto-launch",
            "--normalvram",
        ]

    return [
        sys.executable,
        "main.py",
        "--listen",
        host,
        "--port",
        str(port),
        "--disable-auto-launch",
        "--normalvram",
    ]


def resolve_conda_env_python(env_name: str) -> str:
    conda_bin = shutil.which("conda")
    if not conda_bin:
        raise LauncherError("ComfyUI config requires conda, but `conda` is not available in PATH.")

    completed = subprocess.run(
        [
            conda_bin,
            "run",
            "--no-capture-output",
            "-n",
            env_name,
            "python",
            "-c",
            "import sys; print(sys.executable)",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        raise LauncherError(
            f"Failed to resolve python for conda env `{env_name}`: "
            f"{completed.stderr.strip() or completed.stdout.strip() or completed.returncode}"
        )

    python_bin = completed.stdout.strip().splitlines()[-1].strip()
    if not python_bin or not Path(python_bin).exists():
        raise LauncherError(f"Resolved python for conda env `{env_name}` is invalid: {python_bin!r}")
    return python_bin


def build_comfyui_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)
    return env


def frontend_install_command(frontend_dir: Path) -> list[str]:
    if (frontend_dir / "package-lock.json").exists():
        return ["npm", "ci"]
    return ["npm", "install"]


def ensure_port_available(host: str, port: int, service_name: str) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise LauncherError(f"{service_name} port {host}:{port} is unavailable: {exc}") from exc


def ensure_command_available(command: str) -> None:
    if shutil.which(command):
        return
    raise LauncherError(f"Required command not found in PATH: {command}")


def maybe_install_frontend_dependencies(config: LauncherConfig) -> None:
    if config.skip_frontend_install and config.force_frontend_install:
        raise LauncherError("Choose either --skip-frontend-install or --force-frontend-install, not both.")

    if config.skip_frontend_install:
        return

    node_modules_dir = FRONTEND_DIR / "node_modules"
    should_install = config.force_frontend_install or not node_modules_dir.exists()
    if not should_install:
        return

    command = frontend_install_command(FRONTEND_DIR)
    print(f"[launcher] Installing frontend dependencies with: {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=FRONTEND_DIR)
    if completed.returncode != 0:
        raise LauncherError(f"Frontend dependency installation failed with code {completed.returncode}.")


def preflight_checks(config: LauncherConfig) -> None:
    if not FRONTEND_DIR.exists():
        raise LauncherError(f"Frontend directory not found: {FRONTEND_DIR}")

    ensure_command_available("npm")
    ensure_port_available(config.backend_host, config.backend_port, "Backend")
    ensure_port_available(config.frontend_host, config.frontend_port, "Frontend")


UNIPOSE_SETUP_STATUS_PATH = ROOT_DIR / "outputs" / "unipose_setup_status.json"


def _auto_inject_unipose_env() -> None:
    """If KEYFRAME_STUDIO_UNIPOSE_ROOT is not set, try to derive all required
    env vars from the persisted unipose_setup_status.json written by the setup
    script.  Only injects vars that are not already present in os.environ.
    """
    if os.environ.get("KEYFRAME_STUDIO_UNIPOSE_ROOT"):
        return  # already configured, nothing to do

    if not UNIPOSE_SETUP_STATUS_PATH.exists():
        return  # setup was never run

    try:
        import json as _json  # noqa: PLC0415
        with UNIPOSE_SETUP_STATUS_PATH.open("r", encoding="utf-8") as fh:
            status = _json.load(fh)
    except Exception:  # noqa: BLE001
        return  # corrupt file, skip silently

    root = status.get("unipose_root")
    python_bin = status.get("venv_python")

    if not root or not Path(root).exists():
        return

    root_path = Path(root)
    defaults: dict[str, str] = {
        "KEYFRAME_STUDIO_UNIPOSE_ROOT": str(root_path),
        "KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH": str(root_path / "cache" / "unipose"),
        "KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE": str(root_path / "cache" / "llava-v1.6-mistral-7b"),
        "KEYFRAME_STUDIO_UNIPOSE_CONFIG": str(root_path / "configs" / "inference.py"),
    }
    if python_bin:
        defaults["KEYFRAME_STUDIO_UNIPOSE_PYTHON"] = python_bin
    # Ensure server port env-var is present so unipose_runtime can find the server
    defaults["KEYFRAME_STUDIO_UNIPOSE_SERVER_PORT"] = "18765"
    defaults["KEYFRAME_STUDIO_UNIPOSE_GPU_RESIDENCY"] = "on_demand"
    defaults["KEYFRAME_STUDIO_UNIPOSE_CPU_CACHE"] = "1"

    for key, value in defaults.items():
        if not os.environ.get(key):
            os.environ[key] = value
            print(f"[launcher] Auto-injected {key}={value}", flush=True)


def inspect_unipose_runtime_status(env: dict[str, str] | None = None) -> UniPoseRuntimeStatus:
    current_env = os.environ if env is None else env
    root_dir = current_env.get("KEYFRAME_STUDIO_UNIPOSE_ROOT")
    python_bin = current_env.get("KEYFRAME_STUDIO_UNIPOSE_PYTHON", sys.executable)
    model_path = current_env.get("KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH")
    model_base = current_env.get("KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE")
    config_path = current_env.get("KEYFRAME_STUDIO_UNIPOSE_CONFIG")
    device = current_env.get("KEYFRAME_STUDIO_UNIPOSE_DEVICE", "cuda:0")

    if not root_dir:
        missing_env = [
            "KEYFRAME_STUDIO_UNIPOSE_ROOT",
            "KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH",
            "KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE",
            "KEYFRAME_STUDIO_UNIPOSE_CONFIG",
        ]
        summary = (
            "UniPose runtime env vars are not exported. Backend will use heuristic fallback."
            if not THIRD_PARTY_UNIPOSE_DIR.exists()
            else "UniPose checkout exists, but runtime env vars are not exported. Backend will use heuristic fallback."
        )
        return UniPoseRuntimeStatus(
            mode="fallback",
            summary=summary,
            root_dir=None,
            python_bin=python_bin,
            model_path=None,
            model_base=None,
            config_path=None,
            device=device,
            gpu_residency=current_env.get("KEYFRAME_STUDIO_UNIPOSE_GPU_RESIDENCY", "on_demand"),
            cpu_cache=current_env.get("KEYFRAME_STUDIO_UNIPOSE_CPU_CACHE", "1") != "0",
            missing_env=missing_env,
            missing_paths=[],
        )

    root_path = Path(root_dir).expanduser().resolve()
    model_path_value = model_path or str(root_path / "cache" / "unipose")
    model_base_value = model_base or str(root_path / "cache" / "llava-v1.6-mistral-7b")
    config_path_value = config_path or str(root_path / "configs" / "inference.py")

    missing_paths: list[str] = []
    path_checks = {
        "KEYFRAME_STUDIO_UNIPOSE_ROOT": root_path,
        "KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH": Path(model_path_value).expanduser(),
        "KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE": Path(model_base_value).expanduser(),
        "KEYFRAME_STUDIO_UNIPOSE_CONFIG": Path(config_path_value).expanduser(),
    }
    for name, path in path_checks.items():
        if not path.exists():
            missing_paths.append(f"{name}={path}")

    if not (Path(python_bin).exists() or shutil.which(python_bin) is not None):
        missing_paths.append(f"KEYFRAME_STUDIO_UNIPOSE_PYTHON={python_bin}")

    mode = "runtime" if not missing_paths else "fallback"
    summary = (
        "UniPose runtime is configured and ready."
        if mode == "runtime"
        else "UniPose env vars are present, but required runtime paths are missing. Backend will use heuristic fallback."
    )
    return UniPoseRuntimeStatus(
        mode=mode,
        summary=summary,
        root_dir=str(root_path),
        python_bin=python_bin,
        model_path=model_path_value,
        model_base=model_base_value,
        config_path=config_path_value,
        device=device,
        gpu_residency=current_env.get("KEYFRAME_STUDIO_UNIPOSE_GPU_RESIDENCY", "on_demand"),
        cpu_cache=current_env.get("KEYFRAME_STUDIO_UNIPOSE_CPU_CACHE", "1") != "0",
        missing_env=[],
        missing_paths=missing_paths,
    )


def write_unipose_runtime_status(status: UniPoseRuntimeStatus) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = LOG_DIR / "unipose_runtime_status.json"
    output_path.write_text(json.dumps(status.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def print_unipose_runtime_status(status: UniPoseRuntimeStatus, output_path: Path) -> None:
    print(f"[launcher] UniPose mode: {status.mode}", flush=True)
    print(f"[launcher] UniPose summary: {status.summary}", flush=True)
    if status.root_dir:
        print(f"[launcher] UniPose root: {status.root_dir}", flush=True)
    if status.device:
        print(f"[launcher] UniPose device: {status.device}", flush=True)
    print(f"[launcher] UniPose GPU residency: {status.gpu_residency}", flush=True)
    print(f"[launcher] UniPose CPU cache: {status.cpu_cache}", flush=True)
    if status.missing_env:
        print(f"[launcher] UniPose missing env: {', '.join(status.missing_env)}", flush=True)
    if status.missing_paths:
        print("[launcher] UniPose missing paths:", flush=True)
        for item in status.missing_paths:
            print(f"[launcher]   - {item}", flush=True)
    print(f"[launcher] UniPose status log: {output_path}", flush=True)


def wait_for_http_ready(
    url: str,
    timeout: float,
    process: subprocess.Popen[str],
    service_name: str,
    log_path: Path,
) -> None:
    deadline = time.time() + timeout
    last_error = "not ready"
    while time.time() < deadline:
        code = process.poll()
        if code is not None:
            raise LauncherError(
                f"{service_name} exited during startup with code {code}. Check {log_path}."
            )

        try:
            with urlopen(url, timeout=2) as response:
                if 200 <= response.status < 500:
                    return
        except URLError as exc:
            last_error = str(exc.reason)
        time.sleep(0.5)

    raise LauncherError(
        f"{service_name} did not become ready within {timeout:.1f}s ({last_error}). "
        f"Check {log_path}."
    )


def start_process(
    name: str,
    command: list[str],
    cwd: Path,
    env: dict[str, str] | None = None,
) -> ManagedProcess:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}.log"
    log_handle = log_path.open("w", encoding="utf-8")

    popen_kwargs = {
        "cwd": cwd,
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }

    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["preexec_fn"] = os.setsid

    process = subprocess.Popen(command, **popen_kwargs)
    thread = threading.Thread(
        target=_pump_process_output,
        args=(name, process, log_handle),
        daemon=True,
    )
    thread.start()
    return ManagedProcess(
        name=name,
        process=process,
        thread=thread,
        log_handle=log_handle,
        log_path=log_path,
    )


def stop_process(managed: ManagedProcess) -> None:
    process = managed.process
    if process.poll() is None:
        if os.name == "nt":
            process.terminate()
        else:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                process.kill()
            else:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)

    managed.thread.join(timeout=1)
    managed.log_handle.close()


def run_launcher(config: LauncherConfig) -> int:
    backend = None
    frontend = None
    unipose_server = None
    comfyui = None
    shutdown_event = threading.Event()
    original_handlers: dict[int, signal.Handlers] = {}

    def handle_shutdown(signum: int, _frame: object) -> None:
        print(f"[launcher] Received signal {signum}, stopping services...", flush=True)
        shutdown_event.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        original_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, handle_shutdown)

    try:
        preflight_checks(config)
        maybe_install_frontend_dependencies(config)
        _auto_inject_unipose_env()
        unipose_status = inspect_unipose_runtime_status()
        status_log_path = write_unipose_runtime_status(unipose_status)
        print_unipose_runtime_status(unipose_status, status_log_path)
        if config.require_unipose_runtime and not unipose_status.is_ready:
            raise LauncherError(
                "UniPose runtime is required but not ready. "
                f"See {status_log_path}."
            )

        if unipose_status.is_ready:
            server_port = int(os.environ.get("KEYFRAME_STUDIO_UNIPOSE_SERVER_PORT", "18765"))
            unipose_server = start_process(
                name="unipose_server",
                command=build_unipose_server_command(unipose_status, port=server_port),
                cwd=ROOT_DIR,
            )
            port_open = wait_for_port_open("127.0.0.1", server_port, timeout=15.0, process=unipose_server.process)
            if port_open:
                print(
                    f"[launcher] UniPose server HTTP socket open on port {server_port}"
                    " (model loading in background — first inference will wait)",
                    flush=True,
                )
            else:
                print(
                    f"[launcher] WARNING: UniPose server did not open port {server_port} within 15 s."
                    " UniPose inference will be unavailable; set_actor_pose_preset still works.",
                    flush=True,
                )

        comfy_config = resolve_comfyui_config()
        if ping_comfyui(comfy_config.base_url):
            print(f"[launcher] ComfyUI already online at {comfy_config.base_url}", flush=True)
        else:
            comfy_command = build_comfyui_command(comfy_config)
            print(f"[launcher] ComfyUI command: {' '.join(comfy_command)}", flush=True)
            comfyui = start_process(
                name="comfyui",
                command=comfy_command,
                cwd=Path(comfy_config.root_dir).expanduser().resolve(),
                env=build_comfyui_env(),
            )
            wait_for_http_ready(
                url=f"{comfy_config.base_url}/system_stats",
                timeout=max(config.startup_timeout, 45.0),
                process=comfyui.process,
                service_name="ComfyUI",
                log_path=comfyui.log_path,
            )
            print(f"[launcher] ComfyUI online at {comfy_config.base_url}", flush=True)

        backend = start_process(
            name="backend",
            command=build_backend_command(config),
            cwd=ROOT_DIR,
        )
        wait_for_http_ready(
            url=f"http://{config.backend_host}:{config.backend_port}/health",
            timeout=config.startup_timeout,
            process=backend.process,
            service_name="Backend",
            log_path=backend.log_path,
        )

        frontend_env = os.environ.copy()
        frontend_env["VITE_API_BASE_URL"] = f"http://{config.backend_host}:{config.backend_port}"
        frontend = start_process(
            name="frontend",
            command=build_frontend_command(config),
            cwd=FRONTEND_DIR,
            env=frontend_env,
        )
        wait_for_http_ready(
            url=f"http://{config.frontend_host}:{config.frontend_port}",
            timeout=config.startup_timeout,
            process=frontend.process,
            service_name="Frontend",
            log_path=frontend.log_path,
        )

        print(
            "[launcher] Ready\n"
            f"  frontend: http://{config.frontend_host}:{config.frontend_port}\n"
            f"  backend:  http://{config.backend_host}:{config.backend_port}\n"
            f"  logs:     {LOG_DIR}",
            flush=True,
        )

        while not shutdown_event.is_set():
            if backend.process.poll() is not None:
                raise LauncherError(
                    f"Backend exited unexpectedly with code {backend.process.returncode}. "
                    f"Check {backend.log_path}."
                )
            if frontend.process.poll() is not None:
                raise LauncherError(
                    f"Frontend exited unexpectedly with code {frontend.process.returncode}. "
                    f"Check {frontend.log_path}."
                )
            if comfyui is not None and comfyui.process.poll() is not None:
                raise LauncherError(
                    f"ComfyUI exited unexpectedly with code {comfyui.process.returncode}. "
                    f"Check {comfyui.log_path}."
                )
            time.sleep(0.5)

        return 0
    except LauncherError as exc:
        print(f"[launcher] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        for signum, handler in original_handlers.items():
            signal.signal(signum, handler)
        if frontend is not None:
            stop_process(frontend)
        if backend is not None:
            stop_process(backend)
        if comfyui is not None:
            stop_process(comfyui)
        if unipose_server is not None:
            stop_process(unipose_server)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = LauncherConfig(
        backend_host=args.backend_host,
        backend_port=args.backend_port,
        frontend_host=args.frontend_host,
        frontend_port=args.frontend_port,
        startup_timeout=args.startup_timeout,
        backend_reload=args.backend_reload,
        skip_frontend_install=args.skip_frontend_install,
        force_frontend_install=args.force_frontend_install,
        require_unipose_runtime=args.require_unipose_runtime,
    )
    return run_launcher(config)


def _pump_process_output(name: str, process: subprocess.Popen[str], log_handle: TextIO) -> None:
    assert process.stdout is not None
    for line in process.stdout:
        formatted = f"[{name}] {line}"
        print(formatted, end="", flush=True)
        log_handle.write(formatted)
        log_handle.flush()
