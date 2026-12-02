"""Bootstraps an isolated Python 3.11 venv for GenEval (mmdet/mmcv only ship 3.11 wheels)
and relaunches the calling script inside it. Stdlib-only - must import cleanly on any
Python 3.9+ interpreter, before any of GenEval's third-party dependencies are available."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

_GENEVAL_ROOT = Path(__file__).resolve().parent
_VENV_DIR = _GENEVAL_ROOT / ".venv311"
_REQUIREMENTS_PATH = _GENEVAL_ROOT / "requirements.txt"
_REQUIREMENTS_HASH_PATH = _VENV_DIR / ".requirements.sha256"
_ACTIVE_ENV_VAR = "_GENEVAL_VENV_ACTIVE"
_UV_VERSION = "0.11.32"  # pinned so uv's standalone-Python-download behavior is stable over time


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _requirements_hash() -> str:
    return hashlib.sha256(_REQUIREMENTS_PATH.read_bytes()).hexdigest()


def _needs_setup(venv_dir: Path) -> bool:
    if not _venv_python(venv_dir).exists():
        return True
    if not _REQUIREMENTS_HASH_PATH.exists():
        return True
    return _REQUIREMENTS_HASH_PATH.read_text().strip() != _requirements_hash()


def _ensure_uv() -> None:
    """Make `sys.executable -m uv` runnable, installing the uv PyPI wheel if missing."""
    check = subprocess.run(
        [sys.executable, "-m", "uv", "--version"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if check.returncode == 0:
        return

    print(f"[geneval] Installing uv=={_UV_VERSION} (one-time; manages the isolated Python 3.11 environment) ...")
    install = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", f"uv=={_UV_VERSION}"])
    if install.returncode != 0:
        raise RuntimeError(
            "Failed to install 'uv' (required to bootstrap GenEval's isolated Python 3.11 "
            f"environment). Install it manually with: {sys.executable} -m pip install uv=={_UV_VERSION}"
        )


def _setup_venv(venv_dir: Path) -> None:
    _ensure_uv()

    print(f"[geneval] Setting up isolated Python 3.11 environment at {venv_dir} "
          "(first run, this can take a few minutes) ...")
    # --system-certs: trust the OS certificate store (e.g. a corporate proxy CA), same as pip
    # does by default - uv's bundled cert store alone can reject those connections.
    # --python 3.11-windows-x86_64 + --python-preference only-managed: torch==2.1.0 (pinned
    # below for mmdet/mmcv compatibility) ships no win_arm64 wheel, so on Windows always force
    # uv's own managed x64 build (runs fine via emulation on ARM64 Windows) instead of picking
    # up whatever 3.11 interpreter happens to already be installed on a given machine.
    python_request = "3.11-windows-x86_64" if os.name == "nt" else "3.11"
    subprocess.run(
        [
            sys.executable, "-m", "uv", "venv", "--system-certs", "--clear",
            "--python", python_request, "--python-preference", "only-managed", str(venv_dir),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable, "-m", "uv", "pip", "install", "--system-certs",
            "--python", str(_venv_python(venv_dir)),
            "-r", str(_REQUIREMENTS_PATH),
        ],
        check=True,
    )
    _REQUIREMENTS_HASH_PATH.write_text(_requirements_hash())
    print("[geneval] Python 3.11 environment ready.")


def ensure_and_relaunch(script_path: Path) -> None:
    """No-op if already running inside GenEval's managed venv; otherwise bootstrap it
    (if needed) and re-exec this script inside it, then exit with its return code."""
    if os.environ.get(_ACTIVE_ENV_VAR) == "1":
        return

    venv_python = _venv_python(_VENV_DIR)
    if Path(sys.executable).resolve() == venv_python.resolve():
        return

    if _needs_setup(_VENV_DIR):
        _setup_venv(_VENV_DIR)

    env = dict(os.environ)
    env[_ACTIVE_ENV_VAR] = "1"
    result = subprocess.run([str(venv_python), str(script_path), *sys.argv[1:]], env=env)
    sys.exit(result.returncode)
