from __future__ import annotations

import os
import site
from pathlib import Path


NVIDIA_DLL_HANDLES: list[object] = []


def _iter_site_package_dirs() -> list[Path]:
    dirs = [Path(path) for path in site.getsitepackages()]
    user_site = site.getusersitepackages()
    if user_site:
        dirs.append(Path(user_site))
    return dirs


def configure_nvidia_dll_paths() -> list[Path]:
    """Make NVIDIA runtime DLLs from Python wheels visible on Windows."""
    if os.name != "nt":
        return []

    dll_dirs: list[Path] = []
    for site_packages in _iter_site_package_dirs():
        nvidia_dir = site_packages / "nvidia"
        for relative_path in (
            Path("cublas") / "bin",
            Path("cuda_nvrtc") / "bin",
            Path("cudnn") / "bin",
        ):
            dll_dir = nvidia_dir / relative_path
            if dll_dir.exists():
                dll_dirs.append(dll_dir)

    for dll_dir in dll_dirs:
        if hasattr(os, "add_dll_directory"):
            NVIDIA_DLL_HANDLES.append(os.add_dll_directory(str(dll_dir)))
        os.environ["PATH"] = f"{dll_dir}{os.pathsep}{os.environ.get('PATH', '')}"

    return dll_dirs
