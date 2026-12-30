#!/usr/bin/env python3
"""Run the checks that are available for the current scaffold."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], cwd: Path = ROOT, env: Optional[dict[str, str]] = None) -> None:
    print(f"$ {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=str(cwd), check=True, env=env)


def maybe_run_python_tests(path: Path, env: dict[str, str]) -> None:
    if path.exists():
        run([sys.executable, "-m", "unittest", "discover", "-s", str(path)], env=env)
    else:
        print(f"Skipping Python tests: {path.relative_to(ROOT)} does not exist")


def maybe_run_typescript_build(env: dict[str, str]) -> None:
    sdk = ROOT / "sdk" / "typescript"
    has_deps = (sdk / "node_modules").exists()
    if shutil.which("npm") is None:
        print("Skipping TypeScript build: npm is not installed")
        return
    if not has_deps and not os.environ.get("CI"):
        print("Skipping TypeScript build: sdk/typescript/node_modules is missing")
        return
    run(["npm", "test"], cwd=sdk, env=env)


def maybe_run_node_tests(path: Path, env: dict[str, str]) -> None:
    if shutil.which("npm") is None:
        print(f"Skipping Node tests: npm is not installed for {path.relative_to(ROOT)}")
        return
    if not (path / "package.json").exists():
        print(f"Skipping Node tests: {path.relative_to(ROOT)}/package.json does not exist")
        return
    run(["npm", "test"], cwd=path, env=env)


def default_zig_global_cache_dir() -> str:
    home_cache = Path.home() / ".cache" / "zig"
    if home_cache.exists() and os.access(home_cache, os.W_OK):
        return str(home_cache)
    return "/tmp/quipu-zig-cache"


def maybe_run_zig_build(env: dict[str, str]) -> None:
    if shutil.which("zig") is None:
        print("Skipping Zig build: zig is not installed")
        return
    env.setdefault("ZIG_GLOBAL_CACHE_DIR", default_zig_global_cache_dir())
    run(["zig", "build", "test"], cwd=ROOT / "core", env=env)


def build_env() -> dict[str, str]:
    """Preserve optional LATTICE_* overrides; default to core/build.zig.zon's Zig dependency."""
    env = os.environ.copy()
    if lib_path := env.get("LATTICE_LIB_PATH"):
        env.setdefault("LATTICE_LIB_DIR", str(Path(lib_path).parent))
    elif prefix := env.get("LATTICE_PREFIX"):
        env.setdefault("LATTICE_INCLUDE", str(Path(prefix) / "include"))
        env.setdefault("LATTICE_LIB_DIR", str(Path(prefix) / "lib"))
    return env


def main() -> int:
    env = build_env()
    maybe_run_zig_build(env)
    maybe_run_python_tests(ROOT / "sdk" / "python" / "tests", env)
    maybe_run_python_tests(ROOT / "evals" / "tests", env)
    maybe_run_typescript_build(env)
    maybe_run_node_tests(ROOT / "mcp", env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
