"""创建 Python 3.12 环境并安装依赖；此启动器自身兼容 Python 3.8。

--direct 仅改变安装子进程的代理/PIP 配置，不修改用户或系统设置。
--offline 使用当前项目的 uv 缓存，不进行网络请求。
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid


class SetupError(Exception):
    pass


def python_version(executable):
    try:
        result = subprocess.run(
            [str(executable), "-c", "import json,sys; print(json.dumps(list(sys.version_info[:3])))"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return tuple(json.loads(result.stdout.strip()))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def find_python312(root, explicit=None):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        version = python_version(path)
        if not version or version[:2] != (3, 12):
            raise SetupError("--python must point to a working Python 3.12 interpreter.")
        return path
    candidates = [sys.executable, shutil.which("python3.12")]
    for candidate in candidates:
        if candidate:
            version = python_version(candidate)
            if version and version[:2] == (3, 12):
                return Path(candidate).resolve()
    uv = shutil.which("uv")
    if uv:
        try:
            found = subprocess.run(
                [uv, "python", "find", "3.12", "--offline", "--cache-dir", str(root / ".cache" / "uv")],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            ).stdout.strip()
            if found:
                version = python_version(found)
                if version and version[:2] == (3, 12):
                    return Path(found).resolve()
        except (OSError, subprocess.SubprocessError):
            pass
    launcher = shutil.which("py")
    if launcher:
        try:
            found = subprocess.run(
                [launcher, "-3.12", "-c", "import sys; print(sys.executable)"],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            ).stdout.strip()
            if found:
                version = python_version(found)
                if version and version[:2] == (3, 12):
                    return Path(found).resolve()
        except (OSError, subprocess.SubprocessError):
            pass
    raise SetupError("Python 3.12 was not found. Install it or pass --python <absolute-python.exe-path>.")


def environment_python(folder):
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def prepare_environment(root, interpreter):
    root = root.resolve()
    folder = root / ".venv"
    executable = environment_python(folder)
    version = python_version(executable) if executable.is_file() else None
    if folder.exists() and (not version or version[:2] != (3, 12)):
        # 不删除旧环境。移动前验证真实目录，避免跟随 junction/symlink 到项目之外。
        if folder.resolve() != folder or folder.parent != root:
            raise SetupError("Refusing to move a virtual environment symlink or external directory.")
        if folder in Path(sys.executable).resolve().parents:
            raise SetupError("Run this script from the system Python, not the environment being replaced.")
        backup = root / (
            ".venv-backup-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
        )
        if backup.resolve().parent != root or backup.exists():
            raise SetupError("Unsafe or existing virtual environment backup path.")
        folder.rename(backup)
        print("Previous environment preserved at: " + str(backup), flush=True)
    if not executable.is_file():
        subprocess.run([str(interpreter), "-m", "venv", str(folder)], check=True)
    version = python_version(executable)
    if not version or version[:2] != (3, 12):
        raise SetupError("Virtual environment creation did not produce Python 3.12.")
    # 已存在的 uv 环境可能没有 pip，ensurepip 使用解释器自带 wheel，不联网。
    pip_available = subprocess.run([str(executable), "-c", "import pip"], capture_output=True)
    if pip_available.returncode:
        subprocess.run([str(executable), "-m", "ensurepip", "--upgrade"], check=True)
    return executable


def installation_environment(direct=False):
    env = os.environ.copy()
    if direct:
        # NO_PROXY=* 也阻止 urllib/requests 回退到系统代理。保留证书配置和 TLS 校验。
        removed = {
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "PIP_PROXY",
            "PIP_INDEX_URL",
            "PIP_EXTRA_INDEX_URL",
            "PIP_FIND_LINKS",
            "PIP_TRUSTED_HOST",
        }
        env = {key: value for key, value in env.items() if key.upper() not in removed}
        env["NO_PROXY"] = "*"
        env["PIP_CONFIG_FILE"] = os.devnull
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return env


def install_dependencies(root, executable, *, direct=False, offline=False, dev=False):
    env = installation_environment(direct)
    if offline:
        uv = shutil.which("uv")
        if not uv:
            raise SetupError("--offline requires uv and an existing project cache.")
        command = [
            uv,
            "pip",
            "install",
            "--python",
            str(executable),
            "--offline",
            "--cache-dir",
            str(root / ".cache" / "uv"),
        ]
    else:
        command = [str(executable), "-m", "pip", "install"]
        if direct:
            command += ["--index-url", "https://pypi.org/simple"]
    command += ["-r", str(root / "requirements.lock")]
    if dev:
        command += ["-r", str(root / "requirements-dev.txt")]
    subprocess.run(command, cwd=str(root), env=env, check=True)
    subprocess.run([str(executable), "-m", "pip", "check"], cwd=str(root), env=env, check=True)


def create_env_template(root):
    """只创建缺失的 .env，已经填写的配置始终保留。"""
    try:
        with (root / ".env").open("xb") as output:
            output.write((root / ".env.example").read_bytes())
        return True
    except FileExistsError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", dest="python_path", help="Explicit Python 3.12 executable")
    parser.add_argument("--direct", action="store_true", help="Bypass proxy/PIP config for this install only")
    parser.add_argument("--offline", action="store_true", help="Install only from the existing uv cache")
    parser.add_argument("--dev", action="store_true", help="Also install test/lint tools")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    try:
        interpreter = find_python312(root, args.python_path)
        executable = prepare_environment(root, interpreter)
        print("Using Python " + ".".join(map(str, python_version(executable))), flush=True)
        install_dependencies(root, executable, direct=args.direct, offline=args.offline, dev=args.dev)
        print("Created .env from template." if create_env_template(root) else "Existing .env preserved.")
        print("Ready. Run .venv/Scripts/python.exe -m alembic upgrade head after configuring services.")
        return 0
    except (SetupError, OSError, subprocess.SubprocessError) as exc:
        print("Setup failed: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
