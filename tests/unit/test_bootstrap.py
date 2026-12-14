"""安装引导的版本选择、代理隔离和配置保留；不下载依赖或创建真实解释器。"""

import importlib.util
import os
from pathlib import Path
import subprocess

import pytest

spec = importlib.util.spec_from_file_location(
    "bootstrap", Path(__file__).parents[2] / "scripts" / "bootstrap.py"
)
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


def test_existing_env_is_never_overwritten(tmp_path):
    (tmp_path / ".env").write_bytes(b"PRIVATE_SETTING=keep-me\n")
    (tmp_path / ".env.example").write_bytes(b"PRIVATE_SETTING=\n")
    assert not bootstrap.create_env_template(tmp_path)
    assert (tmp_path / ".env").read_bytes() == b"PRIVATE_SETTING=keep-me\n"


def test_missing_env_is_created_from_template(tmp_path):
    (tmp_path / ".env.example").write_bytes(b"MILVUS_URI=http://localhost:19530\n")
    assert bootstrap.create_env_template(tmp_path)
    assert (tmp_path / ".env").read_bytes() == (tmp_path / ".env.example").read_bytes()


def test_direct_mode_only_changes_child_environment(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://unavailable.invalid:1234")
    monkeypatch.setenv("PIP_PROXY", "http://unavailable.invalid:1234")
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://private.invalid/simple")
    monkeypatch.setenv("PIP_TRUSTED_HOST", "untrusted.invalid")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/corporate/ca.pem")
    child = bootstrap.installation_environment(True)
    assert not {"HTTPS_PROXY", "PIP_PROXY", "PIP_EXTRA_INDEX_URL", "PIP_TRUSTED_HOST"} & set(child)
    assert child["NO_PROXY"] == "*"
    assert child["PIP_CONFIG_FILE"] == os.devnull
    assert child["REQUESTS_CA_BUNDLE"] == "/corporate/ca.pem"
    assert os.environ["HTTPS_PROXY"] == "http://unavailable.invalid:1234"


def test_normal_mode_preserves_configured_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    assert bootstrap.installation_environment(False)["HTTPS_PROXY"] == "http://proxy.invalid:3128"


def test_explicit_wrong_interpreter_fails_before_environment_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "python_version", lambda _: (3, 8, 5))
    with pytest.raises(bootstrap.SetupError, match="Python 3.12"):
        bootstrap.find_python312(tmp_path, str(tmp_path / "python.exe"))
    assert not (tmp_path / ".venv").exists()


def test_old_environment_is_preserved_before_clean_creation(tmp_path, monkeypatch):
    executable = bootstrap.environment_python(tmp_path / ".venv")
    executable.parent.mkdir(parents=True)
    executable.write_text("old interpreter")
    (tmp_path / ".venv" / "important.txt").write_text("preserve")

    def version(path):
        return (3, 8, 5) if Path(path).read_text() == "old interpreter" else (3, 12, 12)

    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1:3] == ["-m", "venv"]:
            target = bootstrap.environment_python(Path(command[3]))
            target.parent.mkdir(parents=True)
            target.write_text("new interpreter")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(bootstrap, "python_version", version)
    monkeypatch.setattr(bootstrap.subprocess, "run", run)
    assert bootstrap.prepare_environment(tmp_path, Path("python312.exe")) == executable
    backups = list(tmp_path.glob(".venv-backup-*"))
    assert len(backups) == 1
    assert (backups[0] / "important.txt").read_text() == "preserve"
    assert bootstrap.environment_python(backups[0]).read_text() == "old interpreter"
    assert executable.read_text() == "new interpreter"
    assert any(call[1:3] == ["-m", "venv"] for call in calls)


def test_existing_environment_without_pip_uses_offline_ensurepip(tmp_path, monkeypatch):
    executable = bootstrap.environment_python(tmp_path / ".venv")
    executable.parent.mkdir(parents=True)
    executable.write_text("interpreter")
    monkeypatch.setattr(bootstrap, "python_version", lambda _: (3, 12, 12))
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1 if command[-1] == "import pip" else 0)

    monkeypatch.setattr(bootstrap.subprocess, "run", run)
    bootstrap.prepare_environment(tmp_path, executable)
    assert [str(executable), "-m", "ensurepip", "--upgrade"] in calls
    assert not list(tmp_path.glob(".venv-backup-*"))


def test_direct_install_uses_pypi_and_scoped_environment(tmp_path, monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(bootstrap.subprocess, "run", run)
    bootstrap.install_dependencies(tmp_path, Path("python312.exe"), direct=True)
    command, options = calls[0]
    assert command[:4] == ["python312.exe", "-m", "pip", "install"]
    assert command[command.index("--index-url") + 1] == "https://pypi.org/simple"
    assert options["env"]["NO_PROXY"] == "*"
    assert "requirements.lock" in command[-1]


def test_offline_install_uses_only_project_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(bootstrap.shutil, "which", lambda _: "uv.exe")

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(bootstrap.subprocess, "run", run)
    bootstrap.install_dependencies(tmp_path, Path("python312.exe"), offline=True, dev=True)
    assert "--offline" in calls[0]
    assert calls[0][calls[0].index("--cache-dir") + 1] == str(tmp_path / ".cache" / "uv")
    assert any("requirements-dev.txt" in value for value in calls[0])
