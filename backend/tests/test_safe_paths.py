"""Path segments that come from users stay inside their base directory."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safe_paths import safe_join  # noqa: E402


def test_safe_join_keeps_normal_paths(tmp_path):
    assert safe_join(tmp_path, "slug", "skill.md") == tmp_path / "slug" / "skill.md"
    assert safe_join("/", "etc") == Path("/etc")


@pytest.mark.parametrize("parts", [
    ("..",), ("",), (".",), ("../x",), ("a/../../x",), ("/etc/passwd",), ("..", "skill.md"), ("a\x00b",),
])
def test_safe_join_rejects_escapes(tmp_path, parts):
    with pytest.raises(ValueError):
        safe_join(tmp_path / "base", *parts)


def test_safe_join_rejects_sibling_with_same_prefix(tmp_path):
    with pytest.raises(ValueError):
        safe_join(tmp_path / "base", "../base-other/x")


def test_blob_listing_cannot_leave_the_root(tmp_path):
    from providers.blobs import BlobStoreError, LocalBlobStore

    (tmp_path / "outside").mkdir()
    store = LocalBlobStore(tmp_path / "root")
    store.put("apps/a/x.txt", b"1")
    assert [b.key for b in store.list("apps/a")] == ["apps/a/x.txt"]
    with pytest.raises(BlobStoreError):
        store.list("../outside")


def test_unknown_skill_slug_falls_back(tmp_path, monkeypatch):
    import main

    monkeypatch.setattr(main, "SKILLS_DIR", tmp_path / "skills")
    (tmp_path / "skill.md").write_text("outside")
    assert main._load_skill("..") == main.DEFAULT_SYSTEM


def test_sandbox_server_does_not_use_a_shell(tmp_path):
    path = Path(__file__).resolve().parents[2] / "docker" / "sandbox-node" / "sandbox_server.py"
    spec = importlib.util.spec_from_file_location("sandbox_server", path)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)

    class Req:
        def __init__(self, body):
            self.body = body

        async def json(self):
            return self.body

    marker = tmp_path / "pwned"
    out = asyncio.run(server.run_code(Req({"code": f"print('$HOME `touch {marker}`')"})))
    assert out["returncode"] == 0 and "$HOME" in out["stdout"] and not marker.exists()
    out = asyncio.run(server.execute(Req({"command": f"{sys.executable} -c \"print(1)\" ; touch {marker}"})))
    assert out["stdout"].strip() == "1" and not marker.exists()
    assert asyncio.run(server.execute(Req({"command": "'"})))["exit_code"] == -1
