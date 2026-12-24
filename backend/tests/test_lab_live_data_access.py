"""Lab sheet data stays with the owner unless shared; suggestions are accepted once."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FILE_ID = "sheet_1"


@pytest.fixture
def lab(monkeypatch, tmp_path):
    import api_apps
    from apps_models import App

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    App.metadata.create_all(engine, tables=[App.__table__])
    Session = sessionmaker(bind=engine)
    db = Session()
    db.add(App(id="app1", name="HR", slug="hr", owner_sub="owner", visibility="workspace",
               admin_users=json.dumps(["admin@example.com"])))
    db.commit()
    db.close()

    manifest = [{"file_id": FILE_ID, "name": "Roster", "path": f"data/sources/{FILE_ID}.csv"}]
    fetches: list[str] = []

    async def fake_download(owner_sub, file_id, **_):
        fetches.append(owner_sub)
        return SimpleNamespace(file_id=file_id, name="Roster", mime_type="text/csv", source_type="sheet", content=b"name\nA\n",
                               content_path_ext="csv", truncated=False, row_estimate=1, columns_preview=["name"])

    monkeypatch.setattr(api_apps, "SessionLocal", Session)
    monkeypatch.setattr(api_apps, "_APPS_STORE_ENABLED", False)
    monkeypatch.setattr(api_apps, "_app_dir", lambda app_id: tmp_path / app_id)
    monkeypatch.setattr(api_apps, "_read_data_manifest", lambda app_id: json.loads(json.dumps(manifest)))
    monkeypatch.setattr(api_apps, "_write_data_manifest", lambda app_id, m: manifest.__setitem__(slice(None), m))
    monkeypatch.setattr(api_apps, "_write_app_binary_file", lambda *a, **k: None)
    monkeypatch.setattr(api_apps, "_write_app_file", lambda *a, **k: None)
    monkeypatch.setattr(api_apps, "_download_google_drive_for_owner", fake_download)
    api_apps._live_data_cache.clear()

    app = FastAPI()

    @app.middleware("http")
    async def auth(request, call_next):
        who = request.headers.get("x-who", "member")
        request.state.auth = SimpleNamespace(sub=who, email=f"{who}@example.com", is_admin=False)
        return await call_next(request)

    monkeypatch.setattr(api_apps, "request_owner_sub", lambda request: request.state.auth.sub)
    app.include_router(api_apps.router)
    return SimpleNamespace(client=TestClient(app), fetches=fetches, manifest=manifest, root=tmp_path)


def _live(lab, who, query=""):
    return lab.client.get(f"/api/apps/app1/live-data/{FILE_ID}{query}", headers={"x-who": who})


def _share(lab, who, value):
    return lab.client.patch(f"/api/apps/app1/data-sources/google-drive/{FILE_ID}",
                            json={"members_full_access": value}, headers={"x-who": who})


def test_member_is_refused_by_default_even_when_cached(lab):
    assert _live(lab, "owner").status_code == 200
    assert _live(lab, "member").status_code == 403
    assert _live(lab, "member", "?refresh=1").status_code == 403
    assert lab.fetches == ["owner"]


def test_owner_and_app_admin_keep_access(lab):
    assert _live(lab, "owner").status_code == 200
    assert _live(lab, "admin").status_code == 200


def test_only_the_owner_can_share(lab):
    assert _share(lab, "member", True).status_code == 404
    assert _share(lab, "admin", True).status_code == 404
    assert _live(lab, "member").status_code == 403


def test_sharing_survives_refresh_and_can_be_revoked(lab):
    assert _share(lab, "owner", True).status_code == 200
    assert _live(lab, "member", "?refresh=1").status_code == 200
    assert _live(lab, "member", "?refresh=1").status_code == 200
    assert _share(lab, "owner", False).status_code == 200
    assert _live(lab, "member").status_code == 403


@pytest.mark.parametrize("prefix", ["", "%20./", "./%20./", "%20./%20./", "%20%20./%20./"])
@pytest.mark.parametrize("name", ["data/sources/doc_1.txt", "data/sources/manifest.json", "_records/notes/a.json"])
def test_app_data_is_not_served_to_members(lab, prefix, name):
    target = lab.root / "app1" / name
    target.parent.mkdir(parents=True)
    target.write_text("SECRET-ROW")
    res = lab.client.get(f"/apps/hr/{prefix}{name}", headers={"x-who": "member"})
    assert "SECRET-ROW" not in res.text


def test_app_assets_are_still_served(lab):
    target = lab.root / "app1" / "assets" / "info.txt"
    target.parent.mkdir(parents=True)
    target.write_text("hello")
    assert lab.client.get("/apps/hr/assets/info.txt", headers={"x-who": "member"}).text == "hello"


def test_suggestion_is_accepted_once(monkeypatch):
    import api_skill_artifacts_suggest as mod
    from fastapi import HTTPException

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    mod.SkillArtifact.metadata.create_all(engine, tables=[
        mod.SkillArtifact.__table__, mod.SkillArtifactSuggestJob.__table__, mod.SkillArtifactRecommendation.__table__])
    db = sessionmaker(bind=engine)()
    db.add(mod.SkillArtifactSuggestJob(id="j1", slug="s", owner_sub="u", status=mod.JOB_STATUS_DONE,
                                       proposed_code="x = 1", proposed_manifest_json="{}",
                                       created_at=datetime.now(timezone.utc)))
    db.commit()
    monkeypatch.setattr(mod, "_auth", lambda r: SimpleNamespace(sub="u", email="u@example.com", is_admin=False))
    monkeypatch.setattr(mod, "_require_skill_editor", lambda *a: None)
    monkeypatch.setattr(mod, "_load_skill_text", lambda *a: "")
    monkeypatch.setattr(mod, "parse_manifest", lambda raw: {"name": "t", "entrypoint": "t"})
    monkeypatch.setattr(mod, "gate_review", lambda *a: SimpleNamespace(ok=True, api_summary="", to_json=lambda: "{}"))

    assert mod.accept_suggestion("s", "j1", None, db)["artifact"]["version"] == 1
    with pytest.raises(HTTPException) as again:
        mod.accept_suggestion("s", "j1", None, db)
    assert again.value.status_code == 409
    with pytest.raises(HTTPException) as edit:
        mod.ai_edit_suggest_job("s", "j1", mod.ArtifactAiEditRequest(prompt="again"), None, SimpleNamespace(), db)
    assert edit.value.status_code == 409
    assert db.query(mod.SkillArtifact).count() == 1
