"""Commit-pinned GitHub data source for FastAPI. Never downloads model joblib files."""
from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4
import pandas as pd
from fastapi import HTTPException
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)
CACHE = Path(tempfile.gettempdir()) / "thailand_dengue_backend_snapshots"
_LOCK = threading.Lock()
_REVISIONS = {}
# Refresh the GitHub head at most once per minute per application process.
# This does NOT cache or replace published data files: files remain pinned by SHA.
_REVISION_TTL_SECONDS = 60


def mode():
    value = os.getenv("THAILAND_DATA_MODE", "github").strip().lower()
    if value not in ("github", "local"):
        raise HTTPException(503, "THAILAND_DATA_MODE must be 'github' or 'local'")
    return value


def repository():
    raw = os.getenv("THAILAND_GITHUB_REPO", "kherjing/Thailand-Dengue-FYP").strip()
    if raw.startswith("https://github.com/"):
        raw = raw.removeprefix("https://github.com/")
    raw = raw.strip(" / ").removesuffix(".git")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", raw):
        raise HTTPException(503, "THAILAND_GITHUB_REPO must be owner/repository")
    return raw


def _read_url(url, *, authorized=False):
    headers = {"User-Agent": "Thailand-Dengue-FYP-FastAPI/1.0", "Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token and authorized:
        headers.update({"Authorization": f"Bearer {token}", "X-GitHub-Api-Version": "2022-11-28"})
    with urlopen(Request(url, headers=headers), timeout=40) as response:
        return response.read()



def current_snapshot():
    """Resolve the latest GitHub revision, with a short thread-safe TTL.

    Unchanged SHA means existing commit-pinned file cache remains valid.
    Failed lookups are never cached or silently replaced with stale revisions.
    """
    data_mode = mode()
    repo = (
        os.getenv("GITHUB_REPO")
        or os.getenv("THAILAND_GITHUB_REPO")
        or "kherjing/Thailand-Dengue-FYP"
    ).strip().strip("/")
    if repo.startswith("https://github.com/"):
        repo = repo.removeprefix("https://github.com/")
    repo = repo.removesuffix(".git")
    branch = (
        os.getenv("GITHUB_BRANCH")
        or os.getenv("THAILAND_GITHUB_BRANCH")
        or "main"
    ).strip()

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise HTTPException(503, f"Invalid GitHub repository: {repo}")
    if not branch:
        raise HTTPException(503, "GitHub branch is not configured")

    if data_mode == "local":
        return {"mode": "local", "repository": repo,
                "branch": branch, "sha": "local", "commit_time": ""}

    key = (repo, branch)
    # Lock ensures concurrent page requests share one revision lookup.
    with _LOCK:
        now = time.monotonic()
        saved = _REVISIONS.get(key)
        if saved is not None and now < saved[0]:
            return saved[1].copy()

        url = (f"https://api.github.com/repos/{repo}/commits/"
               f"{quote(branch, safe='')}")
        try:
            obj = json.loads(_read_url(url, authorized=True))
            sha = str(obj["sha"])
            if not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
                raise ValueError("Invalid GitHub commit SHA")
            commit_time = str(obj.get("commit", {}).get("committer", {}).get("date", ""))
        except HTTPError as exc:
            detail = f"GitHub API returned HTTP {exc.code} for repository {repo}, branch {branch}. "
            if exc.code == 404:
                detail += "Check repository, branch and GITHUB_TOKEN permissions."
            elif exc.code == 401:
                detail += "GitHub authentication failed."
            elif exc.code == 403:
                detail += "GitHub access denied or rate limit reached."
            raise HTTPException(503, detail) from exc
        except (URLError, TimeoutError, ValueError, KeyError) as exc:
            raise HTTPException(503, f"GitHub revision lookup failed: {exc}") from exc

        result = {"mode": "github", "repository": repo, "branch": branch,
                  "sha": sha, "commit_time": commit_time}
        _REVISIONS[key] = (time.monotonic() + _REVISION_TTL_SECONDS, result)
        return result.copy()


def _download(repo, sha, rel):
    if not os.getenv("GITHUB_TOKEN", "").strip():
        return _read_url(f"https://raw.githubusercontent.com/{repo}/{sha}/{quote(rel, safe='/')}")
    api = f"https://api.github.com/repos/{repo}/contents/{quote(rel, safe='/')}?ref={sha}"
    obj = json.loads(_read_url(api, authorized=True))
    if obj.get("encoding") == "base64":
        return base64.b64decode(obj["content"])
    if obj.get("download_url"):
        return _read_url(obj["download_url"], authorized=True)
    raise ValueError(f"Unsupported GitHub file encoding for {rel}")


def resolve(rel, snap, *, required=True):
    """In GitHub mode, required artifacts MUST exist at snapshot SHA; never use stale local fallback."""
    rel = Path(rel).as_posix().lstrip("/")
    if ".." in Path(rel).parts or not rel.startswith(("data/", "artifacts_fyp/")) or rel.endswith(".joblib"):
        raise HTTPException(503, "Unsupported data artifact path")
    local = ROOT / rel
    if snap["mode"] == "local":
        if not local.is_file() and required:
            raise HTTPException(503, f"Required local artifact missing: {rel}")
        return local
    dest = CACHE / snap["repository"].replace("/", "__") / snap["sha"] / rel
    if dest.is_file():
        return dest
    try:
        payload = _download(snap["repository"], snap["sha"], rel)
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as exc:
        if not required:
            return local if local.is_file() else dest
        raise HTTPException(503, f"Required GitHub artifact unavailable at {snap['sha'][:8]}: {rel} ({exc})") from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(f"{dest.name}.{uuid4().hex}.tmp")
    try:
        temp.write_bytes(payload)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest


def csv(rel, snap, *, required=True, dtype=None):
    path = resolve(rel, snap, required=required)
    if not path.is_file():
        return None
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False, dtype=dtype)
        if frame.empty or frame.columns.duplicated().any():
            raise ValueError("Empty CSV or duplicate column names")
        return frame
    except Exception as exc:
        raise HTTPException(503, f"Cannot parse {rel}: {exc}") from exc


def manifest(snap, *, required=True):
    path = resolve("data/processed/weekly_pipeline_manifest.json", snap, required=required)
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(result, dict):
            raise ValueError("Manifest is not a JSON object")
        return result
    except Exception as exc:
        raise HTTPException(503, f"Cannot parse pipeline manifest: {exc}") from exc


def assert_validated_forecast(snap, df, *, published_manifest=None):
    """Reject unvalidated or mismatched published forecast; use one SHA throughout."""
    if len(df) != 77 or "province_id" not in df or df["province_id"].astype(str).nunique() != 77:
        raise HTTPException(503, "Forecast/risk output must contain 77 unique province records")
    for name in ("forecast_week_start", "forecast_week_end"):
        if name not in df or df[name].dropna().astype(str).nunique() != 1:
            raise HTTPException(503, f"Forecast/risk output must have one {name}")
    if snap["mode"] == "local":
        return published_manifest
    m = published_manifest if published_manifest is not None else manifest(snap)
    if m.get("status") != "validated":
        raise HTTPException(503, "Published GitHub pipeline manifest is not validated")
    for field in ("forecast_week_start", "forecast_week_end", "input_week_end"):
        if field in m and m[field] not in (None, "") and field in df:
            value = df[field].dropna().astype(str).unique()
            if len(value) != 1 or value[0][:10] != str(m[field])[:10]:
                raise HTTPException(503, f"Published {field} conflicts with validated manifest")
    return m


def provenance(snap, m=None):
    return {"source_mode": snap["mode"], "source_repository": snap["repository"],
            "source_commit": snap["sha"], "source_commit_time": snap["commit_time"],
            "pipeline_status": m.get("status") if m else None}


def records(df):
    return json.loads(df.to_json(orient="records", date_format="iso"))
