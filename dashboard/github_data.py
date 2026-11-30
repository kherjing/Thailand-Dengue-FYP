from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import streamlit as st

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(
    dotenv_path=PROJECT_ROOT / ".env",
    override=True
)

DEFAULT_REPO = "https://github.com/kherjing/Thailand-Dengue-FYP"
CACHE = Path(tempfile.gettempdir()) / "thailand_dengue_dashboard_snapshots"


def _config(name: str, default: str = "") -> str:
    if os.environ.get(name):
        return os.environ[name]
    try:
        v = st.secrets.get(name, default)
        return str(v) if v is not None else default
    except Exception:
        return default


def mode() -> str:
    return _config("THAILAND_DATA_MODE", "github").lower()



def repository() -> str:
    repo = (
        _config("GITHUB_REPO", "")
        or _config("THAILAND_GITHUB_REPO", "")
        or "kherjing/Thailand-Dengue-FYP"
    ).strip().strip("/")

    # Also accept full GitHub URLs if configured.
    if repo.startswith("https://github.com/"):
        repo = repo.removeprefix("https://github.com/")

    repo = repo.removesuffix(".git")

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError(
            "Invalid GitHub repository: " + repo
        )

    return repo



def _request(url: str, *, auth: bool = False) -> bytes:
    headers = {"User-Agent": "Thailand-Dengue-FYP-Streamlit/1.0", "Accept": "application/vnd.github+json"}
    token = _config("GITHUB_TOKEN", "")
    if auth and token:
        headers["Authorization"] = f"Bearer {token}"
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    with urlopen(Request(url, headers=headers), timeout=40) as response:
        return response.read()


@st.cache_data(ttl=300, show_spinner=False)
def _current_revision(repo: str, branch: str, token_present: bool) -> tuple[str, str]:
    # SHA pins every file to the SAME Git commit, even if a new forecast arrives mid-session.
    url = f"https://api.github.com/repos/{repo}/commits/{quote(branch, safe='')}"
    obj = json.loads(_request(url, auth=True))
    sha = str(obj["sha"])
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("GitHub returned an invalid commit identifier")
    return sha, str(obj.get("commit", {}).get("committer", {}).get("date", ""))


def snapshot() -> tuple[str, str]:
    if mode() == "local":
        return "local", ""
    try:
        pinned = st.session_state.get("_thailand_github_render_revision")
        if pinned:
            return pinned
    except (AttributeError, RuntimeError):
        pass
    return _current_revision(repository(), _config(
    "GITHUB_BRANCH",
    _config("THAILAND_GITHUB_BRANCH", "main")
), bool(_config("GITHUB_TOKEN", "")))


def begin_render() -> None:
    """Pin a single GitHub revision for the current Streamlit script rerun."""
    if mode() != "local":
        st.session_state["_thailand_github_render_revision"] = _current_revision(
            repository(), _config(
    "GITHUB_BRANCH",
    _config("THAILAND_GITHUB_BRANCH", "main")
), bool(_config("GITHUB_TOKEN", "")))



def _download(repo: str, sha: str, rel: str) -> bytes:
    token = _config("GITHUB_TOKEN", "")
    if not token:
        url = f"https://raw.githubusercontent.com/{repo}/{sha}/{quote(rel, safe='/')}"
        return _request(url)
    # GitHub Contents API supports private repositories; base64 JSON is stable across API versions.
    api = f"https://api.github.com/repos/{repo}/contents/{quote(rel, safe='/')}?ref={sha}"
    obj = json.loads(_request(api, auth=True))
    if obj.get("encoding") == "base64":
        return base64.b64decode(obj["content"])
    if obj.get("download_url"):
        # For files over 1 MB, the Contents API may omit inline base64 content.
        # An authenticated raw-file URL supports large historical CSVs.
        return _request(str(obj["download_url"]), auth=True)
    raise ValueError(f"Unsupported GitHub content encoding for {rel!r}")


def resolve(path: Path, project_root: Path, *, required: bool = False) -> Path:
    """Return a commit-pinned local cached file, or local fallback for optional artifacts.

    Required operational files always fail closed in GitHub mode; they never
    silently display stale local CSVs if the latest remote snapshot is missing.
    """
    path = Path(path)
    if mode() == "local":
        return path
    root = Path(project_root).resolve()
    try:
        rel = path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path  # local dashboard/assets paths
    if not rel.startswith(("data/", "artifacts_fyp/")) or rel.endswith(".joblib"):
        return path  # never fetch and deserialize untrusted joblib files from GitHub
    sha, _ = snapshot()
    dest = CACHE / repository().replace("/", "__") / sha / rel
    if dest.is_file():
        return dest
    try:
        content = _download(repository(), sha, rel)
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        if required:
            raise RuntimeError(f"GitHub file unavailable at commit {sha[:8]}: {rel} ({exc})") from exc
        return path if path.is_file() else dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(dest)
    return dest


def refresh_revision() -> None:
    """Force next run to check the repository head immediately."""
    _current_revision.clear()


def get_status(project_root: Path) -> dict:
    """Read the versioned pipeline manifest; distinct from wall-clock update time."""
    result = {"mode": mode(), "repository": repository(), "sha": "", "commit_time": "", "manifest": None, "error": ""}
    if mode() == "local":
        return result
    try:
        sha, date = snapshot()
        result.update(sha=sha, commit_time=date)
        local = resolve(project_root / "data/processed/weekly_pipeline_manifest.json", project_root)
        if local.is_file():
            result["manifest"] = json.loads(local.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        result["error"] = str(exc)
    return result
