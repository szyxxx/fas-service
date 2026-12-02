#!/usr/bin/env python3
"""Download and verify pre-trained fine-tuned ONNX models from GitHub Releases.

Usage:
    uv run python scripts/download_models.py
    uv run python scripts/download_models.py --force
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "szyxxx/fas-service"
TAG = "v1.0.0"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

MODELS: dict[str, str] = {
    "fas_convnext_tiny_s15.onnx": "fc55ccd1921a1a5d43010cac127ae4396750884b6123cc2b0c80e88ddb51d2d6",
    "fas_dinov2_s_s25.onnx": "574188076409b1c194513788db742f601f96e5029f62b1516573b133bfcad44e",
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_gh(repo: str, tag: str, filename: str, dest_dir: Path) -> bool:
    gh = shutil.which("gh")
    if not gh:
        return False
    cmd = [gh, "release", "download", tag, "-R", repo, "-p", filename, "-D", str(dest_dir), "--clobber"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and (dest_dir / filename).exists():
        return True
    print(f"  [gh] fallback triggered ({res.stderr.strip() or f'exit {res.returncode}'})", file=sys.stderr)
    return False


def _download_with_urllib(repo: str, tag: str, filename: str, dest_path: Path) -> None:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {"User-Agent": "fas-service-downloader"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(api_url, headers={**headers, "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            release = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"GitHub API error ({exc.code}) fetching release {tag} from {repo}. "
            "For private repos, install/authenticate `gh` or export GITHUB_TOKEN / GH_TOKEN."
        ) from exc

    asset = next((a for a in release.get("assets", []) if a.get("name") == filename), None)
    if not asset:
        raise RuntimeError(f"Asset '{filename}' not found in release {tag} of {repo}")

    dl_url = asset["url"] if token else asset["browser_download_url"]
    dl_headers = {**headers, "Accept": "application/octet-stream"} if token else headers
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    dl_req = urllib.request.Request(dl_url, headers=dl_headers)
    with urllib.request.urlopen(dl_req, timeout=300) as resp, open(tmp_path, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp_path.replace(dest_path)


def ensure_models(repo: str, tag: str, models_dir: Path, force: bool = False) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected_sha in MODELS.items():
        target = models_dir / filename
        if target.exists() and not force:
            actual = sha256_file(target)
            if actual == expected_sha:
                print(f"[OK] {filename} already present (SHA-256 verified)")
                continue
            print(f"[WARN] {filename} checksum mismatch ({actual[:12]} != {expected_sha[:12]}), re-downloading...")

        print(f"[GET] Downloading {filename} from {repo}@{tag}...")
        if not _download_with_gh(repo, tag, filename, models_dir):
            _download_with_urllib(repo, tag, filename, target)

        if not target.exists():
            raise RuntimeError(f"Download finished but {target} is missing")
        actual = sha256_file(target)
        if actual != expected_sha:
            target.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: got {actual}, expected {expected_sha}"
            )
        print(f"[OK] {filename} downloaded and verified ({actual[:12]}...)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download fine-tuned FAS ONNX models from GitHub Releases.")
    ap.add_argument("--repo", default=REPO, help=f"GitHub repo (default: {REPO})")
    ap.add_argument("--tag", default=TAG, help=f"Release tag (default: {TAG})")
    ap.add_argument("--dir", type=Path, default=MODELS_DIR, help=f"Target models dir (default: {MODELS_DIR})")
    ap.add_argument("--force", action="store_true", help="Re-download even if checksum matches")
    args = ap.parse_args()

    try:
        ensure_models(args.repo, args.tag, args.dir, force=args.force)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
