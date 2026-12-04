#!/usr/bin/env python3
"""Download and SHA-256 verify fine-tuned ONNX weights from GitHub Releases.

Usage:
    uv run python scripts/download_models.py
    uv run python scripts/download_models.py --precision fp16
    uv run python scripts/download_models.py --precision int8
    uv run python scripts/download_models.py --precision all
    uv run python scripts/download_models.py --force
    uv run python scripts/download_models.py --fused --precision fp16   # single-file model (docs/MODEL_CARD.md)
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

MODEL_VARIANTS: dict[str, dict[str, str]] = {
    "fp32": {
        "fas_convnext_tiny_s15.onnx": "fc55ccd1921a1a5d43010cac127ae4396750884b6123cc2b0c80e88ddb51d2d6",
        "fas_dinov2_s_s25.onnx": "574188076409b1c194513788db742f601f96e5029f62b1516573b133bfcad44e",
    },
    "fp16": {
        "fas_convnext_tiny_s15_fp16.onnx": "876018ca67559659db64dcf824176f32267c69a485f4395a22ac28a76c26e124",
        "fas_dinov2_s_s25_fp16.onnx": "0fb9e20b0553760bce73ddc7f7fe4131308aec139f38f923217672f1d27c50b1",
    },
    "int8": {
        "fas_convnext_tiny_s15_int8.onnx": "69389365db178ef6b4d307a27085f332a066cd6b7d88b4db406f8c12ba4f6141",
        "fas_dinov2_s_s25_int8.onnx": "b6c84af8e76a962dfd869aaa19a26b8710c451df2e7c2b96d841aa69521db763",
    },
}

# Single-file models (scripts/export_fused_onnx.py): whole hybrid_ens + calibration in one ONNX,
# plus the YuNet detector whose box convention the crops depend on (also committed in models/).
YUNET = {"face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"}
FUSED_VARIANTS: dict[str, dict[str, str]] = {
    "fp32": {"fas_hybrid.onnx": "ef1382235355936fc741b0202765610e52be72bbf1826794ade03398f0f8abff", **YUNET},
    "fp16": {"fas_hybrid_fp16.onnx": "2efc1cb286738680ce6c50f59c849d1f435b1fce980d651c55934da867adaa48", **YUNET},
    "int8": {"fas_hybrid_int8.onnx": "0f4aaaf7930f6772cb1a1a92fa83d9da52dc9455c39fbf1eb5f44bebea8fdfa1", **YUNET},
}

# Backwards-compatible mapping for default FP32 models
MODELS: dict[str, str] = MODEL_VARIANTS["fp32"]


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_gh(repo: str, tag: str, filename: str, dest_dir: Path) -> bool:
    gh = shutil.which("gh")
    if not gh:
        return False
    res = subprocess.run(
        [gh, "release", "download", tag, "-R", repo, "-p", filename, "-D", str(dest_dir), "--clobber"],
        capture_output=True,
        text=True,
    )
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
    try:
        with urllib.request.urlopen(dl_req, timeout=300) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        tmp_path.replace(dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _selected_models(precision: str, fused: bool = False) -> dict[str, str]:
    table = FUSED_VARIANTS if fused else MODEL_VARIANTS
    if precision == "all":
        merged: dict[str, str] = {}
        for variant in ("fp32", "fp16", "int8"):
            merged.update(table[variant])
        return merged
    if precision not in table:
        raise ValueError(f"Unsupported precision {precision!r}; expected one of fp32, fp16, int8, all")
    return dict(table[precision])


def ensure_models(
    repo: str = REPO,
    tag: str = TAG,
    models_dir: Path = MODELS_DIR,
    force: bool = False,
    precision: str = "fp32",
    fused: bool = False,
) -> list[Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    targets = _selected_models(precision, fused)
    resolved: list[Path] = []

    for filename, expected_sha in targets.items():
        dest = models_dir / filename
        if dest.exists() and not force:
            actual = sha256_file(dest)
            if actual == expected_sha:
                print(f"[OK] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB) sha256={actual[:16]}...")
                resolved.append(dest)
                continue
            print(f"[MISMATCH] {dest.name}: expected {expected_sha[:16]}..., got {actual[:16]}... -> re-downloading")

        print(f"[GET] Downloading {filename} from {repo}@{tag}...")
        if not _download_with_gh(repo, tag, filename, models_dir):
            _download_with_urllib(repo, tag, filename, dest)

        if not dest.exists():
            raise RuntimeError(f"Download finished but {dest} is missing")
        actual = sha256_file(dest)
        if actual != expected_sha:
            dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 verification failed for {filename}: expected {expected_sha}, got {actual}"
            )
        print(f"[VERIFIED] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB) sha256={actual[:16]}...")
        resolved.append(dest)

    return resolved


def main() -> int:
    ap = argparse.ArgumentParser(description="Download fine-tuned FAS ONNX models from GitHub Releases.")
    ap.add_argument("--repo", default=REPO, help=f"GitHub repo (default: {REPO})")
    ap.add_argument("--tag", default=TAG, help=f"Release tag (default: {TAG})")
    ap.add_argument("--dir", "--models-dir", dest="dir", type=Path, default=MODELS_DIR, help=f"Target models dir (default: {MODELS_DIR})")
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8", "all"], default="fp32", help="Precision variant to fetch")
    ap.add_argument("--fused", action="store_true", help="Fetch the single-file model fas_hybrid*.onnx instead of the 2 split models")
    ap.add_argument("--force", action="store_true", help="Re-download even if checksum matches")
    args = ap.parse_args()

    try:
        ensure_models(repo=args.repo, tag=args.tag, models_dir=args.dir, force=args.force, precision=args.precision, fused=args.fused)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
