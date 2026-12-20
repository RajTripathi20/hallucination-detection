"""Pull persisted experiment artefacts from the private HF Hub dataset repo into local project folders.

Usage (from anywhere in the repo):
    python3 projects/hallucination-detection/src/pull_from_hub.py
    python3 projects/hallucination-detection/src/pull_from_hub.py --all   # also pulls grid_*.json & all_layers_*.pt

Works with stdlib only (no huggingface_hub or python-dotenv required locally), or uses huggingface_hub if installed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_NAME = "hallucination-probe-cache"
PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]


def load_hf_token() -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    candidates = [
        Path.cwd() / ".env",
        PROJECT_DIR / ".env",
        REPO_ROOT / "commons" / ".env",
        REPO_ROOT / ".env",
    ]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "HF_TOKEN":
                tok = v.strip().strip('"').strip("'")
                if tok:
                    return tok
    raise RuntimeError(
        "HF_TOKEN not found in environment or .env files "
        f"({', '.join(str(p) for p in candidates)})"
    )


def _http_json(url: str, token: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_download(url: str, token: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f)


def list_and_download_hf_hub(repo_name: str, token: str, include_all: bool) -> list[tuple[str, Path]]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    username = api.whoami()["name"]
    repo_id = f"{username}/{repo_name}"
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    targets = _select_targets(files, include_all)
    downloaded: list[tuple[str, Path]] = []
    for remote_path, local_path in targets:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        cached = Path(hf_hub_download(repo_id=repo_id, filename=remote_path, repo_type="dataset", token=token))
        shutil.copy2(cached, local_path)
        downloaded.append((remote_path, local_path))
    return downloaded


def list_and_download_stdlib(repo_name: str, token: str, include_all: bool) -> list[tuple[str, Path]]:
    username = _http_json("https://huggingface.co/api/whoami-v2", token)["name"]
    repo_id = f"{username}/{repo_name}"
    tree = _http_json(f"https://huggingface.co/api/datasets/{repo_id}/tree/main?recursive=true", token)
    files = [item["path"] for item in tree if item.get("type") == "file"]
    targets = _select_targets(files, include_all)
    downloaded: list[tuple[str, Path]] = []
    for remote_path, local_path in targets:
        quoted = urllib.parse.quote(remote_path, safe="/")
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quoted}"
        _http_download(url, token, local_path)
        downloaded.append((remote_path, local_path))
    return downloaded


def _select_targets(files: list[str], include_all: bool) -> list[tuple[str, Path]]:
    results_dir = PROJECT_DIR / "results"
    figures_dir = PROJECT_DIR / "figures"
    targets: list[tuple[str, Path]] = []
    for p in sorted(files):
        name = Path(p).name
        if p.startswith("figures/") and p.endswith(".png"):
            targets.append((p, figures_dir / name))
        elif p.startswith("results_") and p.endswith(".json"):
            targets.append((p, results_dir / name))
        elif p.startswith("scored_questions_") and p.endswith(".csv"):
            targets.append((p, results_dir / name))
        elif p.startswith("probe_") and p.endswith(".pt"):
            targets.append((p, results_dir / name))
        elif include_all and (p.endswith(".json") or p.endswith(".pt") or p.endswith(".csv")):
            targets.append((p, results_dir / name))
    return targets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=REPO_NAME, help=f"HF dataset repo name (default: {REPO_NAME})")
    parser.add_argument("--all", action="store_true", help="Also pull grid_*.json and all_layers_*.pt")
    args = parser.parse_args()

    token = load_hf_token()
    try:
        import huggingface_hub  # noqa: F401
        downloaded = list_and_download_hf_hub(args.repo, token, args.all)
    except ImportError:
        downloaded = list_and_download_stdlib(args.repo, token, args.all)

    if not downloaded:
        print(f"No matching artefacts found in HF dataset repo '{args.repo}' yet.")
        return 1

    print(f"Synced {len(downloaded)} files into {PROJECT_DIR}:")
    for remote_path, local_path in downloaded:
        size_mb = local_path.stat().st_size / (1024 * 1024)
        print(f"  {remote_path:40s} -> {local_path.relative_to(PROJECT_DIR)} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

