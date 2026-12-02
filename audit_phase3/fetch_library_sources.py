#!/usr/bin/env python3
"""Fetch and extract source-verified default configs across 4 robot-learning libraries.

Libraries covered:
1. LeRobot v0.6.1 (local repo F:/VLA/lerobot)
2. Official Diffusion Policy (real-stanford/diffusion_policy, pinned main commit)
3. robomimic (local installed v0.2.0 + upstream ARISE-Initiative/robomimic pinned master commit)
4. Octo (octo-models/octo, pinned main commit) & OpenVLA (openvla/openvla, pinned main commit)
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
SRC_DIR = ROOT / "sources"
SRC_DIR.mkdir(parents=True, exist_ok=True)

PINNED_REPOS = {
    "diffusion_policy": (
        "real-stanford/diffusion_policy",
        "main",
        "5ba07ac6661db573af695b419a7947ecb704690f",
    ),
    "robomimic_upstream": (
        "ARISE-Initiative/robomimic",
        "master",
        "d309eaecc18acf4152a830a895a6984b8ac71b05",
    ),
    "octo": (
        "octo-models/octo",
        "main",
        "241fb3514b7c40957a86d869fecb7c7fc353f540",
    ),
    "openvla": (
        "openvla/openvla",
        "main",
        "c8f03f48af692657d3060c19588038c7220e9af9",
    ),
}

REMOTE_FILES = [
    ("diffusion_policy", "real-stanford/diffusion_policy", "main", "diffusion_policy/config/task/pusht_image.yaml"),
    ("diffusion_policy", "real-stanford/diffusion_policy", "main", "diffusion_policy/config/task/lift_image_abs.yaml"),
    ("diffusion_policy", "real-stanford/diffusion_policy", "main", "diffusion_policy/config/train_diffusion_unet_image_workspace.yaml"),
    ("diffusion_policy", "real-stanford/diffusion_policy", "main", "diffusion_policy/config/train_diffusion_unet_hybrid_workspace.yaml"),
    ("diffusion_policy", "real-stanford/diffusion_policy", "main", "diffusion_policy/model/vision/model_getter.py"),
    ("diffusion_policy", "real-stanford/diffusion_policy", "main", "diffusion_policy/model/vision/multi_image_obs_encoder.py"),
    ("diffusion_policy", "real-stanford/diffusion_policy", "main", "diffusion_policy/env_runner/pusht_image_runner.py"),
    ("diffusion_policy", "real-stanford/diffusion_policy", "main", "diffusion_policy/policy/diffusion_unet_hybrid_image_policy.py"),
    ("diffusion_policy", "real-stanford/diffusion_policy", "main", "diffusion_policy/common/robomimic_config_util.py"),
    ("robomimic_upstream", "ARISE-Initiative/robomimic", "master", "robomimic/config/base_config.py"),
    ("robomimic_upstream", "ARISE-Initiative/robomimic", "master", "robomimic/config/bc_config.py"),
    ("robomimic_upstream", "ARISE-Initiative/robomimic", "master", "robomimic/exps/templates/bc.json"),
    ("robomimic_upstream", "ARISE-Initiative/robomimic", "master", "robomimic/models/base_nets.py"),
    ("robomimic_upstream", "ARISE-Initiative/robomimic", "master", "robomimic/models/obs_core.py"),
    ("octo", "octo-models/octo", "main", "octo/data/dataset.py"),
    ("octo", "octo-models/octo", "main", "octo/data/utils/data_utils.py"),
    ("octo", "octo-models/octo", "main", "octo/model/components/vit_encoders.py"),
    ("octo", "octo-models/octo", "main", "scripts/finetune.py"),
    ("octo", "octo-models/octo", "main", "scripts/configs/config.py"),
    ("octo", "octo-models/octo", "main", "scripts/configs/finetune_config.py"),
    ("octo", "octo-models/octo", "main", "scripts/configs/octo_pretrain_config.py"),
    ("openvla", "openvla/openvla", "main", "vla-scripts/finetune.py"),
    ("openvla", "openvla/openvla", "main", "prismatic/vla/datasets/datasets.py"),
    ("openvla", "openvla/openvla", "main", "prismatic/vla/datasets/rlds/dataset.py"),
    ("openvla", "openvla/openvla", "main", "prismatic/extern/hf/configuration_prismatic.py"),
]


def http_get_bytes(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "VLA-Phase3-Audit/1.0",
            "Accept": "application/vnd.github.v3+json,text/plain,*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_commits() -> dict[str, dict]:
    meta: dict[str, dict] = {}
    for key, (slug, branch, pinned_sha) in PINNED_REPOS.items():
        git_url = f"https://github.com/{slug}.git"
        ref = f"refs/heads/{branch}"
        remote_head = ""
        try:
            out = subprocess.check_output(["git", "ls-remote", git_url, ref], text=True, timeout=15).strip()
            remote_head = out.split()[0] if out else ""
        except Exception as exc:
            remote_head = f"ls-remote-error: {exc}"
        meta[key] = {
            "repo": slug,
            "branch": branch,
            "sha": pinned_sha,
            "short_sha": pinned_sha[:12],
            "remote_head_at_fetch": remote_head,
        }
        print(f"COMMIT {key:20s} -> {pinned_sha[:12]} (remote HEAD={remote_head[:12]})")

    try:
        sha = subprocess.check_output(
            ["git", "-C", r"F:\VLA\lerobot", "rev-parse", "HEAD"],
            text=True,
            timeout=10,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "-C", r"F:\VLA\lerobot", "status", "--porcelain"],
            text=True,
            timeout=10,
        ).splitlines()
        meta["lerobot_local"] = {
            "repo": "F:/VLA/lerobot",
            "sha": sha,
            "short_sha": sha[:12],
            "dirty_files": [line.strip() for line in porcelain if line.strip()],
        }
        print(f"COMMIT lerobot_local        -> {sha[:12]} (dirty={len(meta['lerobot_local']['dirty_files'])})")
    except Exception as exc:
        meta["lerobot_local"] = {"error": str(exc)}
    return meta


def fetch_remote_snapshots(commits: dict[str, dict]) -> dict[str, dict]:
    manifest: dict[str, dict] = {}
    for repo_key, slug, branch, rel_path in REMOTE_FILES:
        sha = commits.get(repo_key, {}).get("sha") or branch
        raw_url = f"https://raw.githubusercontent.com/{slug}/{sha}/{rel_path}"
        out_path = SRC_DIR / repo_key / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            raw_bytes = http_get_bytes(raw_url, timeout=20)
            body = raw_bytes.decode("utf-8", errors="replace")
            out_path.write_bytes(raw_bytes)
            manifest[f"{repo_key}/{rel_path}"] = {
                "status": "ok",
                "url": raw_url,
                "local_path": str(out_path),
                "lines": len(body.splitlines()),
                "bytes": len(raw_bytes),
                "sha256": sha256_bytes(raw_bytes),
            }
            print(f"OK   {repo_key:18s} {rel_path} ({len(body.splitlines())} lines)")
        except urllib.error.HTTPError as exc:
            manifest[f"{repo_key}/{rel_path}"] = {"status": f"http_{exc.code}", "url": raw_url}
            print(f"HTTP {exc.code} {repo_key:16s} {rel_path}")
        except Exception as exc:
            manifest[f"{repo_key}/{rel_path}"] = {"status": f"err: {exc}", "url": raw_url}
            print(f"ERR  {repo_key:18s} {rel_path} -> {exc}")
    return manifest


def snapshot_local_robomimic() -> dict[str, dict]:
    out_dir = SRC_DIR / "robomimic_local_0.2.0"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "wsl",
        "-d",
        "Ubuntu-22.04",
        "-e",
        "bash",
        "-lc",
        "source ~/miniconda3/etc/profile.d/conda.sh && conda activate lerobot && PYTHONNOUSERSITE=1 python - <<'PY'\n"
        "import json, pathlib, robomimic\n"
        "from robomimic.config import config_factory\n"
        "root = pathlib.Path(robomimic.__file__).parent\n"
        "out = pathlib.Path('/mnt/f/vla/audit_phase3/sources/robomimic_local_0.2.0')\n"
        "rels = [\n"
        "    'config/base_config.py',\n"
        "    'config/bc_config.py',\n"
        "    'exps/templates/bc.json',\n"
        "    'models/base_nets.py',\n"
        "    'models/obs_core.py',\n"
        "]\n"
        "copied = []\n"
        "for rel in rels:\n"
        "    src = root / rel\n"
        "    if src.exists():\n"
        "        dst = out / rel\n"
        "        dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "        dst.write_bytes(src.read_bytes())\n"
        "        copied.append(rel)\n"
        "cfg = config_factory('bc')\n"
        "(out / 'bc_runtime_dump.json').write_text(json.dumps(cfg, indent=2))\n"
        "print('Local robomimic', robomimic.__version__, 'copied:', copied)\n"
        "PY",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    print(res.stdout.strip())
    if res.returncode != 0:
        print("WSL robomimic err:", res.stderr.strip())

    local_manifest: dict[str, dict] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(SRC_DIR).as_posix()
            raw = p.read_bytes()
            text = raw.decode("utf-8", errors="replace")
            local_manifest[rel] = {
                "status": "ok",
                "source": "wsl_conda_lerobot_robomimic_0.2.0",
                "version": "0.2.0",
                "local_path": str(p),
                "lines": len(text.splitlines()),
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
            }
    return local_manifest


def main() -> None:
    commits = verify_commits()
    manifest = fetch_remote_snapshots(commits)
    local_manifest = snapshot_local_robomimic()
    meta_path = ROOT / "sources" / "provenance.json"
    meta_path.write_text(
        json.dumps(
            {
                "commits": commits,
                "files": manifest,
                "local_files": local_manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Wrote provenance to {meta_path} "
        f"(remote={len(manifest)}, local={len(local_manifest)})"
    )


if __name__ == "__main__":
    main()
