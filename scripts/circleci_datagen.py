#!/usr/bin/env python3
"""Trigger, monitor, and collect CircleCI 30-shard Gen-8 datagen runs into Kaggle `mharrow/chess-rs-gen8`.

Reads CircleCI Personal API token from `~/.circleci/APItoken` (never printed or logged).

Usage:
    python3 scripts/circleci_datagen.py run --games-per-shard 15000 --nodes 6000 --seed-offset 91000000
    python3 scripts/circleci_datagen.py status [--pipeline-id <uuid>]
    python3 scripts/circleci_datagen.py collect <pipeline-id> <batch-label>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_SLUG = "circleci/HPWETGuovrgFJwQKNBptnX/QxLY3YFzdYRp7fKHj3x2P7"
REPO_ROOT = Path(__file__).resolve().parent.parent


def api_req(token: str, method: str, path: str, payload: dict | None = None) -> dict:
    url = path if path.startswith("http") else f"https://circleci.com{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Circle-Token": token}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {method} {path}: {body}") from e


def cmd_run(token: str, args: argparse.Namespace) -> int:
    proj = api_req(token, "GET", f"/api/v2/project/{PROJECT_SLUG}")
    proj_id = proj["id"]
    defs = api_req(token, "GET", f"/api/v2/projects/{proj_id}/pipeline-definitions").get("items", [])
    if not defs:
        raise RuntimeError(f"No pipeline definitions found for project {proj_id}")
    def_id = defs[0]["id"]
    body = {
        "definition_id": def_id,
        "config": {"branch": args.branch},
        "checkout": {"branch": args.branch},
        "parameters": {
            "run_datagen": True,
            "games_per_shard": args.games_per_shard,
            "nodes": args.nodes,
            "seed_offset": args.seed_offset,
        },
    }
    res = api_req(token, "POST", f"/api/v2/project/{PROJECT_SLUG}/pipeline/run", body)
    pnum = res.get("number")
    pid = res.get("id")
    print(f"Triggered CircleCI datagen pipeline #{pnum} (id={pid})")
    print(
        f"  30 shards x {args.games_per_shard} games @ {args.nodes} nodes "
        f"(seed_offset={args.seed_offset}, branch={args.branch})"
    )
    print(f"  UI: https://app.circleci.com/pipelines/{PROJECT_SLUG}/{pnum}")
    return 0


def find_datagen_pipeline(token: str, pipeline_id: str) -> tuple[str, int | str]:
    if pipeline_id:
        meta = api_req(token, "GET", f"/api/v2/pipeline/{pipeline_id}")
        return pipeline_id, meta.get("number", "?")
    pipes = api_req(token, "GET", f"/api/v2/project/{PROJECT_SLUG}/pipeline").get("items", [])
    for p in pipes[:15]:
        wfs = api_req(token, "GET", f"/api/v2/pipeline/{p['id']}/workflow").get("items", [])
        if any(w.get("name") == "datagen_manual" for w in wfs):
            return p["id"], p.get("number", "?")
    raise RuntimeError("No datagen_manual pipeline found.")


def cmd_status(token: str, args: argparse.Namespace) -> int:
    pid, pnum = find_datagen_pipeline(token, args.pipeline_id)
    wfs = api_req(token, "GET", f"/api/v2/pipeline/{pid}/workflow").get("items", [])
    for wf in wfs:
        print(f"Pipeline #{pnum} | Workflow {wf['name']} ({wf['id']}): {wf['status']}")
        print(f"  UI: https://app.circleci.com/pipelines/{PROJECT_SLUG}/{pnum}/workflows/{wf['id']}")
        jobs = api_req(token, "GET", f"/api/v2/workflow/{wf['id']}/job").get("items", [])
        for j in jobs:
            print(f"  - {j['name']} (#{j.get('job_number', '-')}): {j['status']}")
    return 0


def list_all_artifacts(token: str, job_number: int) -> list[dict]:
    items: list[dict] = []
    page_token: str | None = None
    while True:
        qs = f"?page-token={urllib.parse.quote(page_token)}" if page_token else ""
        res = api_req(token, "GET", f"/api/v2/project/{PROJECT_SLUG}/{job_number}/artifacts{qs}")
        items.extend(res.get("items", []))
        page_token = res.get("next_page_token")
        if not page_token:
            break
    return items


def cmd_collect(token: str, args: argparse.Namespace) -> int:
    pid, pnum = find_datagen_pipeline(token, args.pipeline_id)
    wfs = api_req(token, "GET", f"/api/v2/pipeline/{pid}/workflow").get("items", [])
    datagen_job = None
    for wf in wfs:
        if wf.get("name") != "datagen_manual":
            continue
        for j in api_req(token, "GET", f"/api/v2/workflow/{wf['id']}/job").get("items", []):
            if j["name"] == "datagen":
                datagen_job = j
                break
    if not datagen_job:
        raise RuntimeError(f"No datagen job found in pipeline #{pnum}")
    if datagen_job["status"] != "success":
        raise RuntimeError(f"Datagen job #{datagen_job.get('job_number')} status is {datagen_job['status']} (not success)")

    job_num = int(datagen_job["job_number"])
    arts = [a for a in list_all_artifacts(token, job_num) if a["path"].endswith(".txt.gz")]
    if not arts:
        raise RuntimeError(f"No .txt.gz artifacts found for job #{job_num}")
    print(f"==> Downloading {len(arts)} shard artifacts from CircleCI pipeline #{pnum} (job #{job_num})...")

    tmp_dir = Path(f"/tmp/gen8_cci_{args.label}_raw")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    gz_paths: list[str] = []
    for a in sorted(arts, key=lambda x: x["path"]):
        fname = Path(a["path"]).name
        dst = tmp_dir / fname
        req = urllib.request.Request(a["url"], headers={"Circle-Token": token})
        with urllib.request.urlopen(req, timeout=180) as resp, open(dst, "wb") as out:
            shutil.copyfileobj(resp, out)
        gz_paths.append(str(dst))

    out_data = REPO_ROOT / "testdata" / f"gen8_cci_{args.label}.data"
    print(f"==> Packing {len(gz_paths)} shards into {out_data}...")
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "kaggle" / "pack_bullet.py"), "--out", str(out_data), *gz_paths],
        check=True,
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)

    stage_dir = REPO_ROOT / "testdata" / "kaggle_gen8"
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_file = stage_dir / out_data.name
    if staged_file.exists():
        staged_file.unlink()
    os.link(out_data, staged_file)

    files = sorted(glob.glob(str(stage_dir / "*.data")))
    tot = sum(os.path.getsize(f) // 32 for f in files)
    summary = (
        f"{tot:,d} positions across {len(files)} Gen-8 batch(es) "
        f"({tot * 32 / (1024**3):.2f} GiB) -> Combined Gen6+7+8 = {tot + 236_604_470:,d}"
    )
    print(f"==> Gen-8 dataset total: {summary}")

    kaggle_bin = REPO_ROOT / "tools" / "kaggle-venv" / "bin" / "kaggle"
    if not args.no_upload and kaggle_bin.exists():
        print("==> Uploading new version to Kaggle dataset mharrow/chess-rs-gen8...")
        subprocess.run(
            [
                str(kaggle_bin),
                "datasets",
                "version",
                "-p",
                str(stage_dir),
                "-m",
                f"Add CircleCI Gen-8 {args.label} ({summary})",
                "--dir-mode",
                "skip",
            ],
            check=True,
        )
        print("==> Uploaded to Kaggle mharrow/chess-rs-gen8!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Trigger, monitor, and collect CircleCI 30-shard datagen runs.")
    parser.add_argument("--token-file", default=os.path.expanduser("~/.circleci/APItoken"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Trigger a 30-shard datagen pipeline on CircleCI.")
    p_run.add_argument("--games-per-shard", type=int, default=15000)
    p_run.add_argument("--nodes", type=int, default=6000)
    p_run.add_argument("--seed-offset", type=int, required=True)
    p_run.add_argument("--branch", default="main")

    p_st = sub.add_parser("status", help="Inspect CircleCI datagen workflow status.")
    p_st.add_argument("--pipeline-id", default="")

    p_col = sub.add_parser("collect", help="Download, pack, and upload CircleCI datagen artifacts to Kaggle.")
    p_col.add_argument("pipeline_id", help="CircleCI pipeline UUID")
    p_col.add_argument("label", help="Short batch label (e.g. c1, c2)")
    p_col.add_argument("--no-upload", action="store_true")

    args = parser.parse_args()
    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    if args.cmd == "run":
        return cmd_run(token, args)
    if args.cmd == "status":
        return cmd_status(token, args)
    return cmd_collect(token, args)


if __name__ == "__main__":
    raise SystemExit(main())
