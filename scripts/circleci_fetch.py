#!/usr/bin/env python3
"""Download all CircleCI datagen shard `.txt.gz` artifacts from a completed workflow/pipeline.

Reads your CircleCI Personal API token from `~/.circleci/APItoken` (never printed or logged).

Usage:
    python3 scripts/circleci_fetch.py --org-slug circleci/HPWETGuovrgFJwQKNBptnX --out testdata/cci_raw
    python3 scripts/circleci_fetch.py --workflow-id <uuid> --out testdata/cci_raw
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def api_get(token: str, path: str) -> dict:
    url = path if path.startswith("http") else f"https://circleci.com{path}"
    req = urllib.request.Request(url, headers={"Circle-Token": token})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(token: str, url: str, dst: Path) -> tuple[str, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        return dst.name, dst.stat().st_size
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(url, headers={"Circle-Token": token})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fout:
                total = 0
                while chunk := resp.read(1024 * 1024):
                    fout.write(chunk)
                    total += len(chunk)
            tmp.replace(dst)
            return dst.name, total
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * attempt)
    raise RuntimeError("unreachable")


def find_latest_workflow(token: str, org_slug: str) -> tuple[str, str]:
    pipes = api_get(token, f"/api/v2/pipeline?org-slug={org_slug}").get("items", [])
    if not pipes:
        raise RuntimeError(f"no pipelines found for {org_slug}")
    for pipe in pipes:
        wfs = api_get(token, f"/api/v2/pipeline/{pipe['id']}/workflow").get("items", [])
        for wf in wfs:
            if "datagen" in wf.get("name", ""):
                return wf["id"], wf["project_slug"]
    raise RuntimeError("no datagen workflow found in recent pipelines")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch CircleCI datagen shard artifacts.")
    parser.add_argument(
        "--token-file",
        default=os.path.expanduser("~/.circleci/APItoken"),
        help="Path to CircleCI Personal API token file.",
    )
    parser.add_argument(
        "--org-slug",
        default="circleci/HPWETGuovrgFJwQKNBptnX",
        help="CircleCI organization slug.",
    )
    parser.add_argument("--workflow-id", default="", help="Specific workflow UUID (optional).")
    parser.add_argument("--out", required=True, help="Output directory for downloaded .txt.gz shards.")
    args = parser.parse_args()

    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    if args.workflow_id:
        wf_meta = api_get(token, f"/api/v2/workflow/{args.workflow_id}")
        wf_id = args.workflow_id
        project_slug = wf_meta["project_slug"]
    else:
        wf_id, project_slug = find_latest_workflow(token, args.org_slug)

    print(f"Fetching jobs for workflow {wf_id} ({project_slug})...")
    jobs = api_get(token, f"/api/v2/workflow/{wf_id}/job").get("items", [])
    datagen_jobs = [j for j in jobs if j.get("name") == "datagen" and j.get("job_number")]
    if not datagen_jobs:
        print("error: no completed datagen jobs found", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    tasks: list[tuple[str, Path]] = []
    for job in datagen_jobs:
        jnum = job["job_number"]
        status = job.get("status")
        arts = api_get(token, f"/api/v2/project/{project_slug}/{jnum}/artifacts").get("items", [])
        print(f"  job #{jnum} ({status}): {len(arts)} artifact(s)")
        for a in arts:
            if a["path"].endswith(".txt.gz"):
                fname = f"job{jnum}_node{a['node_index']}_{Path(a['path']).name}"
                tasks.append((a["url"], out_dir / fname))

    if not tasks:
        print("error: no .txt.gz artifacts found yet", file=sys.stderr)
        return 1

    print(f"Downloading {len(tasks)} shard artifact(s) into {out_dir}...")
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(download_file, token, url, dst) for url, dst in tasks]
        for fut in futs:
            name, sz = fut.result()
            total_bytes += sz
            print(f"  saved {name} ({sz / (1024 * 1024):.1f} MiB)")

    print(f"Done: {len(tasks)} shards ({total_bytes / (1024 * 1024):.1f} MiB total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
