#!/usr/bin/env python3
"""Trigger and inspect CircleCI parallel pentanomial SPRT workflows (`sprt_manual`).

Reads CircleCI Personal API token from `~/.circleci/APItoken` (never printed or logged).

Usage:
    python3 scripts/circleci_sprt.py run exp/gen9-hl768-sb120 --base main --rounds 75 --tc 8+0.08 --book-start 34001
    python3 scripts/circleci_sprt.py status [--pipeline-id <uuid>]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ORG_SLUG = "circleci/HPWETGuovrgFJwQKNBptnX"
PROJECT_SLUG = "circleci/HPWETGuovrgFJwQKNBptnX/QxLY3YFzdYRp7fKHj3x2P7"


def api_req(token: str, method: str, path: str, payload: dict | None = None) -> dict:
    url = path if path.startswith("http") else f"https://circleci.com{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Circle-Token": token}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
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
    params = {
        "run_sprt": True,
        "sprt_new_ref": args.new_ref,
        "sprt_base_ref": args.base,
        "sprt_rounds_per_shard": args.rounds,
        "sprt_tc": args.tc,
        "sprt_hash_mb": args.hash_mb,
        "sprt_threads": args.threads,
        "sprt_concurrency": args.concurrency,
        "sprt_book_start": args.book_start,
    }
    body = {
        "definition_id": def_id,
        "config": {"branch": args.config_branch},
        "checkout": {"branch": args.config_branch},
        "parameters": params,
    }
    res = api_req(token, "POST", f"/api/v2/project/{PROJECT_SLUG}/pipeline/run", body)
    pnum = res.get("number")
    pid = res.get("id")
    print(f"Triggered CircleCI SPRT pipeline #{pnum} (id={pid})")
    print(f"  New: {args.new_ref} vs Base: {args.base} | 30 shards x {args.rounds} rounds ({30 * args.rounds * 2} games) @ {args.tc} (book_start={args.book_start})")
    print(f"  UI: https://app.circleci.com/pipelines/{PROJECT_SLUG}/{pnum}")
    return 0


def cmd_status(token: str, args: argparse.Namespace) -> int:
    if args.pipeline_id:
        pid = args.pipeline_id
        pnum = "?"
    else:
        pipes = api_req(token, "GET", f"/api/v2/project/{PROJECT_SLUG}/pipeline").get("items", [])
        pid = None
        pnum = "?"
        for p in pipes[:10]:
            wfs = api_req(token, "GET", f"/api/v2/pipeline/{p['id']}/workflow").get("items", [])
            if any(w.get("name") == "sprt_manual" for w in wfs):
                pid = p["id"]
                pnum = p.get("number", "?")
                break
        if not pid:
            print("No sprt_manual pipeline found.")
            return 1

    meta = api_req(token, "GET", f"/api/v2/pipeline/{pid}")
    pnum = meta.get("number", pnum)
    if meta.get("errors"):
        print(f"Pipeline #{pnum} ({meta.get('state')}) ERRORS:")
        for e in meta["errors"]:
            print(f"  - {e.get('type')}: {e.get('message')}")
    wfs = api_req(token, "GET", f"/api/v2/pipeline/{pid}/workflow").get("items", [])
    if not wfs:
        print(f"Pipeline #{pnum} ({meta.get('state')}): no workflows yet.")
    for wf in wfs:
        print(f"Pipeline #{pnum} | Workflow {wf['name']} ({wf['id']}): {wf['status']}")
        print(f"  UI: https://app.circleci.com/pipelines/{PROJECT_SLUG}/{pnum}/workflows/{wf['id']}")
        jobs = api_req(token, "GET", f"/api/v2/workflow/{wf['id']}/job").get("items", [])
        for j in jobs:
            print(f"  - {j['name']} (#{j.get('job_number', '-')}): {j['status']}")
            if j["name"] == "sprt_summarize" and j["status"] == "success" and j.get("job_number"):
                arts = api_req(token, "GET", f"/api/v2/project/{PROJECT_SLUG}/{j['job_number']}/artifacts").get("items", [])
                for a in arts:
                    if a["path"].endswith("sprt_summary.md"):
                        req = urllib.request.Request(a["url"], headers={"Circle-Token": token})
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            print("\n" + resp.read().decode("utf-8"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Trigger and inspect CircleCI SPRT runs.")
    parser.add_argument("--token-file", default=os.path.expanduser("~/.circleci/APItoken"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Trigger a 30-shard parallel SPRT run on CircleCI.")
    p_run.add_argument("new_ref", help="Candidate branch/ref")
    p_run.add_argument("--base", default="main", help="Baseline branch/ref (default: main)")
    p_run.add_argument("--rounds", type=int, default=20, help="Rounds per shard (30 * rounds * 2 games; 20 = 1,200 Stage-1, 34 = 2,040 Stage-2)")
    p_run.add_argument("--tc", default="8+0.08")
    p_run.add_argument("--hash-mb", type=int, default=16)
    p_run.add_argument("--threads", type=int, default=1)
    p_run.add_argument("--concurrency", type=int, default=2)
    p_run.add_argument("--book-start", type=int, default=34001)
    p_run.add_argument("--config-branch", default="main")

    p_st = sub.add_parser("status", help="Show latest CircleCI SPRT workflow status and summary.")
    p_st.add_argument("--pipeline-id", default="")

    args = parser.parse_args()
    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    if args.cmd == "run":
        return cmd_run(token, args)
    return cmd_status(token, args)


if __name__ == "__main__":
    raise SystemExit(main())
