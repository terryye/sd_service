#!/usr/bin/env python3
"""Client for the neu_service image gateway. Standard library only.

Every task runs on Qwen-Image-2.1 (engine "qwen21"); callers cannot pick the model or a style.

Commands (all print JSON to stdout):
  info                      gateway health and queue length
  gen    [task options]     submit one task (or --tasks-file), wait, download the images
  submit [task options]     submit only; prints the taskids
  wait   TASKID...          wait until the tasks finish, then download the images
  status TASKID...          current status, no waiting

Exit codes: 0 every task succeeded, 1 a task was rejected, failed or needs review,
2 timed out waiting, 3 gateway unreachable or returned an error.

The gateway URL comes from --url, else $NEU_GATEWAY_URL, else http://127.0.0.1:8080.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8080"
DONE = {"success", "needs_review", "failed", "not_found"}
ENGINE = "qwen21"
LOCKED = ("engine", "style")  # the model is fixed; styles are SDXL LoRAs
MAX_IDS = 100


class GatewayError(Exception):
    pass


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            try:
                message = json.load(e).get("error", e.reason)
            except ValueError:
                message = e.reason
            raise GatewayError(f"{method} {path}: HTTP {e.code}: {message}") from None
        except (urllib.error.URLError, OSError) as e:
            raise GatewayError(f"cannot reach the gateway at {self.base}: {e}") from None

    def get(self, path: str) -> dict:
        return self._request("GET", path)

    def submit(self, tasks: list[dict]) -> list[dict]:
        out = []
        for i in range(0, len(tasks), MAX_IDS):
            out += self._request("POST", "/api/images/gen", {"tasks": tasks[i:i + MAX_IDS]})["tasks"]
        return out

    def status(self, ids: list[str]) -> list[dict]:
        out = []
        for i in range(0, len(ids), MAX_IDS):
            chunk = ",".join(ids[i:i + MAX_IDS])
            out += self.get("/api/images/tasks?ids=" + urllib.parse.quote(chunk, safe=","))["tasks"]
        return out

    def download(self, url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            with urllib.request.urlopen(self.base + url, timeout=60) as resp, open(tmp, "wb") as f:
                f.write(resp.read())
        except (urllib.error.URLError, OSError) as e:
            tmp.unlink(missing_ok=True)
            raise GatewayError(f"download {url}: {e}") from None
        tmp.replace(dest)


def make_taskid(prompt: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")[:30].strip("-") or "img"
    return f"{slug}-{time.strftime('%Y%m%d%H%M%S')}-{secrets.token_hex(3)}"


def task_from_args(a: argparse.Namespace) -> dict:
    task = {"taskid": a.taskid or make_taskid(a.prompt), "prompt": a.prompt}
    for key in ("count", "postprocess", "seed", "negative_prompt"):
        if getattr(a, key) is not None:
            task[key] = getattr(a, key)
    if a.prefix:
        task["filename_prefix"] = a.prefix
    if a.replace:
        task["on_duplicate"] = "replace"
    return task


def load_tasks(a: argparse.Namespace) -> list[dict]:
    if a.tasks_file:
        tasks = json.loads(Path(a.tasks_file).read_text())
        if isinstance(tasks, dict):
            tasks = tasks.get("tasks", [])
        for t in tasks:
            locked = [k for k in LOCKED if k in t]
            if locked:
                raise SystemExit(f"task {t.get('taskid', '?')}: {', '.join(locked)} not allowed;"
                                 f" every task uses {ENGINE}")
            t.setdefault("taskid", make_taskid(t.get("prompt", "")))
    else:
        if not a.prompt:
            raise SystemExit("give --prompt or --tasks-file")
        tasks = [task_from_args(a)]
    return [{**t, "engine": ENGINE} for t in tasks]


def wait_for(client: Client, ids: list[str], timeout: float, interval: float) -> tuple[list[dict], bool]:
    deadline = time.monotonic() + timeout
    while True:
        try:
            views = client.status(ids)
        except GatewayError as e:  # tolerate a gateway restart while waiting
            print(f"warning: {e}; retrying", file=sys.stderr)
            views = None
        if views is not None and all(v["result"] in DONE for v in views):
            return views, True
        if time.monotonic() >= deadline:
            return views or [{"taskid": i, "result": "unknown"} for i in ids], False
        if views is not None:
            pending = [v["taskid"] for v in views if v["result"] not in DONE]
            print(f"waiting on {len(pending)} task(s): {', '.join(pending[:5])}", file=sys.stderr)
        time.sleep(interval)


def fetch(client: Client, views: list[dict], out: Path) -> None:
    """Download every image and add its local path as `file` to the image entry."""
    for v in views:
        for img in v.get("images", []):
            name = img["url"].split("?")[0].rsplit("/", 1)[-1]
            dest = out / v["taskid"] / name
            client.download(img["url"], dest)
            img["file"] = str(dest.resolve())


def exit_code(views: list[dict], finished: bool) -> int:
    if not finished:
        return 2
    return 0 if all(v.get("result") == "success" for v in views) else 1


def emit(obj) -> None:
    json.dump(obj, sys.stdout, indent=2)
    print()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("NEU_GATEWAY_URL", DEFAULT_URL))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info")

    def waiting(sp):
        sp.add_argument("--out", default="neu_images", help="download folder (default ./neu_images)")
        sp.add_argument("--timeout", type=float, default=3600, help="seconds to wait (default 3600)")
        sp.add_argument("--interval", type=float, default=15, help="seconds between polls")

    for name in ("gen", "submit"):
        sp = sub.add_parser(name)
        sp.add_argument("--prompt")
        sp.add_argument("--tasks-file", help="JSON list of task objects (API field names)")
        sp.add_argument("--taskid")
        sp.add_argument("--count", type=int)
        sp.add_argument("--postprocess", choices=["sticker", "none"])
        sp.add_argument("--seed", type=int)
        sp.add_argument("--negative-prompt", dest="negative_prompt")
        sp.add_argument("--prefix", help="filename prefix (default: the taskid)")
        sp.add_argument("--replace", action="store_true", help="overwrite an existing taskid")
        if name == "gen":
            waiting(sp)

    for name in ("wait", "status"):
        sp = sub.add_parser(name)
        sp.add_argument("taskids", nargs="+")
        if name == "wait":
            waiting(sp)

    a = p.parse_args()
    client = Client(a.url)
    try:
        if a.cmd == "info":
            health = client.get("/api/health")
            health.pop("styles", None)  # SDXL-only; not available to callers
            emit({"health": health, "engine": ENGINE})
            return 0
        if a.cmd == "status":
            views = client.status(a.taskids)
            emit({"tasks": views})
            return 0
        if a.cmd in ("gen", "submit"):
            answers = client.submit(load_tasks(a))
            rejected = [r for r in answers if r["result"] == "rejected"]
            queued = [r["taskid"] for r in answers if r["result"] != "rejected"]
            if a.cmd == "submit" or not queued:
                emit({"tasks": answers})
                return 1 if rejected else 0
            ids = queued
        else:
            rejected, ids = [], a.taskids
        views, finished = wait_for(client, ids, a.timeout, a.interval)
        fetch(client, views, Path(a.out))
        emit({"finished": finished, "tasks": rejected + views})
        return 1 if rejected and finished else exit_code(views, finished)
    except GatewayError as e:
        emit({"error": str(e)})
        return 3


if __name__ == "__main__":
    sys.exit(main())
