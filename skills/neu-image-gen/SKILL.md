---
name: neu-image-gen
description: Generate kids' dictionary illustrations (one subject, pure white background, 1024x1024 WebP stickers) through the neu_service image gateway, which runs Qwen-Image-2.1 on GPUs of Northeastern's Explorer cluster. Use whenever a task needs a new illustration, sticker, icon or picture-book image for a word or concept, needs to regenerate or replace one, or needs to check on image tasks already submitted to the gateway. Results take minutes, not seconds.
---

# neu_service image generation

The gateway is an HTTP service that queues prompts, batches them into Slurm GPU jobs, and serves the finished images. It has no authentication and is only reachable on a private address. Every image is made by Qwen-Image-2.1; the model is fixed and cannot be chosen.

- **Gateway URL:** `$NEU_GATEWAY_URL`, default `http://127.0.0.1:8080`. All commands below take `--url` to override it.
- **Client:** `neugen.py` in this skill's directory. It uses only the Python 3 standard library, prints JSON on stdout and progress on stderr.
- **Latency:** a batch starts after 60 s of queueing (or at 200 images), then waits for a GPU and loads the model. Expect about 3-15 minutes for the first image, and longer when the cluster is busy. A job that has just finished a batch stays warm for 5 minutes, so tasks submitted soon after are faster. Never treat a task as stuck just because it has been `running` for 10 minutes.

## Quick start

```bash
NEUGEN=<this skill's directory>/neugen.py
python3 $NEUGEN info            # gateway health and queue length: check this first
python3 $NEUGEN gen --prompt "a cute cartoon sticker of a red apple, single object, white background" \
    --count 2 --out ./images    # submit, wait, download; prints each image's local `file` path
```

`gen` blocks until every task finishes (default timeout 3600 s). If your shell has a shorter command timeout, run it in the background, or split it up:

```bash
python3 $NEUGEN submit --prompt "..." --taskid apple-01      # returns immediately
python3 $NEUGEN wait apple-01 --out ./images --timeout 540   # exit code 2 means "still running, call wait again"
python3 $NEUGEN status apple-01                              # one look, no waiting, no download
```

**Exit codes:** `0` every task succeeded; `1` a task was rejected, failed, or came back `needs_review`, or an id is unknown; `2` timed out while tasks are still queued or running (they keep going, so call `wait` again); `3` the gateway is unreachable or returned an error.

## Task options

| Option | API field | Default | Notes |
|---|---|---|---|
| `--prompt` | `prompt` | required | up to 512 tokens. Longer prompts are rejected, never silently cut |
| `--taskid` | `taskid` | generated from the prompt | unique; `A-Z a-z 0-9 _ -`, 1-64 characters. Pick a meaningful one (for example `apple-01`) when your service needs to find the task again |
| `--count` | `count` | 1 | 1-4 candidate images; your service picks the best |
| `--postprocess` | `postprocess` | `sticker` | `sticker`: whitens the background, retries images that look like a repeating pattern or are cut off by the edge. `none`: raw output, best for full scenes |
| `--negative-prompt` | `negative_prompt` | none | things to avoid; the built-in kids' safety terms are added to it. Giving one doubles the generation time, so use it only when a first try shows a problem |
| `--seed` | `seed` | random | seed for image 1; reruns are similar, not identical, across GPU types |
| `--prefix` | `filename_prefix` | the taskid | files are `<prefix>_<n>.webp` |
| `--replace` | `on_duplicate: replace` | reject | overwrite an existing taskid. It is rejected while that task is `running` |

**Many tasks at once:** put a JSON list of task objects (API field names above) in a file and pass `--tasks-file tasks.json` to `gen` or `submit`. One call is better than many: the gateway batches them into one GPU job. The client splits lists longer than 100. A task with an `engine` or `style` field is refused.

## Reading results

`gen` and `wait` print `{"finished": true, "tasks": [...]}`. Each task has a `result`:

| `result` | Meaning | What to do |
|---|---|---|
| `success` | at least one image passed the checks | use images whose own `result` is `success` |
| `needs_review` | images exist, but every one still looked like a pattern or was cut off after 4 tries | have a person look, or resubmit with `--replace` and a reworded prompt |
| `failed` | generation failed 3 times; `error` says why | fix the cause if the error names one, then `--replace` |
| `rejected` | not accepted; `error` says why (bad field, `prompt too long`, `taskid exists`) | fix the request; for `taskid exists` use a new taskid or `--replace` |
| `not_found` | the gateway has no such taskid | check the id |

Each image has `url` (on the gateway), `seed`, its own `result`, and `file` (the downloaded copy, under `--out/<taskid>/`). The gateway keeps every image, so downloading again later is fine.

## Writing prompts

- Describe one subject plainly: what it is, its colour, its pose. Add "cute cartoon sticker", "single object", "white background" for dictionary stickers.
- Qwen-Image-2.1 follows long, specific descriptions well and spells words correctly, so text on an object (a sign, a label) can be asked for in quotes.
- This is a children's app. Keep subjects friendly and age appropriate. Safety negative terms are only applied when a task gives a negative prompt, so the prompt itself must keep content suitable.

## When something is wrong

- Exit code 3, or `info` fails: the gateway is not running or not reachable at that URL. Do not retry in a tight loop; report it.
- `info` shows `"status": "degraded"`: the cluster has been unreachable for over 5 minutes, or the gateway is low on disk. Tasks stay queued and resume on their own once it recovers.
- `"cluster": "unknown"` right after the gateway starts is normal until its first poll (30 s).

## Raw HTTP

For a service that calls the API directly instead of through `neugen.py`. Always send `"engine": "qwen21"` and never a `style`:

```
POST /api/images/gen                 {"tasks": [{"taskid": "...", "prompt": "...", "engine": "qwen21", ...}]}
                                     -> 202 {"tasks": [{"taskid", "result": "queued"|"rejected", "version", "error"?}]}
GET  /api/images/tasks/{taskid}      -> one task, 404 if unknown
GET  /api/images/tasks?ids=a,b,c     -> {"tasks": [...]} in request order, at most 100 ids
GET  /api/health
GET  /results/{taskid}/{prefix}_{n}.webp?v={version}
```

Whole-request errors come back as `{"error": "..."}` with status 400. Poll at most every 15-30 s; the gateway itself only checks the cluster every 30 s.
