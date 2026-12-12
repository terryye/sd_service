# Image Generation Gateway: Design

Status: implemented (gateway/, cluster/). Last updated 2026-11-05.

## 1. Purpose

A small web service that lets the dictionary app's backend request kids' illustrations, generated with SDXL on Northeastern's Explorer HPC cluster. Clients submit tasks over HTTP and poll for results. The gateway queues the tasks, batches them into Slurm GPU jobs, tracks the jobs, and serves the finished images.

**Goals:** simple API, durable queue, no lost tasks across restarts, efficient GPU use, safe for children's content.

**Non-goals:**
- **Real-time latency.** A task takes minutes: Slurm queue wait plus model load plus generation.
- **More than one gateway process.**
- **Image editing, or choosing between candidates.** The client picks; the gateway only generates and serves.
- **Deleting images automatically.**

## 2. Architecture

```
dictionary app backend ──HTTP──> Gateway (one process, always-on server, private address)
                                              ├─ API         submit, status, bulk status, health, result files
                                              ├─ SQLite      tasks (also the queue), batches
                                              ├─ Batcher     queued tasks -> batch -> sbatch
                                              └─ Poller      every 30 s: job state + progress (heartbeat)
                                                        │  outbound SSH / rsync only
                                                        ▼
                                              Explorer: neu_job.sh -> generate.py
                                              (batch.json in; images + progress.jsonl out)
```

- **All connections start at the gateway.** The cluster never contacts the gateway or a client.
- **The cluster doesn't need a public address, and neither do clients.** Only the gateway's API must be reachable by its clients.
- **One Slurm job serves many tasks,** because loading the model costs 1-2 minutes per job.

## 3. API

This is an internal service. Only the dictionary app's backend calls it, and app users never reach it directly. It listens on a private address and has no authentication.

### 3.1 Submit tasks

`POST /api/images/gen`

```json
{"tasks": [
  {"taskid": "apple-01", "prompt": "a shiny red apple, cartoon sticker",
   "filename_prefix": "apple", "count": 4, "on_duplicate": "reject"},
  {"taskid": "cat-01", "prompt": "a small orange cat, cartoon sticker", "on_duplicate": "replace"}
]}
```

| Field | Required | Default | Rules |
|---|---|---|---|
| `taskid` | yes | - | globally unique; `[A-Za-z0-9_-]`, 1-64 characters |
| `prompt` | yes | - | at most 77 tokens, SDXL's limit (about 50-60 words; see 7) |
| `negative_prompt` | no | empty | added after the built-in negative terms (7), never replacing them. `sdxl`: the whole negative prompt must fit in 77 tokens (about 17 left for `sticker` tasks, 45 for `none`). `qwen21`: giving one turns guidance on, about twice the time |
| `filename_prefix` | no | the taskid | `[A-Za-z0-9_-]`, 1-64 characters; files are `<prefix>_<n>.webp` |
| `count` | no | 1 | 1-4 candidate images |
| `on_duplicate` | no | `reject` | `reject` or `replace` (section 4.2) |
| `postprocess` | no | `sticker` | `sticker` (white background + pattern retry) or `none` |
| `seed` | no | random | seed for image 1; images 2..N derive their seeds from it. Similar, not identical, results across GPU types (see 12) |
| `style` | no | none | a LoRA style configured in `config.toml` (7.1); its trigger words are added in front of the prompt unless the prompt already contains them |
| `engine` | no | `default_engine` (`qwen21`) | `qwen21` or `sdxl` (7). A style decides it: a style's LoRA works with one engine only |

**Response:** `202`, with one entry per task, in request order. Each task is accepted or rejected on its own:

```json
{"tasks": [
  {"taskid": "apple-01", "result": "queued", "version": 1},
  {"taskid": "cat-01", "result": "queued", "version": 3, "replaced": true},
  {"taskid": "dog-01", "result": "rejected", "error": "taskid exists"}
]}
```

- **Whole-request errors:**
  - `400`: malformed JSON, or more than 100 tasks.
- **Per-task rejections** (`result: "rejected"`): an invalid field, an unknown `style`, `prompt too long` (over 77 tokens, counting the style's trigger words), `taskid exists` (with `on_duplicate: reject`), or `task is running` (a `replace` of a running task).

### 3.2 Status of one task

`GET /api/images/tasks/{taskid}`

```json
{"taskid": "apple-01", "result": "success", "version": 1,
 "created": "2026-11-05T14:00:02Z", "updated": "2026-11-05T14:06:40Z",
 "images": [
   {"url": "/results/apple-01/apple_1.webp?v=1", "seed": 99812, "result": "success"},
   {"url": "/results/apple-01/apple_2.webp?v=1", "seed": 31007, "result": "success"},
   {"url": "/results/apple-01/apple_3.webp?v=1", "seed": 55120, "result": "needs_review"},
   {"url": "/results/apple-01/apple_4.webp?v=1", "seed": 70411, "result": "success"}]}
```

This returns `404` if the taskid doesn't exist. While a task is `queued` or `running`, `images` is empty. A `failed` task has an `error` field.

### 3.3 Bulk status

`GET /api/images/tasks?ids=apple-01,cat-01,dog-99`

```json
{"tasks": [
  {"taskid": "apple-01", "result": "success", "version": 1, "images": [...]},
  {"taskid": "cat-01", "result": "running", "version": 3, "images": []},
  {"taskid": "dog-99", "result": "not_found"}
]}
```

At most 100 ids per call; more gives a `400`. Entries come back in the order requested, with the same objects as 3.2. Unknown ids come back as `not_found` rather than failing the whole call.

### 3.4 Health

`GET /api/health`

```json
{"status": "ok", "cluster": "reachable", "last_poll": "2026-11-05T14:02:30Z",
 "queued_tasks": 12, "queued_images": 40, "oldest_queued_age_s": 45,
 "batches_in_flight": 1, "disk_free_gb": 182.4, "styles": ["vector"],
 "warm_workers": [{"job_id": "11657408", "idle_left_s": 212}]}
```

`styles` lists the configured style names. `warm_workers` lists jobs waiting for another batch (6.5). `status` is `degraded` when the cluster has been unreachable for more than 5 minutes, or when free disk falls below a configured threshold.

### 3.4b Engines

`GET /api/engines`: the default engine and, per engine, its prompt limit and how it treats a negative prompt.

### 3.4a Styles

`GET /api/styles`

```json
{"styles": [{"name": "vector", "trigger": "color icon", "scale": 0.8,
             "hint": "keep prompts short and simple"}]}
```

The configured LoRA styles (7.1): what a task can pass as `style`, the trigger words added to its prompt, and how to prompt it.

### 3.5 Result files

`GET /results/{taskid}/{prefix}_{n}.webp?v={version}`

- **Format:** 1024×1024 WebP, quality 90, about 60 KB each.
- **Access:** open, like the rest of the API. The app backend downloads the images and serves them to its own users.
- **The `v` parameter** only defeats caches after a replace. The server always returns the current version.

### 3.6 Test page

`GET /` serves a single static HTML page for trying the service by hand. It's plain HTML and JavaScript with no build step, served by the gateway itself, so it calls the API on the same origin.

- **Form:** a prompt box; `count` (1-4); an optional `filename_prefix`; a style (from `GET /api/styles`); `postprocess` (sticker or none); and `on_duplicate`. Picking a style puts its trigger words at the start of the prompt box, replacing the previous style's, and shows its strength and prompting tip. The trigger can be moved anywhere in the prompt. The taskid is filled in as `test-<timestamp>` and can be edited. Submit sends `POST /api/images/gen` and shows the per-task answer, queued or the rejection reason.
- **Task list:** every task submitted from this browser, newest first. The list of taskids is kept in the browser's `localStorage`, so it survives a page reload. It refreshes every 5 seconds with one bulk status call, and stops refreshing once every task has finished.
- **Each row:** taskid, prompt, a status badge (`queued`, `running`, `success`, `needs_review`, `failed`), and the time since submission. A failed task shows its `error`.
- **Preview:** once a task is done, its candidates show as thumbnails, each marked `success` or `needs_review`. Clicking one opens the full 1024×1024 image.
- **Health strip** at the top, from `GET /api/health`: cluster reachable or not, queue length, batches in flight, and last poll time.

It's a testing aid with no state of its own; everything it shows comes from the API.

## 4. Task model

### 4.1 States

```
queued ──> running ──> success        (at least one image "success")
   ^          │   ├──> needs_review   (images exist, but all failed the pattern check)
   │          │   └──> failed         (generation failed 3 times; error says why)
   └──────────┘  batch ended before this task finished: back to queued (see 6.3)
```

Each image has its own `result`: `success` or `needs_review`. `needs_review` means the image still looked like a repeating pattern, or had an object cut off by the edge, after 4 tries. The image exists, but a person should look at it before using it.

### 4.2 Duplicate taskids (`on_duplicate`)

- **`reject`** (default): if the taskid exists, the task is rejected. The existing task is unchanged.
- **`replace`:** the existing task is overwritten with the new fields, and its `version` goes up by 1. What happens depends on the old task's state:

| Old state | Replace does |
|---|---|
| `queued` | updates the fields in place; the task stays in its queue position |
| `running` | rejected with `task is running`; the client resubmits after the task finishes |
| `success` / `needs_review` / `failed` | deletes the old images, resets `attempts`, and sets the task to `queued` |

The `version` only changes the result URLs (`?v=`), so caches fetch the new images.

## 5. Queue and batching

**The queue is the `tasks` table in SQLite.** A task's state is its place in the queue, so the queue and the status store are always the same data.

```sql
tasks(taskid TEXT PRIMARY KEY, prompt TEXT, filename_prefix TEXT,
      count INT, postprocess TEXT, seed INT, version INT, result TEXT,
      images JSON, error TEXT, attempts INT, batch_id TEXT,
      created TEXT, updated TEXT)
batches(batch_id TEXT PRIMARY KEY, slurm_job_id TEXT, job_name TEXT, state TEXT,
        tasks JSON,  -- [taskid, ...]
        submitted TEXT, last_progress TEXT, polled TEXT)
```

**The batcher** checks every 5 seconds. It forms batches when:
- **A job slot is free.** Up to `max_jobs` (4) batches are in flight at once, each in its own Slurm job with one GPU. The `gpu` partition's QoS allows 1 GPU per job, 4 GPUs and 4 running jobs per user, and 8 jobs queued or running; one job with several GPUs would need the `multigpu` partition, which RC grants only on request. The limits count all of the user's jobs, so `dev`, `prod`, warm jobs and jobs started by hand share them: a job over the limit waits in the queue.
- **And either limit is hit:** the queued tasks add up to 200 images, or the oldest queued task has waited 60 seconds (5 seconds while a job of its engine is warm, 6.5).

How batches are filled:
- **Everything queued goes,** spread over the free slots, until the slots run out; the rest waits for a slot.
- **Order:** first in, first out. One engine per batch, the oldest task's first.
- **Size:** an engine's queued images divided evenly over the free slots, but at least `split_min_images` (10) and at most 200 images, counted as the sum of `count`. A task is never split across batches. The minimum keeps a job's start-up (about 1.5 minutes once it has a GPU, Dec 2026) from outweighing its generation: 10 Qwen images take 1-2.5 minutes. So 200 queued images become four batches of 50 and finish in a quarter of the time, 40 images four batches of 10, and 24 images in tasks of 4 three batches of 8 (a task is never split, so a batch can fall just under the minimum).
- **Claiming:** in one transaction, the batcher sets the chosen tasks to `running`, records their `batch_id`, and inserts the batch row. Then it uploads and submits (section 6).

**Durability:** after a restart, the gateway reloads queued tasks and resumes polling in-flight batches from the `batches` table. Nothing is held only in memory.

**Scaling limit:** this design assumes exactly one gateway process. Several processes would need PostgreSQL (`FOR UPDATE SKIP LOCKED`) or a message broker.

## 6. Cluster interaction

### 6.1 The contract with the job

Paths below are relative to the environment's directory on the cluster, `~/neu_service/<env>/` (see 6.4). The gateway uploads `batches/<batch_id>/batch.json`:

```json
{"batch_id": "neu-prod-3fa9c2-000123",
 "styles": {"icon3d": {"lora": "icon3d-4623a4b46c63.safetensors", "scale": 1.0,
                       "embeddings": "icon3d-8707994599a5.emb.safetensors", "tokens": ["<s0>", "<s1>"]}},
 "tasks": [
  {"taskid": "apple-01", "version": 1, "prompt": "3d icon in the style of <s0><s1>, ...", "style": "icon3d",
   "count": 4, "seeds": [99812, 31007, 55120, 70411], "postprocess": "sticker", "filename_prefix": "apple"}]}
```

The job writes `out/<batch_id>/<taskid>/v<version>/<prefix>_<n>.webp`. After each task it appends one line to `out/<batch_id>/progress.jsonl`:

```json
{"taskid": "apple-01", "version": 1, "ts": "...",
 "images": [{"file": "apple_1.webp", "seed": 99812, "result": "success", "attempts": 1}, ...]}
```

`prompt` is the full prompt the model reads, trigger words included. `styles` holds only the styles this batch's tasks use. Generation is resumable: a re-run skips tasks that already appear in `progress.jsonl`.

### 6.2 Submitting

- **Slurm settings:** `sbatch --job-name=<batch_id> --dependency=singleton --export=ALL,NEU_IDLE_S=<idle_s>`, on the `gpu` partition with 1 GPU of a type the engine fits on (7). The time limit is `job_minutes` (90) plus the engine's time per image (15 s for `sdxl`, 40 s for `qwen21`), capped at 8 hours. Start-up alone has taken from under 2 to over 11 minutes depending on the node, one job with a 10-minute base timed out before generating anything, and a warm job (6.5) may serve further batches. Fair share is charged for time used, not for the limit.
- **Failed submissions:** `sbatch` can report a failure ("Unexpected message received") and still create the job, sometimes minutes later. So the gateway never resubmits blindly:
  - every submission of a batch reuses the same job name;
  - `--dependency=singleton` stops two copies from running at once;
  - `neu_job.sh` exits immediately unless it is the lowest job ID with that name.

  After a failed `sbatch`, the gateway looks up the batch's job name with `sacct` for up to 5 minutes, and only then submits again.

### 6.3 Poller (heartbeat)

The poller runs every 30 seconds and checks each in-flight batch, as one short SSH command per batch:

```
sacct -n -X -P -u <user> -S now-7days --name=<batch_id> -o JobID,State ; tail progress.jsonl
```

| What the poll sees | What the gateway does |
|---|---|
| SSH fails | retries; `cluster: unreachable` after 5 minutes of failures |
| `PENDING` | nothing; tasks stay `running` (handed to the cluster) |
| `RUNNING`, new progress lines | pulls the finished tasks' images, marks those tasks done |
| `out/<batch>/finished` exists | the batch is done, though its job may still be RUNNING (warm, 6.5); any task missing from progress is requeued |
| `COMPLETED` | pulls the remaining images; any task missing from progress is requeued |
| `FAILED` / `TIMEOUT` / `NODE_FAIL` / `CANCELLED` | unfinished tasks are requeued |

With a job slot free, the poll also reads the warm jobs' announcements (6.5), so a job that finished its batch while others still run is seen and gets the next batch.

**Requeueing and attempts.** Attempts count failures of *generation*, not of waiting:
- **Queue wait (`PENDING`):** never counts, and has no time limit.
- **Cluster unreachable, or `sbatch` errors:** never count.
- **A batch that ends while unfinished tasks remain:** each unfinished task goes back to `queued` with `attempts + 1`, or becomes `failed` when `attempts` reaches 3.
- **A hung job** is ended by its Slurm time limit, and is then handled the same way.
- **Pulling:** rsync from the transfer node, then check each file (it decodes as WebP, 1024×1024), then move it into `data/results/<taskid>/`. Only then is the task marked done.
- **Cleanup:** once a whole batch has been collected, the gateway deletes `batches/<batch_id>` and `out/<batch_id>` on the cluster, and cancels duplicate submissions by job ID. It never cancels by name, which would kill the job that ran the batch while it is warm. The gateway's disk is the permanent store, and the cluster home quota is 75 GB.

### 6.5 Warm workers (idle window)

Start-up (container, packages, loading SDXL) costs from under a minute to several minutes per job, plus the Slurm queue wait. So a job does not exit when its batch is done: it stays warm for `idle_s` (300 s) in case another batch comes.

- **The worker** writes `out/<batch>/finished`, then announces itself in `workers/<job_id>.json` (`idle_until`, `job_end`) and checks `inbox/<job_id>` every 2 s. It stops waiting early when less than 10 minutes remain before its Slurm time limit, and removes the announcement when it exits.
- **The batcher**, with a batch ready, reads the announcements and picks a RUNNING worker that is still warm for at least 15 s and has at least the engine's time per image (15 or 40 s) plus 10 minutes left before its time limit, and that holds no other in-flight batch: a hand-off not yet claimed must not be overwritten by a second one. It uploads `batch.json` and writes the batch ID into `inbox/<job_id>` (written as a temp file, then renamed). Otherwise it uses `sbatch`.
- **Claiming:** the worker renames `inbox/<job_id>`, an atomic step, then writes `out/<batch>/claimed` and runs the batch with the model already loaded. The poller tracks the batch by the worker's job ID.
- **No claim:** after `handoff_timeout_s` (90 s), or as soon as the worker's job ends, the poller deletes the inbox file and sends the batch through `sbatch`. If the file is gone because the worker claimed it at that moment, the next poll sees `claimed`. If the hand-off never arrived (the inbox write failed), the batch goes to `sbatch` after twice the timeout. None of this counts as an attempt.
- **Limits:** 5 minutes is well under IdleBot's 15-minute warning. A warm job holds a GPU and is charged to the account's fair share while it waits; `idle_s = 0` turns it off.

### 6.4 Cluster-side environment

```
~/neu_service/
  pytorch.sif        pinned copy of RC's PyTorch container (shared by all environments)
  hf_cache/          model weights (shared): SDXL about 7 GB; Qwen-Image-2.1's official configs, tokenizer
                     and VAE plus unsloth's INT8/FP8 weights, about 18 GB
  loras/             LoRA style files, named <style>-<first 12 hex of sha256> (shared)
  dev/  prod/        one directory per environment: cluster code, batches/, out/, logs/
```

- **One directory per environment.** The dev gateway (on the Mac) and the prod gateway (on the server) must not see each other's batches: they would overwrite each other's files, and the "lowest job ID with this name wins" rule would mix their jobs. So each environment has its own directory and its own batch and job-name prefix (`neu-dev-…`, `neu-prod-…`), set by `env` in the config. Each also has its own copy of the cluster code, so testing new code in dev never touches prod.
- **Batch IDs never repeat.** A batch ID is `neu-<env>-<database id>-<sequence>`, for example `neu-prod-3fa9c2-000123`. The database ID is 6 random hex digits made once when the gateway's SQLite file is created. Batch IDs are Slurm job names and folder names on the cluster, so a gateway that starts with a fresh `data/` (a new machine, a lost database) must not reuse the old one's names: sacct would show it the old jobs under its own batch's name, the "lowest job ID wins" rule would pick an old job as the worker, and the gateway would cancel its real job as a duplicate.
- **A pinned container.** RC can replace `/shared/container_repository/explorer/pytorch/pytorch_training.sif` at any time (it last changed on Oct 20, 2026), and a new torch or transformers inside it could break the pinned `diffusers`. The service runs from its own copy, `~/neu_service/pytorch.sif` (4.3 GB, one file, so shared storage handles it well). It is refreshed only on purpose, after testing in dev.
- **Python packages:** `diffusers==0.42.1`, `peft==0.21.2` (for LoRAs) and their few missing dependencies are installed into node-local `/tmp` in each job.
- **The model is copied to node-local `/tmp` before loading.** safetensors memory-maps the weights, so they are read by page faults when the model moves to the GPU, and from NFS each fault is a small network read: one job read at 7.7 MB/s and spent its whole time limit moving Qwen-Image-2.1 to the GPU. Reading the files ahead into the page cache was not enough, because on a busy node other jobs' cache pushed ours out first. Loading from the local copy then takes under a minute. With too little local disk an SDXL job loads from the shared cache instead; a Qwen job converts its weights there (see below), so without it the job fails.
- **A slow shared cache switches to Hugging Face.** The copy usually runs at 80-400 MB/s, or finishes in seconds when the node still holds the files in memory, but some hours it crawls at 5-11 MB/s (Dec 2026): a 33 GB copy then took 51 minutes, close to the hour after which IdleBot cancels a job whose GPU sits idle. Every cluster filesystem (`/home`, `/scratch`, `/projects`, `/shared`) is on the same VAST storage, and the epilog deletes a user's `/tmp` files when their last job on a node ends, so neither another folder nor a per-node cache helps. Compute nodes reach Hugging Face at about 230-280 MB/s, independent of that storage. So every 20 s the job checks the copy speed, and below 100 MB/s it downloads the files not yet copied from Hugging Face, pinned to a commit. If the download fails, the copy goes on. Files missing from the shared cache are downloaded the same way. SDXL has no file list and never downloads.
- **Qwen-Image-2.1 is loaded from quantized weights.** Qwen publishes no quantized version. The job takes the official repo's configs, tokenizer, scheduler and VAE, and from `unsloth/Qwen-Image-2.1-FP8` (pinned) the INT8 transformer (7.3 GB; torchao `Int8Tensor`, one scale per row) and the FP8 text encoder (9.4 GB, a plain cast). That is 18 GB to move instead of 33 GB. On local disk it converts them back to bf16 files in the official layout and loads them as before, so speed and GPU memory are unchanged and only the rounding of the weights differs: against the official weights the error is about 1% for the transformer and 3% for the text encoder (median relative error, 24 layers each). unsloth's INT8 text encoder uses a ComfyUI-only rotated format and is not used.
- **Disk:** the shared files take about 43 GB of the 75 GB home quota. Batch output is temporary and is removed after the gateway pulls it.

## 7. Image pipeline

Two engines; each task picks one (`engine`, default `default_engine` in `config.toml`). A batch holds one engine only, so a job loads one model, and a warm job (6.5) only takes batches of its own engine.

| | `qwen21` (default) | `sdxl` |
|---|---|---|
| Model | Qwen-Image-2.1, 40 steps, bf16 (from INT8/FP8 weights, see 6.4) | SDXL base 1.0 + fp16-fix VAE, 30 steps, guidance 6.0 |
| GPU, CPU memory | an H200 or an 80 GB A100 (about 40 GB of GPU memory), 96 GB. Slurm can't ask for either of two types, so the job asks for `gpu:1` and excludes every other GPU node, listed with `sinfo` at submit time | `gpu:1`, 32 GB |
| Prompt limit | 512 tokens (Qwen tokenizer) | 77 tokens (CLIP tokenizer); its text encoders silently ignore the rest |
| Negative prompt | none by default (the model is meant to run without guidance); a task's `negative_prompt` turns guidance on (`true_cfg_scale` 4.0, about twice the time) with the built-in terms included | always: the built-in terms plus the task's own |
| Speed per image | H200: about 6 s, 13 s with a negative prompt. A100 80 GB: about 15 s, 29 s with a negative prompt | H200: about 2 s |
| LoRA styles | none configured | `[[styles]]` with `engine = "sdxl"` |
| License | **non-commercial** (Qwen Research License: research and evaluation only) | CreativeML Open RAIL++-M |

Both run at 1024×1024 and go through the same postprocessing. A Qwen-Image-2.1 bake-off against SDXL and Qwen-Image-2512 (same prompts and seed) showed 2.1 drawing one clean object on white without the sticker tricks, and spelling words correctly. SDXL drew repeating patterns for 5 of 7 prompts.

- **Prompt length:** the gateway counts tokens at submit time with each engine's own tokenizer and rejects longer prompts with `prompt too long`, so a prompt is never cut off without the client knowing.
- **Negative prompt:** the gateway builds it: the kids' safety terms (32 SDXL tokens) always, the sticker terms for `sticker` tasks (60 together), then the task's own `negative_prompt`. It must fit in the engine's limit; a longer one is rejected with the room that was left. For `qwen21` it is sent only when the task gives one, so a plain `qwen21` task has no safety negative terms.
- **`postprocess: sticker`:**
  - whiten the background: the edge-connected flat background, holes that match it, stray specks, and the light grey haze of a soft shadow around the sticker;
  - check for a repeating pattern or an object cut off by the image edge, and if found, retry with the next seed, up to 4 tries;
  - if all tries fail, keep the image and mark it `needs_review`.
- **`postprocess: none`:** the raw SDXL output.
- **Saving:** all checks run on the full-quality image; the file is saved last, as WebP at quality 90.

### 7.1 Styles (LoRAs)

A style is a LoRA, configured once in `config.toml` and picked per task with `"style": "<name>"`. Adding a LoRA is a config change and a `deploy`, not a code change.

```toml
[[styles]]
name = "icon3d"                                       # what tasks ask for
source = "hf:linoyts/3d-icon-sdxl-lora/pytorch_lora_weights.safetensors"   # or "civitai:<version id>"
sha256 = "4623a4b4..."                                # required; deploy refuses a file that doesn't match
trigger = "3d icon in the style of <s0><s1>"          # added in front of the prompt
scale = 1.0                                           # LoRA strength, 0-2
embeddings = "hf:linoyts/3d-icon-sdxl-lora/embeddings.safetensors"         # optional, pivotal tuning
embeddings_sha256 = "87079945..."
embedding_tokens = ["<s0>", "<s1>"]
hint = "one simple subject"                           # optional: how to prompt it, shown by GET /api/styles
```

- **Download:** `deploy` fetches each file on the transfer node into `~/neu_service/loras/`, checks its SHA-256, and skips files already there. Civitai downloads use `[downloads] civitai_token`, sent over ssh's stdin so it never appears on a command line on the cluster.
- **Trigger words** are added in front of the prompt, unless the prompt already contains them (case-insensitive), so a client can place them itself; some LoRA creators recommend putting them at the end. They are part of the prompt the model reads, so the 77-token limit counts them. The gateway's tokenizer knows each style's embedding tokens, so `<s0>` counts as one token, as it does in the job.
- **In the job:** only the styles the batch uses are loaded, once, after the model; each task then switches the active LoRA (or turns LoRAs off for a plain task). Embeddings must be in the diffusers SDXL format: one safetensors file with `clip_l` and `clip_g` tensors.
- **Removing a style** from the config fails its still-queued tasks with `style '<name>' is no longer configured`.
- **Licenses** differ per LoRA (some require crediting the creator); check each one before using it in the app.

## 8. Security

**Input validation:**
- Taskid and prefix are limited to `[A-Za-z0-9_-]`, so no request can build a path like `../`.
- The server builds every file path itself.

**SSH from the gateway to Explorer:** the deploy server is treated as a trusted environment. The gateway uses a dedicated SSH key with no extra restrictions for now. Deleting that key's line in `~/.ssh/authorized_keys` on Explorer revokes its access.

**Network:** the service listens on a private address that only the app backend can reach. It is never exposed to app users or the internet.

## 9. Configuration

One file, `config.toml`, so the same code runs on a laptop and on the server:

```toml
[server]    listen = "127.0.0.1:8080"   data_dir = "./data"
[cluster]   user = "ye.te"   login_host = "login.explorer.northeastern.edu"
            xfer_host = "xfer.discovery.neu.edu"   ssh_key = "~/.ssh/ye.te-20261106T222717Z"   remote_dir = "~/neu_service"
            env = "dev"   # "prod" on the server; picks ~/neu_service/<env>/ and the neu-<env>- prefix
[queue]     max_batch_images = 200   max_jobs = 4   split_min_images = 10   max_wait_s = 60   max_attempts = 3
            idle_s = 300   handoff_timeout_s = 90   job_minutes = 90
[poll]      interval_s = 30   unreachable_after_s = 300
[limits]    max_tasks_per_request = 100   max_ids_per_status = 100   min_disk_free_gb = 10
[downloads] civitai_token = ""          # deploy only
[[styles]]  ...                         # one table per LoRA style, see 7.1
```

## 10. Implementation layout and testing

```
gateway/
  app.py        FastAPI routes (submit, status, bulk status, health, results, test page)
  static/index.html   the test page (3.6)
  service.py    task validation, the batcher and the poller (heartbeat, collecting, retries)
  db.py         SQLite schema, queue operations, state transitions
  cluster.py    ClusterBackend interface and SlurmBackend (SSH, rsync)
  config.py     config.toml
  __main__.py   `serve` and `deploy` commands
cluster/        neu_job.sh, generate.py, postprocess.py (deployed to ~/neu_service/<env>/)
tests/          FakeBackend (fake_cluster.py) and the unit tests
```

- **Stack:** Python 3.12, FastAPI with uvicorn, and the `sqlite3` module from the standard library. The batcher and poller are background tasks in the same process.
- **Unit tests** use `FakeBackend`, with no GPU or SSH. They cover:
  - validation and per-task rejection, including prompts over 77 tokens
  - dev and prod settings never touch each other's cluster directories or job names
  - duplicate `reject` and `replace` in every state, including rejecting a replace while running
  - batch formation (size and time limits, one batch at a time, first-in-first-out order)
  - collecting results while a batch is running
  - attempts: failed batches charge their unfinished tasks; queue wait never counts
  - failed and timed-out jobs
  - recovery after a restart
  - bulk status order and `not_found`
- **End-to-end test** against Explorer: several overlapping requests, from `curl` and the test page, including a replace of a finished task. Check that the images are correct and that each batch ran as exactly one Slurm job.

## 11. Deployment

1. Develop and test on the Mac with `listen = 127.0.0.1`.
2. Move to the always-on server:
   - copy the code, `config.toml` and the dedicated SSH key;
   - run as a systemd service, listening on a private address;
   - back up `data/` (the SQLite file and `results/`). It is the only copy of the images.
3. Watch `GET /api/health`: cluster reachability, queue age and free disk.

## 12. Notes

- **Seeds are not exactly reproducible across GPU types.** The same prompt and seed on a V100 and on an H200 can give slightly different images. A `seed` gives similar results, not identical files.
- **Usage counts against the account's fair share.** Every batch lowers the Slurm priority of the account it runs under, including the owner's own coursework jobs. At dictionary scale this is minor, but heavy use makes all of that account's jobs wait longer.
- **Model license.** SDXL base 1.0 is released under the CreativeML Open RAIL++-M license. It allows using the generated images in an app, but forbids certain uses; the course report, and the app if it is ever published, should mention it.

## 13. Open items

- **RC check:** before going live, confirm with the course instructor or RC (`rchelp@northeastern.edu`) that an automated service using a personal Explorer account for coursework is acceptable.
