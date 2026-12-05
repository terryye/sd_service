"""cluster/generate.py against the job contract (DESIGN.md 6.1), with fake torch and diffusers."""

from __future__ import annotations

import sys
import time

import pytest
from PIL import Image
from worker_fakes import (
    CLUSTER,
    QWEN21_CACHED,
    TASK,
    confetti,
    progress_of,
    run_batch,
    run_job,
    sticker,
    wallpaper,
    write_batch,
)


def test_writes_images_and_one_progress_line_per_task(generate, tmp_path, monkeypatch, capsys):
    out, progress = run_batch(generate, tmp_path, monkeypatch, [TASK])
    assert progress[0]["taskid"] == "apple" and progress[0]["version"] == 2
    assert [(i["file"], i["seed"], i["result"]) for i in progress[0]["images"]] == [
        ("app_1.webp", 11, "success"), ("app_2.webp", 12, "success")]
    for name in ("app_1.webp", "app_2.webp"):
        with Image.open(out / "apple" / "v2" / name) as im:
            assert im.format == "WEBP" and im.size == (1024, 1024)
            assert im.convert("RGB").getpixel((5, 5)) == (255, 255, 255)  # background whitened
    assert generate.calls == [[11, 12]]  # both candidates in one pass
    log = capsys.readouterr().out
    steps = ("imports done", "copied stabilityai/stable-diffusion-xl-base-1.0 to local disk: 1 files",
             "VAE loaded", "pipeline loaded", "moved to GPU", "apple: 2 image(s)")
    for step in steps:
        assert step in log


def test_pattern_is_retried_with_a_new_seed(generate, tmp_path, monkeypatch):
    generate.bad_seeds.add(12)
    _, progress = run_batch(generate, tmp_path, monkeypatch, [TASK])
    second = progress[0]["images"][1]
    assert second["result"] == "success" and second["attempts"] == 2
    assert second["seed"] == generate.retry_seed(12, 1)


def test_pattern_on_every_try_needs_review(generate, tmp_path, monkeypatch):
    generate.bad_seeds.update({12} | {generate.retry_seed(12, a) for a in range(1, 4)})
    out, progress = run_batch(generate, tmp_path, monkeypatch, [TASK])
    assert progress[0]["images"][1]["result"] == "needs_review"
    assert progress[0]["images"][1]["attempts"] == 4
    with Image.open(out / "apple" / "v2" / "app_2.webp") as im:
        assert im.convert("RGB").getpixel((5, 5)) != (255, 255, 255)  # kept as drawn, not whitened


def test_rerun_skips_finished_tasks(generate, tmp_path, monkeypatch):
    run_batch(generate, tmp_path, monkeypatch, [TASK])
    generate.calls.clear()
    _, progress = run_batch(generate, tmp_path, monkeypatch, [TASK])
    assert generate.calls == [] and len(progress) == 1


def test_checks_reject_patterns_and_blank_results():
    sys.path.insert(0, str(CLUSTER))
    from postprocess import needs_retry, whiten_background

    for draw, retry in ((sticker, False), (wallpaper, True), (confetti, True)):
        _, stats = whiten_background(draw(0))
        assert needs_retry(stats) is retry, (draw.__name__, stats)


def test_styles_load_once_and_switch_per_task(generate, tmp_path, monkeypatch, capsys):
    styles = {"icon3d": {"lora": "icon3d-aaa.safetensors", "scale": 0.9,
                         "embeddings": "icon3d-bbb.emb.safetensors", "tokens": ["<s0>", "<s1>"]},
              "unused": {"lora": "unused.safetensors", "scale": 1.0, "embeddings": None, "tokens": []}}
    tasks = [{**TASK, "taskid": "styled", "count": 1, "seeds": [1], "style": "icon3d"},
             {**TASK, "taskid": "plain", "count": 1, "seeds": [2], "style": None}]
    run_batch(generate, tmp_path, monkeypatch, tasks, styles)
    assert generate.lora == [
        ("load", ["text_encoder.layer.lora.weight", "unet.down.lora.weight"], "icon3d-aaa"),  # prefix fixed
        ("embed", "L", ("<s0>", "<s1>"), "clip_l side"),
        ("embed", "G", ("<s0>", "<s1>"), "clip_g side"),
        ("enable",), ("set", ("icon3d-aaa",), (0.9,)),   # task "styled"; adapters are named after the file
        ("disable",),                                    # task "plain"
    ]
    assert "style icon3d loaded" in capsys.readouterr().out


def test_no_styles_means_no_lora_calls(generate, tmp_path, monkeypatch):
    run_batch(generate, tmp_path, monkeypatch, [TASK])
    assert generate.lora == []


def test_a_style_that_fails_to_load_fails_only_its_tasks(generate, tmp_path, monkeypatch):
    styles = {"broken": {"lora": "broken.safetensors", "scale": 1.0, "embeddings": None, "tokens": []}}
    tasks = [{**TASK, "taskid": "styled", "count": 1, "seeds": [1], "style": "broken"},
             {**TASK, "taskid": "plain", "count": 1, "seeds": [2], "style": None}]
    out, progress = run_batch(generate, tmp_path, monkeypatch, tasks, styles)
    by_task = {r["taskid"]: r for r in progress}
    assert by_task["styled"]["error"].startswith("style broken failed to load: ValueError")
    assert by_task["plain"]["images"][0]["result"] == "success"
    assert (out / "plain" / "v2" / "app_1.webp").exists()


def test_fix_prefixes(generate):
    fixed = generate.fix_prefixes({"unet.unet.a": 1, "unet.b": 2, "text_encoder_2.text_encoder_2.c": 3})
    assert fixed == {"unet.a": 1, "unet.b": 2, "text_encoder_2.c": 3}


def test_batch_ends_with_a_finished_marker(generate, tmp_path, monkeypatch):
    out, _ = run_batch(generate, tmp_path, monkeypatch, [TASK])
    assert (out / "finished").exists()


def test_warm_worker_runs_a_handed_off_batch_without_reloading(generate, tmp_path, monkeypatch):
    env = tmp_path / "env"
    write_batch(env, "b1", [{**TASK, "taskid": "first"}])
    write_batch(env, "b2", [{**TASK, "taskid": "second"}])
    (env / "inbox").mkdir(parents=True)
    (env / "inbox" / "77").write_text("b2")  # the gateway's hand-off, waiting when b1 ends
    loads = []
    sdxl = generate.diffusers.StableDiffusionXLPipeline
    monkeypatch.setattr(sdxl, "from_pretrained", lambda *a, **k: loads.append(1) or sdxl._pipe())
    # Short idle window, far-off job end: b2 is claimed at once, then the window closes.
    run_job(generate, tmp_path, monkeypatch, "b1", "--job-id", "77", "--job-end", str(time.time() + 7200),
            "--idle-s", "1")
    assert len(loads) == 1  # the model loaded once for both batches
    assert [r["taskid"] for r in progress_of(env, "b2")] == ["second"]
    assert (env / "out" / "b2" / "claimed").exists() and (env / "out" / "b2" / "finished").exists()
    assert not (env / "inbox" / "77").exists() and not (env / "inbox" / "77.claimed").exists()
    assert list((env / "workers").iterdir()) == []  # the announcement is gone once it exits


def test_no_idle_window_near_the_job_time_limit(generate, tmp_path, monkeypatch):
    env = tmp_path / "env"
    write_batch(env, "b1", [TASK])
    (env / "inbox").mkdir(parents=True)
    (env / "inbox" / "77").write_text("b2")
    run_job(generate, tmp_path, monkeypatch, "b1", "--job-id", "77", "--job-end", str(time.time() + 300),
            "--idle-s", "300")
    assert (env / "inbox" / "77").exists()  # never claimed: less than 10 minutes were left


def test_the_model_is_copied_to_local_disk_as_real_files(generate, tmp_path, monkeypatch):
    run_batch(generate, tmp_path, monkeypatch, [TASK])
    copy = tmp_path / "local" / "stabilityai--stable-diffusion-xl-base-1.0" / "transformer" / "model.safetensors"
    assert copy.is_file() and not copy.is_symlink() and copy.read_bytes() == b"w" * 1000


def test_too_little_local_disk_loads_from_the_shared_cache(generate, tmp_path, monkeypatch, capsys):
    import shutil

    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(100, 100, 0))
    out, progress = run_batch(generate, tmp_path, monkeypatch, [TASK])
    log = capsys.readouterr().out
    assert "from the shared cache: OSError('0 GB free on the local disk" in log
    assert progress[0]["taskid"] == "apple"  # still generated


def slow_reads(generate, monkeypatch, delay=0.3):
    """The shared cache crawls: each file's first read stalls, so the first speed check sees nothing moved."""
    real_open = open

    class Stalling:
        def __init__(self, f):
            self.f, self.first = f, True

        def read(self, n=-1):
            if self.first:
                self.first = False
                time.sleep(delay)
            return self.f.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

    def fake_open(path, mode="r", *args, **kwargs):
        f = real_open(path, mode, *args, **kwargs)
        return Stalling(f) if mode == "rb" else f

    monkeypatch.setattr(generate, "open", fake_open, raising=False)
    monkeypatch.setattr(generate, "STAGE_PROBE_S", 0.05)


MODEL = {"config.json": b"c", "weights.safetensors": b"w" * 1000}
WANTED = ("*.json", "*.safetensors")


def test_a_slow_shared_cache_switches_to_hugging_face(generate, tmp_path, monkeypatch, capsys):
    slow_reads(generate, monkeypatch)
    generate.hub.cache_files("org/model", MODEL, "abc")
    generate.hub.remote["org/model"] = {**MODEL, "unwanted.bin": b"x"}
    dest = generate.stage(generate.Source("org/model", "abc", WANTED), tmp_path)
    assert {f.name: f.read_bytes() for f in dest.iterdir()} == MODEL
    assert generate.hub.downloads == [("org/model", "abc", ["config.json", "weights.safetensors"])]
    log = capsys.readouterr().out
    assert "the shared cache is slow; downloading 2 files of org/model from Hugging Face" in log
    assert "downloaded org/model from Hugging Face: 2 files" in log


def test_a_failed_download_finishes_the_copy(generate, tmp_path, monkeypatch, capsys):
    slow_reads(generate, monkeypatch)
    generate.hub.cache_files("org/model", MODEL, "abc")
    generate.hub.fail_downloads = True
    dest = generate.stage(generate.Source("org/model", "abc", WANTED), tmp_path)
    assert {f.name: f.read_bytes() for f in dest.iterdir()} == MODEL
    assert "download failed, copying from the shared cache instead: ConnectionError" in capsys.readouterr().out


def test_files_missing_from_the_shared_cache_are_downloaded(generate, tmp_path):
    generate.hub.cache_files("org/model", {"config.json": b"c"}, "abc")
    generate.hub.remote["org/model"] = MODEL
    dest = generate.stage(generate.Source("org/model", "abc", WANTED), tmp_path)
    assert {f.name: f.read_bytes() for f in dest.iterdir()} == MODEL
    assert generate.hub.downloads == [("org/model", "abc", ["*.safetensors"])]  # config.json was copied


def test_a_source_without_a_file_list_is_never_downloaded(generate, tmp_path):
    del generate.hub.cached["*"]
    with pytest.raises(FileNotFoundError):
        generate.stage(generate.Source("org/model"), tmp_path)
    assert generate.hub.downloads == []


def test_qwen21_loads_the_official_model_with_the_quantized_weights_in_bf16(generate, tmp_path, monkeypatch,
                                                                           capsys):
    generate.hub.cache_files(generate.QWEN21, {
        **QWEN21_CACHED, "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": b"bf16",
        "text_encoder/model-00001-of-00004.safetensors": b"bf16"}, generate.QWEN21_REV)
    generate.hub.cache_files(generate.QWEN21_QUANT, {
        generate.QWEN21_TRANSFORMER: b"int8", generate.QWEN21_TEXT_ENCODER: b"fp8", "samples/a.png": b"png"},
        generate.QWEN21_QUANT_REV)
    env = tmp_path / "env"
    write_batch(env, "neu-test-000001", [TASK])
    batch = env / "batches" / "neu-test-000001" / "batch.json"
    batch.write_text(batch.read_text().replace('"batch_id"', '"engine": "qwen21", "batch_id"'))
    run_job(generate, tmp_path, monkeypatch, "neu-test-000001")

    model = tmp_path / "local" / "Qwen--Qwen-Image-2.1"
    assert ("qwen21", str(model)) in generate.lora
    files = {f.relative_to(model).as_posix(): f.read_bytes() for f in model.rglob("*") if f.is_file()}
    assert files == {**QWEN21_CACHED, "transformer/diffusion_pytorch_model.safetensors": b"bf16 from int8",
                     "text_encoder/model.safetensors": b"bf16 from fp8"}  # the official bf16 shards stay behind
    assert not list((tmp_path / "local" / "unsloth--Qwen-Image-2.1-FP8").iterdir())  # converted, then removed
    assert "converted the quantized weights to bf16" in capsys.readouterr().out
    assert progress_of(env, "neu-test-000001")[0]["taskid"] == "apple"
    assert generate.hub.downloads == []  # everything came from the shared cache
