"""Shared fakes for testing cluster/generate.py without torch or a GPU (loaded by conftest)."""

from __future__ import annotations

import json
import shutil
import sys
import types
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

CLUSTER = Path(__file__).resolve().parent.parent / "cluster"


def sticker(seed: int) -> Image.Image:
    """One red square on a grey background, like an SDXL sticker before whitening."""
    a = np.full((1024, 1024, 3), 200, np.uint8)
    a[312:712, 312:712] = (200, 30, 30)
    return Image.fromarray(a)


def wallpaper(seed: int) -> Image.Image:
    """Many tiles: the repeating pattern the checks must reject."""
    a = np.full((1024, 1024, 3), 200, np.uint8)
    for y in range(30, 900, 200):
        for x in range(30, 900, 200):
            a[y:y + 130, x:x + 130] = (30, 120, 200)
    return Image.fromarray(a)


def confetti(seed: int) -> Image.Image:
    """Hundreds of tiny dots: cleanup removes them all and leaves a blank image."""
    a = np.full((1024, 1024, 3), 200, np.uint8)
    for y in range(40, 1000, 60):
        for x in range(40, 1000, 60):
            a[y:y + 20, x:x + 20] = (30, 120, 200)
    return Image.fromarray(a)


# The official Qwen-Image-2.1 files a job uses (generate.QWEN21_FILES), as the shared cache holds them.
QWEN21_CACHED = {
    "model_index.json": b"index", "processor/tokenizer.json": b"tok", "scheduler/scheduler_config.json": b"sc",
    "vae/diffusion_pytorch_model.safetensors": b"vae", "transformer/config.json": b"tc",
    "text_encoder/config.json": b"ec", "text_encoder/generation_config.json": b"gc"}


class FakeHub(types.ModuleType):
    """huggingface_hub's snapshot_download over a fake shared cache and a fake Hugging Face."""

    def __init__(self, root: Path):
        super().__init__("huggingface_hub")
        self.root = root
        self.cached: dict[str, Path] = {}  # repo -> snapshot directory ("*": any other repo)
        self.remote: dict[str, dict[str, bytes]] = {}  # repo -> files on Hugging Face
        self.downloads: list[tuple[str, str | None, list[str]]] = []
        self.fail_downloads = False
        self.constants = types.SimpleNamespace(HF_HUB_CACHE=str(root / "hub"))

    def cache_files(self, repo: str, files: dict[str, bytes], revision: str | None = None) -> None:
        """Like the HF cache: the snapshot's files are symlinks into blobs/. Replaces earlier files of repo.

        With a revision, in the real layout under HF_HUB_CACHE, where generate.py looks pinned ones up.
        """
        self.serial = getattr(self, "serial", 0) + 1
        if revision:
            repo_dir = Path(self.constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
            shutil.rmtree(repo_dir / "snapshots" / revision, ignore_errors=True)
            snapshot = repo_dir / "snapshots" / revision
        else:
            repo_dir = self.root / f"{self.serial}-{repo.replace('/', '--').replace('*', 'any')}"
            snapshot = repo_dir / "snapshots" / "rev"
        for i, (rel, data) in enumerate(files.items()):
            blob = repo_dir / "blobs" / f"blob{self.serial}-{i}"
            blob.parent.mkdir(parents=True, exist_ok=True)
            blob.write_bytes(data)
            (snapshot / rel).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / rel).symlink_to(blob)
        if not revision:
            self.cached[repo] = snapshot

    def snapshot_download(self, repo, revision=None, local_files_only=False, allow_patterns=None, local_dir=None,
                          cache_dir=None, max_workers=8):
        if local_files_only:
            # The real one rejects a pinned snapshot missing files its index lists, as ours are.
            assert revision is None, "look pinned revisions up in HF_HUB_CACHE"
            snapshot = self.cached.get(repo, self.cached.get("*"))
            if snapshot is None:
                raise FileNotFoundError(f"{repo} is not cached")
            return str(snapshot)
        # The real one copies files it finds in cache_dir (default: the shared cache) instead of downloading.
        assert cache_dir is not None and not Path(cache_dir).is_relative_to(self.root), cache_dir
        self.downloads.append((repo, revision, sorted(allow_patterns)))
        if self.fail_downloads:
            raise ConnectionError("huggingface.co unreachable")
        for rel, data in self.remote[repo].items():
            if any(fnmatch(rel, p) for p in allow_patterns):
                (Path(local_dir) / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(local_dir) / rel).write_bytes(data)
        return local_dir


@pytest.fixture
def generate(monkeypatch, tmp_path_factory):
    """Import generate.py with fake GPU libraries. bad_seeds decide which seeds draw a wallpaper."""
    calls, bad_seeds, lora = [], set(), []

    class Gen:
        def __init__(self, device):
            self.seed = None

        def manual_seed(self, s):
            self.seed = s
            return self

    class Pipe:
        text_encoder = tokenizer = "clip_l side"
        text_encoder_2 = tokenizer_2 = "clip_g side"

        def to(self, device):
            return self

        def load_lora_weights(self, state_dict, adapter_name):
            if "broken" in adapter_name:
                raise ValueError("Target modules not found in the base model")
            lora.append(("load", sorted(state_dict), adapter_name))

        def load_textual_inversion(self, tensor, token, text_encoder, tokenizer):
            lora.append(("embed", tensor, tuple(token), text_encoder))

        def enable_lora(self):
            lora.append(("enable",))

        def disable_lora(self):
            lora.append(("disable",))

        def set_adapters(self, names, adapter_weights):
            lora.append(("set", tuple(names), tuple(adapter_weights)))

        def set_progress_bar_config(self, **kw):
            pass

        def __call__(self, prompt, negative_prompt, generator, **kw):
            seeds = [g.seed for g in generator]
            calls.append(seeds)
            return types.SimpleNamespace(images=[wallpaper(s) if s in bad_seeds else sticker(s) for s in seeds])

    torch = types.ModuleType("torch")
    torch.float16 = "float16"
    torch.bfloat16 = "bfloat16"
    torch.Generator = Gen
    diffusers = types.ModuleType("diffusers")
    diffusers.AutoencoderKL = types.SimpleNamespace(from_pretrained=lambda *a, **k: object())
    diffusers.StableDiffusionXLPipeline = types.SimpleNamespace(from_pretrained=lambda *a, **k: Pipe(), _pipe=Pipe)
    safetensors_torch = types.ModuleType("safetensors.torch")
    safetensors_torch.load_file = lambda path: (
        {"clip_l": "L", "clip_g": "G"} if path.endswith(".emb.safetensors")
        else {"unet.unet.down.lora.weight": 1, "text_encoder.layer.lora.weight": 2})
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    hub = FakeHub(tmp_path_factory.mktemp("hf_cache"))
    hub.cache_files("*", {"transformer/model.safetensors": b"w" * 1000})  # any repo not set up otherwise
    diffusers.QwenImage21Pipeline = types.SimpleNamespace(
        from_pretrained=lambda path, **k: lora.append(("qwen21", path)) or Pipe())
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.syspath_prepend(str(CLUSTER))
    sys.modules.pop("generate", None)
    import generate as module

    module.calls, module.bad_seeds, module.lora, module.hub = calls, bad_seeds, lora, hub
    module.STAGE_SPARE_BYTES = 0  # the test machine's own free disk must not matter
    module.QWEN21_LOCAL_BYTES = 0
    hub.cache_files(module.QWEN21, QWEN21_CACHED, module.QWEN21_REV)
    hub.cache_files(module.QWEN21_QUANT, {module.QWEN21_TRANSFORMER: b"int8", module.QWEN21_TEXT_ENCODER: b"fp8"},
                    module.QWEN21_QUANT_REV)
    module.dequantize = lambda src, dst: dst.write_bytes(b"bf16 from " + src.read_bytes())  # needs real torch
    yield module
    sys.modules.pop("generate", None)


def write_batch(env: Path, batch_id: str, tasks, styles=None) -> None:
    (env / "batches" / batch_id).mkdir(parents=True, exist_ok=True)
    (env / "batches" / batch_id / "batch.json").write_text(
        json.dumps({"batch_id": batch_id, "styles": styles or {}, "tasks": tasks}))


def progress_of(env: Path, batch_id: str) -> list[dict]:
    return [json.loads(line) for line in (env / "out" / batch_id / "progress.jsonl").read_text().splitlines()]


def run_job(generate, tmp_path, monkeypatch, batch_id, *extra):
    monkeypatch.setattr(sys, "argv", ["generate.py", "--env", str(tmp_path / "env"), "--batch-id", batch_id,
                                      "--loras", str(tmp_path / "loras"), "--local", str(tmp_path / "local"),
                                      *extra])
    assert generate.main() == 0


def run_batch(generate, tmp_path, monkeypatch, tasks, styles=None):
    env = tmp_path / "env"
    write_batch(env, "neu-test-000001", tasks, styles)
    run_job(generate, tmp_path, monkeypatch, "neu-test-000001")
    return env / "out" / "neu-test-000001", progress_of(env, "neu-test-000001")


TASK = {"taskid": "apple", "version": 2, "prompt": "a red apple", "negative_prompt": "scary", "count": 2,
        "seeds": [11, 12], "postprocess": "sticker", "filename_prefix": "app"}
