"""SlurmBackend command building and parsing, and dev/prod separation (DESIGN.md 6)."""

from pathlib import Path

import pytest
from conftest import run

from gateway.cluster import (
    ClusterError,
    SlurmBackend,
    nodes_to_exclude,
    parse_progress,
    parse_sacct,
    time_limit_minutes,
)
from gateway.config import ENGINES, Config, load

# Explorer's gpu partition, Dec 2026 (trimmed): `sinfo -h -p gpu -N -o '%N|%G|%f'`
SINFO = """d1001|gpu:t4:4(S:0-1)|ib,cascadelake,prod
d1026|gpu:a100:3|ib,zen2,prod
d1028|gpu:a100:4|zen2,prod,ib,a100@80g
d1029|gpu:a100:4|zen2,prod,ib,a100@80g
d4052|gpu:h200:8|cascadelake,prod
d4053|gpu:h200:8|cascadelake,prod
c2177|gpu:v100-sxm2:4(S:0-1)|(null)
"""


def recording(config):
    backend = SlurmBackend(config)
    calls = []

    async def fake_run(args, stdin=None, timeout=120):
        calls.append(args)
        if "sinfo" in args[-1]:
            return SINFO
        return "4242\n" if "sbatch" in args[-1] else ""

    backend._run = fake_run
    return backend, calls


def test_parse_sacct_sorts_by_job_id_and_cleans_states():
    text = "1500|COMPLETED\n1499|CANCELLED by 12345\n\njunk\n1500|COMPLETED\n"  # by name, then by ID
    assert parse_sacct(text) == [("1499", "CANCELLED"), ("1500", "COMPLETED")]


def test_parse_progress_skips_a_half_written_line():
    text = '{"taskid": "a", "version": 1, "images": []}\n{"taskid": "b", "vers'
    assert parse_progress(text) == [{"taskid": "a", "version": 1, "images": []}]


def test_time_limit():
    assert time_limit_minutes(4) == 91
    assert time_limit_minutes(200) == 140
    assert time_limit_minutes(4, base_minutes=30) == 31
    assert time_limit_minutes(10_000) == 480
    assert time_limit_minutes(200, seconds_per_image=40) == 224


@pytest.mark.parametrize("env", ["dev", "prod"])
def test_commands_stay_inside_the_environment(env):
    config = Config(user="ye.te", env=env, remote_dir="~/neu_service")
    backend, calls = recording(config)
    batch_id = f"{config.batch_prefix}000007"
    run(backend.upload_batch(batch_id, {"batch_id": batch_id, "tasks": []}))
    assert run(backend.submit(batch_id, 8, ENGINES["sdxl"])) == "4242"
    run(backend.poll(batch_id))
    run(backend.fetch(batch_id, Path("/tmp/neu-test-fetch")))
    run(backend.cleanup(batch_id, []))
    run(backend.warm_workers())
    run(backend.hand_off("4242", batch_id))
    run(backend.take_back("4242"))
    other = "prod" if env == "dev" else "dev"
    for args in calls:
        joined = " ".join(args)
        assert f"neu_service/{env}" in joined or f"neu-{env}-" in joined  # its folder or its job names
        assert f"neu_service/{other}" not in joined and f"neu-{other}-" not in joined
    assert config.batch_prefix == f"neu-{env}-"
    submit = calls[1][-1]
    assert f"--job-name=neu-{env}-000007" in submit and "--dependency=singleton" in submit
    assert submit.startswith(f"cd neu_service/{env} && sbatch")
    assert "--export=ALL,NEU_IDLE_S=300" in submit and "--time=92 " in submit
    assert "--gres=gpu:1 --mem=32G" in submit


def test_config_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[server]\nlisten = "0.0.0.0:9000"\ndata_dir = "d"\n'
                    '[cluster]\nuser = "ye.te"\nenv = "prod"\n[poll]\ninterval_s = 10\n')
    c = load(path)
    assert (c.host, c.port, c.data_dir, c.env, c.poll_interval_s) == ("0.0.0.0", 9000, tmp_path / "d", "prod", 10)
    path.write_text("[cluster]\nenviron = 'x'\n")
    with pytest.raises(ValueError, match="unknown key"):
        load(path)
    with pytest.raises(ValueError, match="env must be"):
        Config(env="../prod")


def test_cleanup_cancels_duplicates_by_id_never_by_name():
    backend, calls = recording(Config(user="ye.te", env="dev"))
    run(backend.cleanup("neu-dev-000001", ["555", "556"]))
    scancel = calls[0][-1]
    assert scancel.startswith("scancel 555 556") and "-n" not in scancel
    run(backend.cleanup("neu-dev-000002", []))
    assert not any("scancel" in c[-1] for c in calls[1:])


def test_qwen_jobs_go_to_h200_or_80gb_a100_nodes_only():
    assert nodes_to_exclude(SINFO, ENGINES["qwen21"].gpus) == ["c2177", "d1001", "d1026"]


def test_an_unusable_node_listing_stops_the_submit():
    for listing in ("", "garbage\n", "d1001|gpu:t4:4|ib,cascadelake,prod\n"):
        with pytest.raises(ClusterError):
            nodes_to_exclude(listing, ("h200", "a100@80g"))


def test_qwen_submit_excludes_the_other_gpu_nodes():
    backend, calls = recording(Config(user="ye.te", env="dev"))
    assert run(backend.submit("neu-dev-000001", 20, ENGINES["qwen21"])) == "4242"
    sinfo, submit = calls[0][-1], calls[1][-1]
    assert sinfo.startswith("sinfo -h -p gpu -N")
    assert "--partition=gpu --gres=gpu:1 --mem=96G --exclude=c2177,d1001,d1026 " in submit
    assert "--time=104 " in submit  # 90 + 20 images at qwen21's 40 s


def test_sdxl_submit_takes_any_gpu_without_asking_sinfo():
    backend, calls = recording(Config(user="ye.te", env="dev"))
    run(backend.submit("neu-dev-000001", 4, ENGINES["sdxl"]))
    assert len(calls) == 1 and "--exclude" not in calls[0][-1]
