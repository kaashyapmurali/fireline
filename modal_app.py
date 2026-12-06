"""Run Fireline jobs on Modal: data preparation and analyses on CPU, training and evaluation on GPU.

    modal run -e fireline --detach modal_app.py::composite_leak --run-name leak-wsts-02 --confirm-run
    modal run -e fireline --detach modal_app.py::baselines --run-name baselines-01 --confirm-run
    modal run -e fireline --detach modal_app.py::train_supervised --run-name unet-smoke-01 --epochs 1 --confirm-run
    modal run -e fireline --detach modal_app.py::distance --run-name distance-01 --confirm-run
    modal run -e fireline --detach modal_app.py::train_jepa --run-name jepa-01 --confirm-run
    modal run -e fireline --detach modal_app.py::far_fire --run-name far-fire-01 --confirm-run
    modal run -e fireline --detach modal_app.py::train_wind --run-name unet-wind-01 --confirm-run
    modal run -e fireline --detach modal_app.py::test_year --run-name test-2021-01 --confirm-run   # scored ONCE
    modal run -e fireline --detach modal_app.py::train_probe --run-name jepa-02b-probe-r2 --encoder-run jepa-02b-pretrain --confirm-run
    modal run -e fireline --detach modal_app.py::train_v2 --run-name v2-seed-1 --variant base --seed 1 --confirm-run

All Fireline apps and volumes live in the Modal environment `fireline` (not the shared default `main`). Always pass
`-e fireline`; entrypoints refuse to submit from another environment. (The first three runs, ingest-smoke-01,
ingest-wsts-01 and leak-wsts-01, ran in `main` before this environment existed; migrate-01 copied their data here,
using a one-off migration function that has since been removed.)

Without --confirm-run the entrypoint only prints the plan (note: `modal run` still starts the app and image).

Always use `modal run --detach`: without it Modal stops the app (cancelling the run) when the local entrypoint
returns. `--confirm-run` is required to submit.

Volume `fireline-data`: converted data and job records. Layout:
    /data/jobs/<run>.status.json, /data/jobs/<run>.log    job status and full log
    /data/smoke/<run>/...                                  smoke-test outputs (disposable)
    /data/processed/wsts/<year>/<fire>.npz                 converted WSTS (one file per fire)
    /data/reports/<run>/...                                reports (ingest, validation, baselines, statistics)
    /data/runs/<run>/...                                   training runs: config, metrics.jsonl, best.pt, last.pt

The runner never overwrites an existing job, enforces a work-time budget by killing the stage's process group,
commits the volume while running and at the end, and never retries. Hard caps: `work_seconds` (stage killed after
it), a per-run Modal function timeout of `work_seconds` + 300 s (set at submission with `with_options`), and fixed
resources (2 cores, 4 GiB).
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
DATA = Path("/data")
JOBS = DATA / "jobs"
MAX_SECONDS = 4 * 3600
CPU_CORES, MEMORY_MIB = 2, 4096
RESERVED = ("jobs", "smoke", "processed", "reports", "runs")
STATS = DATA / "reports" / "baselines-01" / "stats-2018-2019.json"
GPU: list[str] = ["L4", "A10"]  # fallback order: Modal uses the first type with free capacity
GPU_CPU_CORES, GPU_MEMORY_MIB = 4, 16384  # 16 GiB (32 GiB did not speed up validation)
# run_gpu_wide: 8 data-loader workers for runs with many extra channels (data v3 sources); 32 GiB because validation
# builds whole fires (up to ~1.2 GB float32 at ~60 channels) in 8 workers with prefetch 2.
GPU_WIDE_CPU_CORES, GPU_WIDE_MEMORY_MIB = 8, 32768
# No explicit ephemeral_disk: Modal only accepts requests of 512 GiB to 3 TiB. The training script checks free disk
# for its uncompressed fire cache (about 28 GB) before building it and fails fast if the default disk is too small.
WSTS_YEARS = (2018, 2019, 2020, 2021)

app = modal.App("fireline", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.14.8")
    .uv_pip_install("numpy==2.5.4", "rasterio==1.5.2")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_python_source("fireline")
    .add_local_file(ROOT / "modal_app.py", "/root/modal_app.py")
)
ENVIRONMENT = "fireline"
gpu_image = (
    modal.Image.debian_slim(python_version="3.14.8")
    .uv_pip_install("numpy==2.5.4", "rasterio==1.5.2", "torch==2.15.0", "scipy==1.18.1")
    .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1"})
    .add_local_python_source("fireline")
    .add_local_file(ROOT / "modal_app.py", "/root/modal_app.py")
)
source_image = (  # external data sources (fireline.data.sources): projections and GRIB decoding
    modal.Image.debian_slim(python_version="3.14.8")
    .uv_pip_install("numpy==2.5.4", "rasterio==1.5.2", "scipy==1.18.1", "pyproj==3.8.0", "eccodes==2.50.0",
                    "eccodeslib==2.50.0.33")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_python_source("fireline")
    .add_local_file(ROOT / "modal_app.py", "/root/modal_app.py")
)
data_volume = modal.Volume.from_name("fireline-data", environment_name=ENVIRONMENT, create_if_missing=True, version=1)


def validate_name(name: str) -> str:
    if not name or not name.isascii() or not all(c.isalnum() or c in "-_" for c in name) or name in RESERVED:
        raise ValueError("Use a non-reserved run name made of letters, numbers, '-' and '_'.")
    return name


def module(name: str, *args: str) -> list[str]:
    return ["python", "-u", "-m", f"fireline.{name}", *args]


# ---------------------------------------------------------------- command builders (pure; tested)

SMOKE_REFERENCE_FIRE = "fire_23160475"  # converted locally in Step 1; compared byte-for-byte after the smoke run


def ingest_smoke_stages(run_name: str, *, year: int = 2019, first: int = 15, workers: int = 8) -> list[list[str]]:
    """Convert the Step 1 reference fire plus the first `first` other fires of `year` with `workers` connections."""
    out = DATA / "smoke" / validate_name(run_name)
    return [
        module(
            "data.ingest", "--year", str(year), "--fire", SMOKE_REFERENCE_FIRE, "--first", str(first),
            "--workers", str(workers), "--out", str(out / "wsts"), "--report", str(out / "report.json"),
        )
    ]  # fmt: skip


def ingest_full_stages(run_name: str, *, years: tuple[int, ...] = WSTS_YEARS, workers: int = 12) -> list[list[str]]:
    """Convert every fire of each year (resumable: existing fires are skipped), then validate all years."""
    reports = DATA / "reports" / validate_name(run_name)
    out = DATA / "processed" / "wsts"
    stages = [
        module(
            "data.ingest", "--year", str(year), "--all", "--skip-existing", "--workers", str(workers),
            "--out", str(out), "--report", str(reports / f"ingest-{year}.json"),
        )
        for year in years
    ]  # fmt: skip
    stages.append(
        module(
            "data.validate",
            "--out",
            str(out),
            "--years",
            *map(str, years),
            "--report",
            str(reports / "validation.json"),
        )
    )
    return stages


def composite_leak_stages(run_name: str, *, years: tuple[int, ...] = WSTS_YEARS, workers: int = 2) -> list[list[str]]:
    """Composite NDVI/EVI2 future-information analysis over all converted fires (read-only on the data)."""
    report = DATA / "reports" / validate_name(run_name) / "composite_leak.json"
    return [
        module(
            "analysis.composite_leak", "--data", str(DATA / "processed" / "wsts"), "--years", *map(str, years),
            "--workers", str(workers), "--report", str(report),
        )
    ]  # fmt: skip


TRAIN_YEARS, VALIDATION_YEARS = (2018, 2019), (2020,)  # the test year is used only by test_year_stages
TEST_YEARS = (2021,)
# Final configuration of each arm, selected on validation (best.pt = highest validation AP), scored once on the test year.
TEST_ARMS = {
    "supervised": "unet-sup-02",
    "wind": "unet-wind-01",
    "jepa_b": "jepa-02b-probe-r2",
    "jepa_01": "jepa-01-probe",
    "random_encoder": "probe-random-03",
}


def baselines_stages(run_name: str) -> list[list[str]]:
    """Normalisation statistics from the training years, then persistence baselines on validation and training years."""
    reports = DATA / "reports" / validate_name(run_name)
    data = str(DATA / "processed" / "wsts")
    years = lambda ys: [str(y) for y in ys]
    return [
        module("baselines.persistence", "stats", "--data", data, "--years", *years(TRAIN_YEARS),
               "--output", str(reports / "stats-2018-2019.json")),
        module("baselines.persistence", "evaluate", "--data", data, "--years", *years(VALIDATION_YEARS),
               "--report", str(reports / "persistence-2020.json")),
        module("baselines.persistence", "evaluate", "--data", data, "--years", *years(TRAIN_YEARS),
               "--report", str(reports / "persistence-2018-2019.json")),
    ]  # fmt: skip


def train_supervised_stages(run_name: str, *, epochs: int, batch_size: int = 32, workers: int = 4,
                            seed: int = 0, val_every: int = 1, random_frozen_encoder: bool = False) -> list[list[str]]:  # fmt: skip
    """Supervised spread model on train 2018-2019, validated on 2020 every epoch; caches fires on local disk."""
    return [module(
        "train.supervised", "--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS),
        "--cache-dir", "/tmp/fireline-cache", "--output", str(DATA / "runs" / validate_name(run_name)),
        "--epochs", str(epochs), "--batch-size", str(batch_size), "--workers", str(workers),
        "--cache-workers", str(workers), "--seed", str(seed), "--val-every", str(val_every), "--amp", "--device", "cuda",
        *(["--freeze-encoder", "--random-encoder"] if random_frozen_encoder else []),
    )]  # fmt: skip


def train_jepa_stages(run_name: str, *, pretrain_epochs: int = 30, probe_epochs: int = 30, val_every: int = 2,
                      seed: int = 0, weighting: str = "near_fire", target_mode: str = "state") -> list[list[str]]:  # fmt: skip
    """JEPA pretraining on 2018-2019, then the frozen-encoder probe (gate 2c) with the supervised recipe."""
    validate_name(run_name)
    common = ["--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS), "--cache-dir", "/tmp/fireline-cache",
              "--batch-size", "32", "--workers", "4", "--cache-workers", "4", "--seed", str(seed), "--amp", "--device", "cuda"]  # fmt: skip
    pretrain, probe = DATA / "runs" / f"{run_name}-pretrain", DATA / "runs" / f"{run_name}-probe"
    return [
        module("train.jepa", *common, "--output", str(pretrain), "--epochs", str(pretrain_epochs), "--eval-every", "5",
               "--weighting", weighting, "--target-mode", target_mode),
        module("train.supervised", *common, "--output", str(probe), "--epochs", str(probe_epochs),
               "--val-every", str(val_every), "--init-encoder", str(pretrain / "encoder.pt"), "--freeze-encoder"),
    ]  # fmt: skip


def masked_jepa_stages(run_name: str, *, pretrain_epochs: int = 30, finetune_epochs: int = 30, seed: int = 0,
                       mask_ratio: tuple[float, float] = (0.25, 0.5), fire_bias: float = 0.7) -> list[list[str]]:  # fmt: skip
    """Masked JEPA (data v1 inputs): pretraining on 2018-2019 with checks on 2020; the pre-registered check gate
    (stops here if pretraining failed); end-to-end fine-tuning of the whole spread model from the pretrained encoder
    with the unet-sup-02 recipe (nothing frozen); AP by ring and far-fire cells on validation 2020."""
    validate_name(run_name)
    common = ["--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS), "--cache-dir", "/tmp/fireline-cache",
              "--batch-size", "32", "--workers", "4", "--cache-workers", "4", "--seed", str(seed), "--amp", "--device", "cuda"]  # fmt: skip
    pretrain, finetune = DATA / "runs" / f"{run_name}-pretrain", DATA / "runs" / f"{run_name}-finetune"
    return [
        module("train.masked_jepa", *common, "--output", str(pretrain), "--epochs", str(pretrain_epochs),
               "--eval-every", "5", "--mask-ratio", *map(str, mask_ratio), "--fire-bias", str(fire_bias)),
        module("train.check_gate", "--metrics", str(pretrain / "metrics.jsonl")),
        module("train.supervised", *common, "--output", str(finetune), "--epochs", str(finetune_epochs),
               "--val-every", "2", "--init-encoder", str(pretrain / "encoder.pt"), "--extras", "obs_masked"),
        module("eval.rings", "--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS),
               "--cache-dir", "/tmp/fireline-cache", "--years", *map(str, VALIDATION_YEARS),
               "--checkpoint", f"best={finetune / 'best.pt'}", "--checkpoint", f"last={finetune / 'last.pt'}",
               "--device", "cuda", "--amp", "--workers", "4", "--samples-for", "best", "--cells", "8", "4",
               "--report", str(DATA / "reports" / run_name / "rings-2020.json")),
    ]  # fmt: skip


def jepa_baselines_stages(run_name: str, *, pretrain_run: str = "mjepa-01-pretrain") -> list[list[str]]:
    """Evaluation only: a pretrained masked JEPA against stronger baselines (yesterday's latent, today's clean
    latent, unmasked temporal) on validation 2020, with the same fixed-seed masks as its pretraining checks."""
    return [module("eval.jepa_baselines", "--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS),
                   "--cache-dir", "/tmp/fireline-cache", "--years", *map(str, VALIDATION_YEARS),
                   "--checkpoint", str(DATA / "runs" / validate_name(pretrain_run) / "jepa.pt"),
                   "--report", str(DATA / "reports" / validate_name(run_name) / "baselines-2020.json"),
                   "--device", "cuda", "--amp", "--workers", "4")]  # fmt: skip


def label_efficiency_stages(run_name: str, *, fraction: float = 0.1, pretrain_run: str = "mjepa-01-pretrain",
                            subset_seed: int = 0, seed: int = 0, epochs: int = 60, val_every: int = 4) -> list[list[str]]:  # fmt: skip
    """Label efficiency: the same fixed subset of training fires for two otherwise identical arms, supervised from
    scratch and fine-tuned from a pretrained masked-JEPA encoder (pretrained on all training fires, no labels); then
    both evaluated on validation 2020. Both use the obs_masked input layout, so the models are identical."""
    validate_name(run_name)
    common = ["--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS), "--cache-dir", "/tmp/fireline-cache",
              "--batch-size", "32", "--workers", "4", "--cache-workers", "4", "--seed", str(seed), "--amp", "--device", "cuda",
              "--epochs", str(epochs), "--val-every", str(val_every), "--extras", "obs_masked",
              "--train-fraction", str(fraction), "--subset-seed", str(subset_seed)]  # fmt: skip
    supervised, jepa = DATA / "runs" / f"{run_name}-sup", DATA / "runs" / f"{run_name}-jepa"
    encoder = DATA / "runs" / validate_name(pretrain_run) / "encoder.pt"
    checkpoints = [arg for name, run in (("sup", supervised), ("jepa", jepa)) for kind in ("best", "last")
                   for arg in ("--checkpoint", f"{name}_{kind}={run / f'{kind}.pt'}")]  # fmt: skip
    return [
        module("train.supervised", *common, "--output", str(supervised)),
        module("train.supervised", *common, "--output", str(jepa), "--init-encoder", str(encoder)),
        module("eval.rings", "--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS),
               "--cache-dir", "/tmp/fireline-cache", "--years", *map(str, VALIDATION_YEARS), *checkpoints,
               "--device", "cuda", "--amp", "--workers", "4", "--cells", "8", "4",
               "--report", str(DATA / "reports" / run_name / "rings-2020.json")),
    ]  # fmt: skip


def far_fire_stages(run_name: str, *, model_run: str = "unet-sup-02") -> list[list[str]]:
    """Far-fire diagnosis and AP by distance ring (supervised best/last and baselines) on validation 2020."""
    reports = DATA / "reports" / validate_name(run_name)
    data, run = str(DATA / "processed" / "wsts"), DATA / "runs" / validate_name(model_run)
    return [
        module("analysis.far_fire", "--data", data, "--years", *map(str, VALIDATION_YEARS),
               "--report", str(reports / "far-fire-2020.json")),
        module("eval.rings", "--data", data, "--stats", str(STATS), "--cache-dir", "/tmp/fireline-cache",
               "--years", *map(str, VALIDATION_YEARS), "--checkpoint", f"best={run / 'best.pt'}",
               "--checkpoint", f"last={run / 'last.pt'}", "--device", "cuda", "--amp", "--workers", "4",
               "--samples-for", "best", "--report", str(reports / "rings-2020.json")),
    ]  # fmt: skip


def train_probe_stages(run_name: str, *, encoder_run: str, seed: int = 0) -> list[list[str]]:
    """Frozen-encoder probe from an existing pretraining run's encoder.pt, with the train_jepa probe recipe."""
    _, probe = train_jepa_stages("probe-template", seed=seed)
    probe = list(probe)
    probe[probe.index("--output") + 1] = str(DATA / "runs" / validate_name(run_name))
    probe[probe.index("--init-encoder") + 1] = str(DATA / "runs" / validate_name(encoder_run) / "encoder.pt")
    return [probe]


def train_wind_stages(run_name: str, *, baseline_run: str = "unet-sup-02", seed: int = 0) -> list[list[str]]:
    """unet-sup-02 recipe plus wind/distance features, then AP by ring for both models on validation 2020."""
    (train,) = train_supervised_stages(run_name, epochs=30, val_every=2, seed=seed)
    run, base = DATA / "runs" / validate_name(run_name), DATA / "runs" / validate_name(baseline_run)
    rings = module(
        "eval.rings", "--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS),
        "--cache-dir", "/tmp/fireline-cache", "--years", *map(str, VALIDATION_YEARS),
        "--checkpoint", f"wind_best={run / 'best.pt'}", "--checkpoint", f"wind_last={run / 'last.pt'}",
        "--checkpoint", f"sup_best={base / 'best.pt'}", "--checkpoint", f"sup_last={base / 'last.pt'}",
        "--device", "cuda", "--amp", "--workers", "4", "--samples-for", "wind_best",
        "--report", str(DATA / "reports" / run_name / "rings-2020.json"),
    )  # fmt: skip
    return [[*train, "--wind-features"], rings]


V2_VARIANTS: dict[str, list[str]] = {
    "base": [],  # the unet-sup-02 recipe; other seeds measure run-to-run noise
    "far": ["--far-weight", "5", "--far-crop-prob", "0.5", "--far-oversample", "3"],  # far-fire focus
    "history": ["--history-channels"],  # fire-history channels per input day
    # data v3, phase A (gap-aware): detection-gap target days are excluded from training and checkpoint choice
    "gap": ["--exclude-gap-targets"],
    "missing": ["--exclude-gap-targets", "--extras", "missing"],  # plus missing-data input flags
    # data v3 sources on top of the phase A base (gap-aware + missing flags)
    "firms": ["--exclude-gap-targets", "--extras", "missing", "firms"],
    "hrrr": ["--exclude-gap-targets", "--extras", "missing", "hrrr"],
    "firms_hrrr": ["--exclude-gap-targets", "--extras", "missing", "firms", "hrrr"],
    "gridmet": ["--exclude-gap-targets", "--extras", "missing", "gridmet"],
    # upper bound: every v3 input at once (composite NDVI/EVI2 kept, as in v1), then work backwards
    "all": ["--exclude-gap-targets", "--extras", "missing", "history", "firms", "hrrr", "gridmet"],
    # leak-free vegetation: trailing daily NDVI instead of the WSTS composites (which reach into the future)
    "vegetation": ["--exclude-gap-targets", "--extras", "missing", "vegetation", "--drop-features", "ndvi", "evi2"],
}
SOURCE_STATS = DATA / "reports" / "source-stats-01"  # training-year (2018-2019) statistics per source


def source_args(variant: str) -> list[str]:
    """Where variants that read extracted sources find them (same for training and evaluation)."""
    options = V2_VARIANTS[variant]
    if not {"firms", "hrrr", "gridmet"} & set(options):
        return []
    return ["--extra-root", str(DATA / "extra"), "--source-stats", str(SOURCE_STATS),
            "--extra-cache", "/tmp/fireline-cache/extra"]


def train_v2_stages(run_name: str, *, variant: str, seed: int = 0, reference_run: str | None = None,
                    workers: int = 4) -> list[list[str]]:  # fmt: skip
    """Version 2: the unet-sup-02 recipe with a variant's options, then AP by ring and the coarse far-fire cells
    (8 and 4 px) for the run's best/last checkpoints on validation 2020. ``reference_run``: also evaluate that run's
    best checkpoint in the same job (same hardware and code), e.g. unet-sup-02 as seed 0."""
    if variant not in V2_VARIANTS:
        raise ValueError(f"variant must be one of {sorted(V2_VARIANTS)}")
    (train,) = train_supervised_stages(run_name, epochs=30, val_every=2, seed=seed, workers=workers)
    eval_workers = min(workers, 4)  # whole-fire evaluation holds every channel per fire; 8 workers ran out of memory
    if workers != eval_workers:
        train = [*train, "--val-workers", str(eval_workers)]
    run = DATA / "runs" / validate_name(run_name)
    checkpoints = ["--checkpoint", f"best={run / 'best.pt'}", "--checkpoint", f"last={run / 'last.pt'}"]
    if reference_run is not None:
        checkpoints += ["--checkpoint", f"reference={DATA / 'runs' / validate_name(reference_run) / 'best.pt'}"]
    rings = module(
        "eval.rings", "--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS),
        "--cache-dir", "/tmp/fireline-cache", "--years", *map(str, VALIDATION_YEARS), *checkpoints,
        "--device", "cuda", "--amp", "--workers", str(eval_workers), "--samples-for", "best", "--cells", "8", "4",
        "--report", str(DATA / "reports" / run_name / "rings-2020.json"), *source_args(variant),
    )  # fmt: skip
    return [[*train, *V2_VARIANTS[variant], *source_args(variant)], rings]


def test_year_stages(run_name: str) -> list[list[str]]:
    """The single test-year evaluation: AP by ring for every arm's best checkpoint and the baselines, plus the far-fire
    diagnosis of 2021. Per-sample counts for the supervised model feed the report's examples."""
    reports = DATA / "reports" / validate_name(run_name)
    data = str(DATA / "processed" / "wsts")
    checkpoints = [
        arg for name, run in TEST_ARMS.items() for arg in ("--checkpoint", f"{name}={DATA / 'runs' / run / 'best.pt'}")
    ]
    return [
        module("eval.rings", "--data", data, "--stats", str(STATS), "--cache-dir", "/tmp/fireline-cache",
               "--years", *map(str, TEST_YEARS), *checkpoints, "--device", "cuda", "--amp", "--workers", "4",
               "--samples-for", "supervised", "--report", str(reports / "rings-2021.json")),
        module("analysis.far_fire", "--data", data, "--years", *map(str, TEST_YEARS),
               "--report", str(reports / "far-fire-2021.json")),
    ]  # fmt: skip


def distance_stages(run_name: str) -> list[list[str]]:
    """Where tomorrow's fire appears relative to today's, on validation and training years (test year not read)."""
    reports = DATA / "reports" / validate_name(run_name)
    data = str(DATA / "processed" / "wsts")
    return [
        module("baselines.persistence", "distance", "--data", data, "--years", *map(str, VALIDATION_YEARS),
               "--report", str(reports / "distance-2020.json")),
        module("baselines.persistence", "distance", "--data", data, "--years", *map(str, TRAIN_YEARS),
               "--report", str(reports / "distance-2018-2019.json")),
    ]  # fmt: skip


# ---------------------------------------------------------------- remote runner


def run_stages(
    run_name: str,
    stages: list[list[str]],
    work_seconds: int,
    *,
    jobs: Path = JOBS,
    commit: Callable[[], None] = lambda: None,
) -> dict:
    """Run stages in order with one shared work budget. Refuses existing jobs; never retries."""
    import os
    import signal
    import subprocess
    import threading
    import time

    validate_name(run_name)
    if not 0 < work_seconds <= MAX_SECONDS:
        raise ValueError(f"work_seconds must be in (0, {MAX_SECONDS}].")
    jobs.mkdir(parents=True, exist_ok=True)
    status_path, log_path = jobs / f"{run_name}.status.json", jobs / f"{run_name}.log"
    if status_path.exists() or log_path.exists():
        raise FileExistsError(f"{run_name} already exists; inspect it rather than overwrite or retry.")
    started = time.monotonic()
    status: dict = {
        "state": "running",
        "stages": [shlex.join(stage) for stage in stages],
        "completed_stages": 0,
        "work_seconds": work_seconds,
    }
    lock = threading.Lock()

    def persist() -> None:
        with lock:
            status["elapsed_seconds"] = round(time.monotonic() - started, 2)
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            commit()

    stop_heartbeat = threading.Event()

    def heartbeat() -> None:  # keep the status and volume current during long stages
        while not stop_heartbeat.wait(60):
            persist()

    with status_path.open("x") as stream:
        stream.write(json.dumps(status, indent=2) + "\n")
    process = None
    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        with log_path.open("x") as log:
            for index, command in enumerate(stages, start=1):
                remaining = work_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Work budget exhausted before the next stage.")
                process = subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
                )
                expired = threading.Event()

                def kill(target=process, flag=expired) -> None:
                    flag.set()
                    if target.poll() is None:
                        os.killpg(target.pid, signal.SIGKILL)

                timer = threading.Timer(remaining, kill)
                timer.daemon = True
                timer.start()
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                    status["progress"] = line.strip()[:300]
                code = process.wait()
                process.stdout.close()
                timer.cancel()
                if expired.is_set():
                    raise TimeoutError(f"Stage {index} exceeded the work budget and was stopped.")
                if code:
                    raise RuntimeError(f"Stage {index} exited with status {code}; see {log_path.name}. No retry.")
                status["completed_stages"] = index
                persist()
        status["state"] = "complete"
    except BaseException as error:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        status.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        stop_heartbeat.set()
        if process is not None and process.stdout is not None and not process.stdout.closed:
            process.stdout.close()
        persist()
    return status


@app.function(
    image=image,
    cpu=(CPU_CORES, CPU_CORES),
    memory=(MEMORY_MIB, MEMORY_MIB),
    timeout=MAX_SECONDS + 300,
    startup_timeout=600,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    single_use_containers=True,
    volumes={str(DATA): data_volume},
)
def run_cpu(run_name: str, stages: list[list[str]], work_seconds: int) -> dict:
    return run_stages(run_name, stages, work_seconds, commit=data_volume.commit)


@app.function(
    image=gpu_image,
    gpu=GPU,
    cpu=(GPU_CPU_CORES, GPU_CPU_CORES),
    memory=(GPU_MEMORY_MIB, GPU_MEMORY_MIB),
    timeout=MAX_SECONDS + 300,
    startup_timeout=900,
    retries=0,
    max_containers=2,  # two independent runs may execute in parallel
    scaledown_window=2,
    single_use_containers=True,
    volumes={str(DATA): data_volume},
)
def run_gpu(run_name: str, stages: list[list[str]], work_seconds: int) -> dict:
    return run_stages(run_name, stages, work_seconds, commit=data_volume.commit)


@app.function(
    image=gpu_image,
    gpu=GPU,
    cpu=(GPU_WIDE_CPU_CORES, GPU_WIDE_CPU_CORES),
    memory=(GPU_WIDE_MEMORY_MIB, GPU_WIDE_MEMORY_MIB),
    timeout=MAX_SECONDS + 300,
    startup_timeout=900,
    retries=0,
    max_containers=2,
    scaledown_window=2,
    single_use_containers=True,
    volumes={str(DATA): data_volume},
)
def run_gpu_wide(run_name: str, stages: list[list[str]], work_seconds: int) -> dict:
    """Same as run_gpu with 8 CPU cores and 32 GiB (declared, not overridden per run, like run_gpu)."""
    return run_stages(run_name, stages, work_seconds, commit=data_volume.commit)


# ---------------------------------------------------------------- local entrypoints

TIMEOUT_MARGIN = 300


def function_timeout(work_seconds: int) -> int:
    """Modal-enforced hard stop: the runner's work budget plus a fixed margin for startup and the final commit."""
    if not 0 < work_seconds <= MAX_SECONDS:
        raise ValueError(f"work_seconds must be in (0, {MAX_SECONDS}].")
    return work_seconds + TIMEOUT_MARGIN


def current_environment() -> str | None:
    import os

    return os.environ.get("MODAL_ENVIRONMENT") or modal.config.config.get("environment")


@app.function(
    image=source_image,
    cpu=(CPU_CORES, CPU_CORES),
    memory=(MEMORY_MIB, MEMORY_MIB),
    timeout=MAX_SECONDS + 300,
    startup_timeout=600,
    retries=0,
    volumes={str(DATA): data_volume},
)
def run_source_cpu(run_name: str, stages: list[list[str]], work_seconds: int) -> dict:
    return run_stages(run_name, stages, work_seconds, commit=data_volume.commit)


def plan_resources(target: modal.Function | None, cpu_cores: int, memory_mib: int) -> dict:
    """Resources a run will get: GPU runs use the decorator's fixed resources; CPU runs the requested ones."""
    if target is run_gpu or target is run_gpu_wide:
        return {
            "gpu": GPU,
            "cpu_cores": GPU_WIDE_CPU_CORES if target is run_gpu_wide else GPU_CPU_CORES,
            "memory_mib": GPU_WIDE_MEMORY_MIB if target is run_gpu_wide else GPU_MEMORY_MIB,
        }
    if not (1 <= cpu_cores <= 8 and 1024 <= memory_mib <= 32768):
        raise ValueError("cpu_cores must be 1..8 and memory_mib 1024..32768.")
    return {"gpu": None, "cpu_cores": cpu_cores, "memory_mib": memory_mib}


def submit(
    run_name: str,
    stages: list[list[str]],
    work_seconds: int,
    confirm_run: bool,
    *,
    cpu_cores: int = CPU_CORES,
    memory_mib: int = MEMORY_MIB,
    target: modal.Function | None = None,
) -> None:
    """Print the plan; with --confirm-run, record and spawn it (the local record prevents accidental relaunch)."""
    validate_name(run_name)
    if current_environment() != ENVIRONMENT:
        raise RuntimeError(f"Run with `modal run -e {ENVIRONMENT} ...` (current: {current_environment()!r}).")
    resources = plan_resources(target, cpu_cores, memory_mib)
    timeout = function_timeout(work_seconds)
    plan = {"run": run_name, "work_seconds": work_seconds, "function_timeout_seconds": timeout, **resources,
            "stages": [shlex.join(s) for s in stages]}  # fmt: skip
    print(json.dumps(plan, indent=2))
    if not confirm_run:
        print("Dry run. Add --confirm-run to start it.")
        return
    record = ROOT / "outputs/modal" / f"{run_name}.json"
    if record.exists():
        raise FileExistsError(f"{record} exists; this run was already submitted.")
    record.parent.mkdir(parents=True, exist_ok=True)
    if target is run_gpu or target is run_gpu_wide:  # GPU resources stay as declared; only the timeout is per run
        function = target.with_options(timeout=timeout)
    else:
        cores, memory = resources["cpu_cores"], resources["memory_mib"]
        function = (target or run_cpu).with_options(timeout=timeout, cpu=(cores, cores), memory=(memory, memory))
    call = function.spawn(run_name, stages, work_seconds)
    record.write_text(json.dumps({**plan, "call_id": call.object_id}, indent=2) + "\n")
    print(f"Submitted {run_name}: {call.object_id} (requires `modal run --detach`; otherwise the run is cancelled)")


@app.local_entrypoint()
def ingest_smoke(run_name: str, year: int = 2019, first: int = 15, workers: int = 8, work_seconds: int = 900,
                 confirm_run: bool = False) -> None:  # fmt: skip
    submit(run_name, ingest_smoke_stages(run_name, year=year, first=first, workers=workers), work_seconds, confirm_run)


@app.local_entrypoint()
def ingest_full(run_name: str, workers: int = 12, cpu_cores: int = 4, memory_mib: int = 12288,
                work_seconds: int = 5400, confirm_run: bool = False) -> None:  # fmt: skip
    stages = ingest_full_stages(run_name, workers=workers)
    submit(run_name, stages, work_seconds, confirm_run, cpu_cores=cpu_cores, memory_mib=memory_mib)


@app.local_entrypoint()
def composite_leak(run_name: str, workers: int = 2, cpu_cores: int = 2, memory_mib: int = 4096,
                   work_seconds: int = 1200, confirm_run: bool = False) -> None:  # fmt: skip
    stages = composite_leak_stages(run_name, workers=workers)
    submit(run_name, stages, work_seconds, confirm_run, cpu_cores=cpu_cores, memory_mib=memory_mib)


@app.local_entrypoint()
def baselines(run_name: str, work_seconds: int = 1200, confirm_run: bool = False) -> None:
    submit(run_name, baselines_stages(run_name), work_seconds, confirm_run)


@app.local_entrypoint()
def train_supervised(run_name: str, epochs: int, batch_size: int = 32, seed: int = 0, val_every: int = 1,
                     random_frozen_encoder: bool = False, work_seconds: int = 1800, confirm_run: bool = False) -> None:  # fmt: skip
    stages = train_supervised_stages(run_name, epochs=epochs, batch_size=batch_size, seed=seed, val_every=val_every,
                                     random_frozen_encoder=random_frozen_encoder)  # fmt: skip
    submit(run_name, stages, work_seconds, confirm_run, target=run_gpu)


@app.local_entrypoint()
def distance(run_name: str, work_seconds: int = 900, confirm_run: bool = False) -> None:
    submit(run_name, distance_stages(run_name), work_seconds, confirm_run)


@app.local_entrypoint()
def jepa_baselines(run_name: str, pretrain_run: str = "mjepa-01-pretrain", work_seconds: int = 1200,
                   confirm_run: bool = False) -> None:  # fmt: skip
    submit(run_name, jepa_baselines_stages(run_name, pretrain_run=pretrain_run), work_seconds, confirm_run,
           target=run_gpu)  # fmt: skip


@app.local_entrypoint()
def label_efficiency(run_name: str, fraction: float = 0.1, pretrain_run: str = "mjepa-01-pretrain",
                     subset_seed: int = 0, work_seconds: int = 4800, confirm_run: bool = False) -> None:  # fmt: skip
    stages = label_efficiency_stages(run_name, fraction=fraction, pretrain_run=pretrain_run, subset_seed=subset_seed)
    submit(run_name, stages, work_seconds, confirm_run, target=run_gpu)


@app.local_entrypoint()
def masked_jepa(run_name: str, seed: int = 0, work_seconds: int = 7200, confirm_run: bool = False) -> None:
    submit(run_name, masked_jepa_stages(run_name, seed=seed), work_seconds, confirm_run, target=run_gpu)


@app.local_entrypoint()
def train_jepa(run_name: str, pretrain_epochs: int = 30, probe_epochs: int = 30, val_every: int = 2, seed: int = 0,
               weighting: str = "near_fire", target_mode: str = "state", work_seconds: int = 7200,
               confirm_run: bool = False) -> None:  # fmt: skip
    stages = train_jepa_stages(run_name, pretrain_epochs=pretrain_epochs, probe_epochs=probe_epochs,
                               val_every=val_every, seed=seed, weighting=weighting, target_mode=target_mode)  # fmt: skip
    submit(run_name, stages, work_seconds, confirm_run, target=run_gpu)


@app.local_entrypoint()
def far_fire(run_name: str, work_seconds: int = 1800, confirm_run: bool = False) -> None:
    submit(run_name, far_fire_stages(run_name), work_seconds, confirm_run, target=run_gpu)


@app.local_entrypoint()
def train_wind(run_name: str, seed: int = 0, work_seconds: int = 4500, confirm_run: bool = False) -> None:
    submit(run_name, train_wind_stages(run_name, seed=seed), work_seconds, confirm_run, target=run_gpu)


@app.local_entrypoint()
def train_probe(run_name: str, encoder_run: str, seed: int = 0, work_seconds: int = 3600,
                confirm_run: bool = False) -> None:  # fmt: skip
    submit(run_name, train_probe_stages(run_name, encoder_run=encoder_run, seed=seed), work_seconds, confirm_run,
           target=run_gpu)  # fmt: skip


def eval_checkpoints_stages(run_name: str, runs: dict[str, str], *, sources: bool = False) -> list[list[str]]:
    """Ring + cell evaluation on validation 2020 of existing runs' best checkpoints ({name: run}); the report includes
    gap-free results (data v3). Models with extra channels must share them; models without read the standard ones."""
    checkpoints = [arg for name, run in runs.items()
                   for arg in ("--checkpoint", f"{name}={DATA / 'runs' / validate_name(run) / 'best.pt'}")]  # fmt: skip
    return [module(
        "eval.rings", "--data", str(DATA / "processed" / "wsts"), "--stats", str(STATS),
        "--cache-dir", "/tmp/fireline-cache", "--years", *map(str, VALIDATION_YEARS), *checkpoints,
        "--device", "cuda", "--amp", "--workers", "4", "--cells", "8", "4",
        "--report", str(DATA / "reports" / validate_name(run_name) / "rings-2020.json"),
        *(source_args("firms_hrrr") if sources else []),  # checkpoints trained with extracted sources
    )]  # fmt: skip


@app.local_entrypoint()
def eval_checkpoints(run_name: str, runs: str, sources: bool = False, work_seconds: int = 1200,
                     confirm_run: bool = False) -> None:  # fmt: skip
    """``runs``: comma-separated name=run pairs, e.g. seed0=unet-sup-02,seed1=v2-seed-1."""
    pairs = dict(item.split("=", 1) for item in runs.split(","))
    submit(run_name, eval_checkpoints_stages(run_name, pairs, sources=sources), work_seconds, confirm_run,
           target=run_gpu)  # fmt: skip


SOURCE_YEARS = (2018, 2019, 2020, 2021)  # data v3 sources; 2021 (test) is extracted only for the final evaluation
HRRR_DATES = {2018: 315, 2019: 231, 2020: 304, 2021: 320}  # unique WSTS dates (v3 manifest; 2021 estimated, not read)
HRRR_BYTES_PER_DATE = 302_000_000  # measured: all fields of one date, shared by every fire burning that day


def extract_source_stages(run_name: str, source: str, *, years: tuple[int, ...] = SOURCE_YEARS,
                          work_seconds: int = 1800, workers: int = 8,
                          fires: tuple[str, ...] = ()) -> list[list[str]]:  # fmt: skip
    """Extract an external source (fireline.data.sources.<source>) for every converted fire of ``years`` into
    /data/extra/<source>/ (one npz per fire; existing outputs are verified and kept, never overwritten)."""
    validate_name(run_name)
    if not years or not set(years) <= set(SOURCE_YEARS):
        raise ValueError(f"years must be within {SOURCE_YEARS}")
    common = ["--data", str(DATA / "processed" / "wsts"), "--years", *map(str, years), "--out", str(DATA / "extra" / source),
              *(["--fire", *fires] if fires else [])]  # optional subset of fire ids (e.g. split a busy year)
    budget = str(max(work_seconds - 120, 60))  # leave the runner time to commit the volume
    if source == "firms":
        return [module("data.sources.firms", *common, "--cache", "/tmp/firms-cache", "--work-seconds", budget)]
    if source == "hrrr":
        cap = int(sum(HRRR_DATES[y] for y in years) * HRRR_BYTES_PER_DATE * 1.15)
        return [module("data.sources.hrrr", *common, "--scratch", "/tmp/hrrr-scratch", "--work-seconds", budget,
                       "--max-download-bytes", str(cap), "--workers", str(workers))]  # fmt: skip
    if source == "gridmet":
        return [module("data.sources.gridmet", *common)]
    raise ValueError("source must be 'firms', 'hrrr' or 'gridmet'")


def source_stats_stages(run_name: str, sources: tuple[str, ...]) -> list[list[str]]:
    """Training-year (2018-2019) normalisation statistics per source into SOURCE_STATS/<source>.json."""
    validate_name(run_name)
    return [module("data.sources.stats", "--extra-root", str(DATA / "extra"), "--source", source,
                   "--years", "2018", "2019", "--out", str(SOURCE_STATS / f"{source}.json")) for source in sources]  # fmt: skip


@app.local_entrypoint()
def source_stats(run_name: str, sources: str = "firms", work_seconds: int = 900, confirm_run: bool = False) -> None:
    submit(run_name, source_stats_stages(run_name, tuple(sources.split(","))), work_seconds, confirm_run)


@app.local_entrypoint()
def extract_source(run_name: str, source: str, years: str = "2018,2019,2020,2021", cpu_cores: int = 2,
                   memory_mib: int = 4096, work_seconds: int = 1800, workers: int = 8, fires: str = "",
                   confirm_run: bool = False) -> None:  # fmt: skip
    year_list = tuple(int(y) for y in years.split(","))
    fire_list = tuple(f for f in fires.split(",") if f)
    stages = extract_source_stages(run_name, source, years=year_list, work_seconds=work_seconds, workers=workers,
                                   fires=fire_list)  # fmt: skip
    submit(run_name, stages, work_seconds, confirm_run, cpu_cores=cpu_cores, memory_mib=memory_mib,
           target=run_source_cpu)  # fmt: skip


@app.local_entrypoint()
def train_v2(run_name: str, variant: str, seed: int = 0, reference_run: str = "", work_seconds: int = 4500,
             cores: int = GPU_CPU_CORES, confirm_run: bool = False) -> None:  # fmt: skip
    """``cores``: 4 (run_gpu) or 8 (run_gpu_wide, with 8 data-loader workers)."""
    if cores not in (GPU_CPU_CORES, GPU_WIDE_CPU_CORES):
        raise ValueError(f"cores must be {GPU_CPU_CORES} or {GPU_WIDE_CPU_CORES}")
    stages = train_v2_stages(run_name, variant=variant, seed=seed, reference_run=reference_run or None, workers=cores)
    submit(run_name, stages, work_seconds, confirm_run, target=run_gpu_wide if cores == GPU_WIDE_CPU_CORES else run_gpu)


@app.local_entrypoint()
def test_year(run_name: str, work_seconds: int = 2400, confirm_run: bool = False) -> None:
    submit(run_name, test_year_stages(run_name), work_seconds, confirm_run, target=run_gpu)
