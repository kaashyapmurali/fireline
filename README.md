# Fireline

Fireline predicts which 375 m pixels of an active wildfire will be burning tomorrow, from the last five days of
satellite, weather and terrain data. It also tests whether self-supervised pretraining with a joint-embedding
predictive architecture (JEPA) helps.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/fire-timeline-dark.gif"><img src="assets/fire-timeline.gif" width="480" alt="The 2021 Dixie Fire day by day on shaded terrain: today's fire, and tomorrow's fire coloured as predicted, missed or a false alarm."></picture></p>

**Next-day fire · test year 2021 · 3,337 fire-days**

| Method | AP | F1 at 0.5 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Persistence (tomorrow = today) | 0.287 | 0.53 | 0.53 | 0.53 |
| Neighbourhood (share of fire in a 5 × 5 window) | 0.407 | 0.49 | 0.56 | 0.43 |
| **Fireline U-Net** | **0.603** | **0.61** | **0.62** | **0.61** |

Fire covers 0.3% of valid pixels, so a constant score gets AP 0.003. The model row is one of three training runs, the
one with the median validation AP; the three score 0.599 ± 0.005 on 2021. All choices were made on 2020; 2021 had
also been used to evaluate an earlier version of the model with the benchmark's channels only (AP 0.567).

Three findings:

- **Skill is near the fire.** 80% of tomorrow's fire is already burning or within 750 m of today's, and the model
  reaches AP 0.81 and 0.45 there. Beyond 1.9 km it is below 0.1 ([Analysis](#analysis-where-tomorrows-fire-comes-from)).
- **Better observations helped; changes to training did not.** Adding NASA FIRMS fire detections raised AP by 0.04
  on both validation and test; wind features, far-fire weighting and JEPA pretraining did not help
  ([JEPA](#does-jepa-pretraining-help), [What didn't help](#what-didnt-help)).
- **The benchmark's vegetation channels leak the future.** NDVI and EVI2 composites include observations from up to
  15 days after the prediction day ([Leak](#a-leak-in-the-benchmark)).

## Task

Given five consecutive days of data for one fire, predict a probability of active fire for every pixel on the next
day. The label is the next day's VIIRS active-fire detection. Results are reported as average precision (AP) over all
pixels, which does not depend on a threshold, and as F1 at a probability of 0.5.

## Data

[WildfireSpreadTS](https://zenodo.org/records/8006177)
([Gerard et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ebd545176bdaa9cd5d45954947bd74b7-Abstract-Datasets_and_Benchmarks.html))
has one image per fire and day for 607 US fires from 2018 to 2021 (13,607 images), with 23 channels at 375 m: active
fire, VIIRS reflectance and vegetation indices, GRIDMET weather, GFS forecasts, drought index, terrain and land cover.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/data-dark.webp"><img src="assets/data.webp" width="100%" alt="The 607 fires by year, one dot per fire, with the chronological split into training, validation and test; and the groups of input channels, with examples from the Dixie Fire."></picture></p>

The split is chronological: train on 2018–2019 (250 fires, 5,198 images), select on 2020, test on 2021. The GFS
forecast wind direction is dropped (the released data stores only its axis), and observed wind is converted to east
and north components.

Two additions go beyond the benchmark:

- **FIRMS fire detections.** The benchmark's fire mask matches one VIIRS satellite (Suomi-NPP).
  [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) adds the second (NOAA-20, about 50 minutes apart in the same
  orbit) and, per detection, its fire radiative power and time. Six channels per day: maximum and total fire
  intensity, detection count, the NOAA-20 fire mask, passes with fire and the latest detection hour, from the input
  day's detections only.
- **Detection gaps.** On some days the satellites record almost no fire while it is clearly still burning (clouds,
  smoke, a missed pass). A fixed rule marks a day as a gap when its fire is at most 5% of the fire seen in the two
  days before and after (14 of 3,287 validation days, 43 of 3,337 test days). Gap days are not used as training
  targets, and flags tell the model when today's fire, vegetation, reflectance or weather was not observed. Headline
  scores include every day; without gap days they are about 0.007 higher.

## Model

A U-Net with an encoder that reads one day at a time (four residual stages, 32–128 channels, down to 1/8 resolution),
a 1 × 1 convolution that fuses the five days at each scale, and a decoder that also receives today's fire mask at full
resolution. 1.5M parameters, trained with binary cross-entropy + soft Dice on 128 × 128 crops biased towards fire.

This is a deliberately small prototype, roughly a tenth of the size of the benchmark's Res18 U-Net and close in
scale to its small UTAE. The table shows **size and design, not a leaderboard**: the papers average over held-out
years (12 folds for WSTS, four for WSTS+), while this project uses one chronological split (validation 2020,
test 2021). No AP values are compared across rows. Counts are from
[Gerard et al., Table 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf)
and [Lahrichi et al., Table 2](https://arxiv.org/html/2502.12003v3#S5.T2); this project's count comes from the bundle.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/model-size-dark.webp"><img src="assets/model-size.webp" width="100%" alt="Model size and design: the small Fireline prototype, benchmark ResNet U-Nets, transformers, UTAE and ConvLSTM. Sizes are sourced; scores are deliberately not compared."></picture></p>

Supervised training uses **one output loss**, binary cross-entropy + soft Dice with equal weights over valid
(non-padding) pixels, computed in float32 and backpropagated through the whole model. The shared encoder receives
gradients from all five days; it has no separate supervised loss. Dice is differentiable F1-style overlap: it ignores
true negatives but penalises false alarms. BCE scores probability errors; adding Dice does not guarantee calibration.
The figure below reads the saved AdamW settings, warm-up/cosine schedule, gradient clipping, batch size and epoch
count from the bundle. The checkpoint is chosen by **validation AP**, not training loss.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/training-loss-dark.webp"><img src="assets/training-loss.webp" width="100%" alt="The single output loss: BCE and batch-global soft Dice formulas, Dice's derivation from F1, valid-pixel masking, smoothing, end-to-end gradients, optimiser and validation-AP checkpoint selection."></picture></p>

Each sample has **29 daily channels over five days** (18 from the benchmark, 7 from FIRMS and 4 missing-data flags),
plus **21 static channels** (including 17 one-hot land-cover classes). The shared encoder reads 29 + 21 = 50 channels
per day: days are folded into the batch, not stacked into 250 input channels. The walk-through shows all daily inputs, separate static views, daily-mean wind arrows,
physical-value ranges, encoder features at all four scales, fused and decoder maps, and tensor shapes and parameter
counts from the model. Its example is the Dixie Fire on **7 September 2021 → 8 September**, with inputs from 3–7 September,
chosen by the same fixed input-coverage rule as the website report.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.webp"><img src="assets/architecture.webp" width="100%" alt="All daily and static inputs for one Dixie Fire sample, tensor shapes, the shared per-day encoder and residual blocks, four feature scales, temporal fusion, U-Net skip connections, decoder maps and the fire-mask prediction head."></picture></p>

The per-day encoder lets a pretrained encoder be swapped in without changing anything else (the JEPA experiment).
The direct path for today's fire mask gives the model the strong prior that most fire stays where it is.

## Results

AP summarises the precision–recall trade-off over every threshold. The example below is one test day at a threshold
of 0.5; the shaded area under the curve is that day's AP.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/explainer-dark.webp"><img src="assets/explainer.webp" width="100%" alt="One Dixie Fire day: hits, false alarms and misses at a threshold of 0.5, with precision, recall and F1, and the day's precision-recall curve with AP 0.64."></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/comparison-dark.webp"><img src="assets/comparison.webp" width="100%" alt="AP, F1, precision and recall on the test year for persistence, the neighbourhood score and the model."></picture></p>

The model ranks pixels much better than either baseline. As a yes/no map at 0.5 it is ahead on precision and recall
at once and flags 0.98 times the area that burns. Every method scores higher on 2021 than on 2020 (persistence 0.287
against 0.196): 2021 has less fire far from the previous day's.

## Analysis: Where Tomorrow's Fire Comes From

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/rings-dark.webp"><img src="assets/rings.webp" width="100%" alt="Share of tomorrow's fire, AP and lift over chance per method, by distance from today's fire; baselines sit at 1× beyond 1.9 km."></picture></p>

Each ring further from today's fire roughly halves the model's AP, which shows absolute usefulness. **Lift** (AP
divided by the ring's fire share; 1× is chance) shows skill relative to chance: on the test year the model is
1.5× chance on pixels burning today, 3.2× within 750 m, and 6.1–10× at 0.75–3.75 km. The baselines cannot reach fire
more than 1.9 km away at all, so their lift there is exactly 1×; the model can, but rarely does. Lift in the rarest
rings rests on tiny fire shares and few pixels, so it is noisy. In images with no fire in the benchmark's mask today,
FIRMS often shows fire the mask missed (AP 0.23 there): a better observation rather than a better forecast.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/days-dark.webp"><img src="assets/days.webp" width="100%" alt="F1 per test fire-day against the share of tomorrow's fire more than 1.9 km from today's, with pooled F1 per band."></picture></p>

On days where the fire stays close, pooled F1 is 0.66; on the 279 days where most of the next day's fire is far away,
it is 0.31, much of it fire that FIRMS saw and the benchmark's mask did not.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/concentration-dark.webp"><img src="assets/concentration.webp" width="100%" alt="Cumulative share of far fire against the number of fire-days, largest first: half of it in 36 days in 2020 and 105 days in 2021."></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/far-fire-dark.webp"><img src="assets/far-fire.webp" width="100%" alt="Far fire split into burned nearby in the last days, no clear view today, downwind of today's fire, and none of these, for 2020 and 2021."></picture></p>

Most far fire has no visible cause in the inputs. Downwind of today's fire covers 35–41%, only slightly more than a
random 120° cone would; the weather inputs are daily means at about 4.6 km. Detection gaps add to the problem:

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gap-dark.webp"><img src="assets/gap.webp" width="100%" alt="Dixie Fire, 3 to 6 August 2021: no detections on 4 August between two large days; the model's predictions scored against each next day."></picture></p>

## Does JEPA Pretraining Help?

Supervised training learns only from tomorrow's fire mask: 0.3% positive pixels on about 5,200 labelled fire-days.
A JEPA learns by predicting the *representation* of the next day from the previous five, with no labels, and can
ignore what is unpredictable (clouds, sensor noise) instead of reconstructing pixels. All JEPA runs used the
benchmark's channels only, so they are compared with the earlier version of the U-Net (test AP 0.567), not the final
model with FIRMS detections.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/jepa-setup-dark.webp"><img src="assets/jepa-setup.webp" width="100%" alt="Pretraining: the per-day encoder and a predictor forecast tomorrow's latent grid from a moving-average target encoder; then the encoder is frozen and the spread model's fusion and decoder are trained on fire labels."></picture></p>

Three variants were pretrained on 2018–2019: **JEPA-next** predicts tomorrow's latent map; **JEPA-change** predicts
the change from today's latent, with the loss divided by that of predicting no change. Both weight cells near fire
today or tomorrow. **JEPA-weighted** predicts tomorrow's latent map but emphasises cells where the fire changes.
All three use fire-weighted latent prediction plus variance/covariance regularisation. Viability gates were fixed
before any result: no collapse, a
predictor at least 10% better than copying today's latent near the fire, and a frozen-encoder AP within 0.03 of the
supervised model on validation (0.43 or more).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/jepa-dark.webp"><img src="assets/jepa.webp" width="100%" alt="Predictor error relative to copying today's latent per variant, and next-day AP with the encoder frozen on the test year."></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/jepa-curves-dark.webp"><img src="assets/jepa-curves.webp" width="100%" alt="Validation AP during probe training for the supervised model, JEPA-change, the random encoder and JEPA-next."></picture></p>

JEPA-change passed the predictor gate but reached AP 0.403 on validation (0.514 on test), 0.015 (0.017) above a frozen
random encoder: within single-run noise. Verdict, by the pre-registered rule: not viable at this data scale.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/ladder-dark.webp"><img src="assets/ladder.webp" width="100%" alt="Test AP adding one part at a time: persistence 0.287, neighbourhood 0.407, random frozen encoder 0.497, supervised U-Net 0.567, with JEPA-change at 0.514."></picture></p>

Why it failed:

- **Little room for the encoder.** A random frozen encoder already reaches 88% of the full U-Net's AP; most skill
  comes from today's fire and the trained decoder. JEPA-change recovered about a quarter of the remaining gap.
- **Copying was almost the right answer.** JEPA-next's representation barely changed between days (copy error about
  1% of the target variance): terrain, land cover and most weather are the same tomorrow.
- **No extra data.** Pretraining used the same 2018–2019 fires as supervised training. JEPA is most promising with far
  more unlabelled data (every day, with or without fire), few labels, or sub-daily inputs.

**Masked JEPA and fine-tuning.** A second round targeted these reasons: hide tiles of today's satellite observations
(fire mask and reflectance; weather and terrain stay visible), as clouds or smoke would, and predict their
representation as well as tomorrow's; then fine-tune the whole model from the pretrained encoder instead of freezing
it, and once with only a tenth of the labelled fires. The pretraining worked (no collapse; on hidden fire tiles 25%
closer to the true representation than yesterday's), but no setting cleared the pre-registered +0.03 bar:

| Validation AP (2020) | JEPA | Without pretraining | Difference |
| --- | ---: | ---: | ---: |
| Encoder frozen, only the decoder trained (vs a random frozen encoder) | 0.403 | 0.388 | +0.015 |
| Whole model fine-tuned, all labels (vs trained from scratch, 3 seeds) | 0.454 | 0.460 | −0.006 |
| Whole model fine-tuned, 10% of the labelled fires (vs scratch, same 10%) | 0.335 | 0.322 | +0.013 |

Every training day here comes with a free label, tomorrow's fire map, so pretraining on the same fires adds no new
information. JEPA is more promising where unlabelled data far outnumbers labels: other regions or sensors, or years
without fire labels.


## A Leak in the Benchmark

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/leak-dark.webp"><img src="assets/leak.webp" width="100%" alt="The 16-day composite window around the prediction day, and the mean NDVI change at composite updates for pixels that burn within the window, later, or never."></picture></p>

NDVI and EVI2 are 16-day composites, updated every 8 days. The value on day t comes from the latest composite whose
window started within the previous 15 days, so the window reaches 8–15 days past t. Pixels that burn inside it
already lose NDVI at the update: AUC 0.62 against unburned neighbours (0.61–0.63 every year; EVI2 0.57).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/leak-fires-dark.webp"><img src="assets/leak-fires.webp" width="100%" alt="Per fire: NDVI drop of pixels about to burn minus that of unburned neighbours; 287 fires lower, 165 no difference, 41 higher."></picture></p>

Results here use the channels as published, for comparability with other work on the benchmark. A deployed model
would need composites that end before the prediction day.

## What Didn't Help

Five extra channels per day (distance to today's fire, the fire mask shifted 0.75, 1.5 and 3 km downwind, and how far
the wind blows uphill) were pre-registered to raise AP by 20% at 0.75–3.75 km. Tested on the earlier inputs (the benchmark's channels only), they
did not, in either year, and made training converge faster without changing where it ends. Pointing the training at
far fire (weighting and oversampling it) did not help either, and a single-run model with hourly HRRR weather, fuel
moisture and fire history improved far fire on validation but did worse near the fire and overfit.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/wind-dark.webp"><img src="assets/wind.webp" width="100%" alt="AP with and without the wind features, by distance ring, on validation and test."></picture></p>

## Limitations and Next Steps

- **One fire map per day.** Runs that start and end between satellite passes are invisible; gaps (the Dixie Fire on
  4 August) are scored as if the fire stopped.
- **Daily weather at about 4.6 km.** The afternoon wind shift or gust that drives a run is averaged away.
- **No ignition sources.** Lightning, embers and people are not inputs; 39% of far fire in 2021 (52% in 2020) has no
  visible cause.
- **Vegetation from the future, or missing.** See the leak above; some days have no composite.
- **Noisy labels.** Detections, not burned area: low-intensity fire is missed and the same ground can flare again.
- **Few fires, one validation year.** 250 training fires; every choice was made on 2020, and the experiments that did
  not help mostly have one run each. The model's validation AP varies by about 0.003 (SD) across three seeds.
- **Probability calibration is unchecked.** The model ranks much better by AP, but its test-year Brier score is
  slightly worse than the neighbourhood baseline's (the ordering reverses on validation). Overconfidence is
  plausible, not established: no reliability diagram or calibration-error check was made, and Brier alone cannot
  diagnose calibration. The table below reads the saved results; its constant-fire-share row is a hindsight reference.

- **Larger model and temporal attention.** Try a U-Net with a pretrained ResNet-18 encoder and content-dependent
  day weighting instead of fixed 1 × 1 fusion. The [WSTS+ paper](https://arxiv.org/html/2502.12003v3#S5.T2) found
  modest gains over five-day stacking on original WSTS, not a guarantee of gains here; larger models alone did
  not improve consistently. Judge each change with several validation seeds and confirm on a new held-out season.
  Far fire remains limited by the inputs.

- **Check and calibrate probabilities.** Measure reliability and expected calibration error on validation, overall
  and by distance ring, then fit positive-temperature scaling, positive-slope Platt scaling or isotonic regression
  on 2020. Strictly increasing transforms preserve AP and precision–recall curves; isotonic can introduce ties and
  change AP. Reuse saved validation predictions where available, or make one validation-only prediction pass—no
  network retraining. Check transfer on a fresh held-out season; seasonal updates need a separate labelled calibration
  period, never the test labels. These remain next-day active-fire-detection probabilities, not burned-area estimates.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/calibration-dark.webp"><img src="assets/calibration.webp" width="100%" alt="Saved validation and test Brier scores for a hindsight constant-fire-share reference, persistence, the neighbourhood baseline and Fireline. Calibration is unverified; proposed validation-only calibration must be checked under seasonal shift."></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/next-steps-dark.webp"><img src="assets/next-steps.webp" width="100%" alt="Next steps: probability calibration, targeted training, a larger pretrained encoder and temporal attention with modest benchmark evidence and measured validation seed noise, richer fire and weather inputs, and a new held-out season."></picture></p>

## Repository Layout

```
src/fireline/
  data/       WildfireSpreadTS download and conversion (per-fire .npz), features, samples, caching, detection gaps,
              extra channels (missing-data flags, fire history), external sources (FIRMS, HRRR, GRIDMET)
  models/     spread model (per-day encoder, fusion, decoder)
  train/      supervised training
  jepa/       masked JEPA pretraining (the experiment that did not help)
  baselines/  persistence and neighbourhood baselines, normalisation statistics
  eval/       AP/F1/IoU, distance-ring evaluation, full-image inference per fire
  analysis/   far-fire attribution, composite-leak analysis
modal_app.py  runs every stage on Modal (CPU for data and analyses, L4/A10 GPU for training and evaluation)
report/       report pipeline: scripts, figure capture and the generated bundle (numbers + imagery)
assets/       README figures, captured from the website report (drawn from report/bundle)
tests/        CPU unit tests on synthetic data
```

Code for earlier experiments that are only summarised here (JEPA-next and JEPA-change with frozen-encoder probes,
far-fire weighting, the parked lightning source) is kept at the git tag `experiments-archive`.

## Setup

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group dev                         # add --group cloud for Modal, --group notebook for the report
```

**Data.** WildfireSpreadTS (CC BY 4.0) is not included. The ingest streams fires straight from the Zenodo archive and
converts each to one `.npz` file:

```bash
uv run python -m fireline.data.ingest --year 2019 --list
uv run python -m fireline.data.ingest --year 2019 --all --workers 8 --out datasets/processed/wsts
```

## Reproduce

Every stage runs on Modal in its own environment (`fireline`) with a hard time budget; see the docstring of
`modal_app.py`. Without `--confirm-run` an entrypoint only prints its plan. Runs never overwrite earlier outputs.

```bash
M="modal run -e fireline --detach modal_app.py"
$M::ingest_full --run-name ingest-wsts-01 --confirm-run                  # convert and validate all four years
$M::baselines --run-name baselines-01 --confirm-run                      # statistics and baselines (2020)
$M::extract_source --run-name firms-extract-02 --source firms --confirm-run   # FIRMS detections per fire (2018-2021)
$M::source_stats --run-name source-stats-firms --sources firms --confirm-run  # training-year statistics
$M::train_v2 --run-name v3-firms-0 --variant firms --seed 0 --confirm-run  # the model (seeds 0, 1, 2)
$M::test_v3 --run-name test-2021-v3b --confirm-run                       # test year: the model's three seeds
$M::report_model --run-name report-model-01 --confirm-run                # per-day counts for the report figures
$M::far_fire --run-name far-fire-01 --confirm-run                        # distance rings, far-fire attribution
$M::composite_leak --run-name leak-wsts-01 --confirm-run                 # vegetation-composite leak
$M::jepa --run-name mjepa-01 --confirm-run                               # masked JEPA: pretraining + fine-tuning
$M::label_efficiency --run-name labeff-01 --fraction 0.1 --confirm-run   # JEPA with 10% of the labelled fires
$M::train_wind --run-name unet-wind-01 --confirm-run                     # wind features (earlier inputs)
```

**Report.** The website report and this README are built from one committed bundle, `report/bundle/`; see
[report/README.md](report/README.md).

## Tests

```bash
uv run pytest
uv run ruff check .
```

## License

Code: MIT ([LICENSE](LICENSE)). Imagery and numbers derived from WildfireSpreadTS are under CC BY 4.0
([LICENSES/WildfireSpreadTS-CC-BY-4.0.md](LICENSES/WildfireSpreadTS-CC-BY-4.0.md)).
