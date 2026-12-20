# Does Multi-Site Fusion Help Wearable PPG Heart-Rate Estimation?

### An Independent Reproduction and Participant-Level Evaluation

[Research report (PDF)](docs/RESEARCH_REPORT.pdf) · [Slides](docs/slides.pptx) · [Research background](docs/research_background.md) · [Final results](results/final_experiments/FINAL_EXPERIMENT_RESULTS.md) · [Figures](results/figures/README.md)

## Research overview

Photoplethysmography (PPG) is an optical measurement of blood-volume changes in the skin, used by wearables to estimate heart rate. The signal is easily disturbed: movement and poor skin contact can hide the pulse or add periodic artefacts that resemble it.

Different body locations are disturbed at different times, so sensors worn at several places may carry complementary information. More sensors are not automatically better, however. A weak site can add noise, and a fusion model is larger and harder to train than a single-site one.

This project studies that trade-off on the Multi-site PPG dataset, with PPG recorded at an **earring, ring, watch and necklace** during daily life. It reproduces single-site and fusion baselines with independent code and extends their evaluation. It does not propose a new fusion method or architecture.

## Research question

> Does combining multiple wearable PPG locations provide a reliable heart-rate estimation advantage over the strongest individual sensor, and does quality supervision improve the fusion process?

**In brief:** DeepConvLSTM fusion reached the lowest mean absolute error, but its margin over the same network on the earring alone is small and statistically inconclusive. Quality supervision gave a modest improvement in a controlled ablation.

## Experimental approach

| Step | Design |
|---|---|
| Data | 20 participants, four sites, ECG-derived reference heart rate |
| Signal | green PPG resampled to 25 Hz, per-window z-score, 8 s windows aligned across sites |
| Evaluation | participant-grouped 5-fold cross-validation; identical 190,033 test windows for every model |
| Single-site baselines | ResNet1D and DeepConvLSTM |
| Fusion | early, late, fixed and learned-gate fusion |
| Ablation | the same fusion gate trained with and without quality supervision |
| Repetition and statistics | three random seeds for the main models; paired participant bootstrap |

### Workflow

```mermaid
flowchart TD
    A["Multi-site PPG dataset<br/>earring, ring, watch, necklace + chest ECG"] --> B["Preprocessing and synchronisation<br/>25 Hz, z-score, four-site alignment"]
    B --> C["8 s windows<br/>participant-grouped 5-fold split"]
    C --> D["Single-site baselines<br/>ResNet1D, DeepConvLSTM"]
    C --> E["Multi-site models<br/>early, late, fixed and gated fusion"]
    E --> F["Quality-supervision ablation<br/>auxiliary loss on / off"]
    D --> G["Heart-rate predictions"]
    E --> G
    F --> G
    G --> H["MAE and RMSE<br/>against ECG-derived reference"]
    H --> I["Paired participant comparison<br/>and interpretation"]
```

### Gated fusion architecture

```mermaid
flowchart LR
    S["PPG from each site<br/>(4 streams)"] --> E["One encoder per site<br/>ResNet1D or DeepConvLSTM"]
    E --> G["Gate: small network per site<br/>masked softmax weights"]
    E --> W["Weighted sum of<br/>site embeddings"]
    G --> W
    W --> H["Regression head<br/>heart rate"]
    E -.-> Q["Training only: per-site quality<br/>and heart-rate heads"]
```

The diagram shows the embedding-input gate used in the headline results. Quality supervision acts on the encoders through an auxiliary loss; the quality prediction is not fed into this gate. Other gate variants, which also read a quality score or motion features, are described in the report.

## Key results

Mean of seeds 0, 1 and 2 on the same test windows. Lower is better.

| Model | Sensors | MAE (bpm) | 95% CI | RMSE (bpm) |
|---|---|---|---|---|
| ResNet1D | earring | 2.005 | 1.666-2.305 | 3.90 |
| DeepConvLSTM | earring | 1.875 | 1.519-2.195 | 3.88 |
| **DeepConvLSTM multi-site fusion** | 4 sites | **1.804** | 1.484-2.116 | 3.54 |
| Quality-supervised fusion gate (ResNet1D) | 4 sites | 1.833 | 1.556-2.122 | 3.37 |
| Same gate without quality supervision | 4 sites | 1.908 | 1.623-2.194 | 3.49 |
| Gate with quality and motion inputs (ResNet1D) | 4 sites + accelerometer | 1.832 | 1.527-2.119 | 3.35 |

* DeepConvLSTM multi-site fusion has the lowest MAE of these configurations.
* The quality-supervised gate has lower MAE and RMSE than its ablation without quality supervision.
* On the earring alone, DeepConvLSTM has a lower MAE than ResNet1D (1.875 against 2.005).
* The strongest single site matters: much of the gap between fusion and the ResNet1D baseline closes when the baseline uses DeepConvLSTM.

![MAE by model](results/figures/final_mae_by_model.png)

*Mean absolute error with participant-bootstrap confidence intervals; crosses are individual seeds. The axis does not start at zero.*

## Participant-level findings

A lower average error does not mean that most wearers benefit, so models are also compared within each participant. Negative differences favour the first model.

| Comparison | Difference in MAE, bpm (95% CI) | Participants better |
|---|---|---|
| DeepConvLSTM fusion vs DeepConvLSTM earring | -0.036 (-0.110, +0.045) | 12 of 20 |
| Quality-supervised gate vs the same gate without it | -0.070 (-0.125, -0.024) | 16 of 20 |
| DeepConvLSTM fusion vs ResNet1D earring | -0.198 (-0.331, -0.081) | 15 of 20 |

* **Fusion:** an encouraging but statistically inconclusive result. The average favours fusion, the interval includes zero, and the per-seed difference ranges from +0.030 to -0.084.
* **Quality supervision:** a modest positive result whose interval excludes zero. The effect is clear on one seed and weaker on the other two, and it was tested on one architecture.
* **Fusion against ResNet1D:** this comparison changes the encoder and the number of sensors together, so it is not evidence for fusion alone.

![Paired differences](results/figures/final_paired_differences.png)

*Paired participant differences (first minus second). In this figure the ablation is plotted as "no supervision minus supervision", so its sign is reversed relative to the table.*

## Additional analyses

These are exploratory, mostly on seed 0.

| Analysis | Observation |
|---|---|
| Motion and signal quality | earring-only error rises from 1.80 to 2.37 bpm across motion terciles; accelerometer features did not improve prediction of the quality label |
| Site comparison | earring is strongest (2.03 bpm), then ring (5.27), watch (7.80), necklace (8.59) |
| Input length | cropping the 8 s window to 6 s or 4 s gives 2.24 and 2.95 bpm (not re-windowed) |
| Selective prediction | keeping the 80% most confident windows lowers MAE from 1.84 to 1.54 bpm, with wide intervals; calibration is poor |
| Heart-rate range | error is larger at high heart rates, which are rare in the data |
| Participant error tails | 99th-percentile error is about 12-13 bpm for quality-supervised fusion and 16-17 bpm for earring models (no interval estimated) |

## Interpretation

**Observed in these experiments**

* Multi-site sensing can lower average error, and the benefit differs between participants.
* Adding sensors does not by itself guarantee better heart-rate estimation.
* Quality supervision added useful information to one fusion architecture.
* Conclusions depend on the single-site baseline and on evaluating at participant level.

**Hypotheses for future study**

* Fusion may help most for wearers or conditions where the earring signal is poor.
* A longer training budget may change the size of the fusion advantage.

## Reproducibility

Python 3.13 was used.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q                         # 44 tests
```

PyPI's PyTorch for Windows is CPU-only. For a GPU, install a CUDA build from [pytorch.org](https://pytorch.org) first. The original environment is recorded in `requirements-lock.txt`.

Run from the repository root:

```bash
# Dataset (about 5.4 GB, resumable) and 25 Hz cache
python -m src.data.download
python -m src.data.cache
python -m src.data.validate

# Seed-0 experiments
python -m experiments.run_baselines --config configs/baseline.yaml
python -m experiments.run_quality
python -m experiments.run_motion
python -m experiments.run_fusion --config configs/fusion.yaml
python -m experiments.run_uncertainty
python -m experiments.run_combos

# Seeds 1 and 2 (run with S=1 and S=2)
python -m experiments.run_seed_earring --seed S
python -m experiments.run_fusion --variants gate_emb,proposed --seeds S --out_dir results/seeds/fusion_seedS

# Final batch
python -m experiments.run_final --exp A    # DeepConvLSTM earring, seeds 1 and 2
python -m experiments.run_final --exp B    # DeepConvLSTM fusion
python -m experiments.run_final --exp C    # gate without quality supervision

# Evaluation, figures and verification
python -m experiments.aggregate
python -m experiments.report_seeds
python -m experiments.analyze_final
python -m experiments.make_final_figures
python -m experiments.verify_final
```

If Python cannot import `src`, set `PYTHONPATH=.`.

**Verification scope.** The stages above were run individually on Windows, and the unit tests were also run in a clean CPU environment. A fresh-clone reproduction, the single-command `experiments.run_all` pipeline and Linux or macOS have not been verified. Predictions and checkpoints are not distributed, so `verify_final` requires the training runs first; its last step compares file hashes with a local snapshot that is not published, and stops there on a fresh clone after the metric checks.

**Compute.** RTX 3050 6 GB laptop GPU; the final batch took 4 h 40 min and the whole study roughly 15 GPU-hours (estimate). Checkpoints occupy about 5 GB.

## Research scope and future directions

* Leave-one-subject-out evaluation, matching the dataset paper's protocol.
* Longer training budgets selected with validation data and early stopping.
* Participant-conditional analysis of when fusion helps.
* Signal-quality annotations independent of any heart-rate estimator.
* Retraining for each sensor subset, in particular earring plus ring.
* Input-duration experiments with properly re-windowed data.

The present results rest on 20 participants and three seeds, and DeepConvLSTM fusion was still improving near its 25-epoch limit in 11 of 15 runs. Error values are not directly comparable with the dataset paper's, which used a different protocol.

## Repository structure

| Path | Content |
|---|---|
| `src/` | data handling, models, quality features, training, statistics |
| `experiments/` | command-line entry points |
| `configs/` | experiment settings |
| `tests/` | unit tests |
| `results/` | tables, figures, run histories; `final_experiments/` holds the final batch |
| `docs/` | report, slides, background, protocol, dataset specification |
| `model_reports/` | model card |

## References and attribution

* Shao et al., *Multi-site PPG: An In-the-Wild Physiological Dataset from Emerging Multi-site Wearables*, [arXiv:2605.17859](https://arxiv.org/abs/2605.17859).
* Dataset: [snowballlab/Multisite-PPG](https://huggingface.co/datasets/snowballlab/Multisite-PPG), CC BY-NC 4.0, not redistributed here.
* Original code: [jiayimaggieshao/wearable-ppg-dataset](https://github.com/jiayimaggieshao/wearable-ppg-dataset) (GPL-3.0). The code here is an independent implementation.
* Related work is listed in the report's references.

Please cite the dataset paper and, for this code, [CITATION.cff](CITATION.cff). Code is under the [MIT licence](LICENSE). Research use only; this is not a medical device and no clinical claim is made.
