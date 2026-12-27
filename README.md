<h1 align="center">Post-Earthquake Social Media Triage</h1>

<p align="center">
  <b>How much do images and text each contribute when sorting disaster tweets?</b><br>
  Multimodal fusion on CrisisMMD, tested with missing inputs, Turkish text and unseen earthquakes.
</p>

<p align="center">
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Dataset: CrisisMMD v2.0" src="https://img.shields.io/badge/Dataset-CrisisMMD_v2.0-257de0">
  <a href="report/report.pdf"><img alt="Report: PDF" src="https://img.shields.io/badge/Report-PDF-00A888"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#repository-layout">Layout</a> ·
  <a href="report/report.pdf">Report</a> ·
  <a href="report/experiment_log.md">Experiment log</a>
</p>

---

After a major earthquake, response teams need to know which posts are useful, what kind of help they concern and how severe the damage is. This project classifies tweet and image pairs on three tasks and measures what each modality adds.

| Task | Question | Classes | Train / dev / test |
|---|---|:---:|:---:|
| **Informative** | Is the post useful for disaster response? | 2 | 13,608 / 2,237 / 2,237 |
| **Humanitarian** | What kind of information or help does it concern? | 5 | 13,608 / 2,237 / 2,237 |
| **Damage** | How severe is the damage in the image? | 3 | 2,468 / 529 / 529 |

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results_dark.png">
  <img alt="Test macro-F1 for image only, text only and fusion. Informative: 76.1, 72.9, 77.9. Humanitarian: 53.7, 50.8, 56.3. Damage: 59.6, 47.5, 58.4." src="docs/results_light.png">
</picture>

<sub>Test macro-F1, mean over 5 seeds, multilingual CLIP text encoder.</sub>

- **Fusion helps when both modalities carry the label.** Over both text encoders, it gains 2.95 macro-F1 points on *humanitarian* and 1.45 on *informative* compared with the image-only model. On *damage*, where the labels describe only the image, it does not help (-1.64).
- **Fusion holds up better in Turkish.** Trained on English and tested on machine-translated Turkish, the text-only model loses 1.2 to 4.8 points. Fusion loses at most 2.0.
- **Usefulness transfers to unseen earthquakes better than type of help.** With both earthquakes removed from training, fusion drops from 80.6 to 78.9 on *informative* and from 55.9 to 49.1 on *humanitarian*.

### When images are missing

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/missing_images_dark.png">
  <img alt="Macro-F1 falls as more posts lack an image. With no images, models trained with modality dropout score 71.9, 49.8 and 43.5 on the three tasks, against 70.8, 48.2 and 38.8 without it." src="docs/missing_images_light.png">
</picture>

<sub>Mean of the three fusion methods, multilingual CLIP text encoder. The vertical axes differ and do not start at zero.</sub>

Hiding one modality at random during training (modality dropout) reduces the loss when images are missing. It does not help against noisy inputs.

> [!IMPORTANT]
> **Two properties of the dataset limit these scores.** On *informative* and *humanitarian*, the official label is picked at random when the text and image labels disagree. On *informative*, fusion reaches about 92% accuracy where they agree and about 50% where they differ. On *damage*, 62 tweets appear in both training and test; removing them lowers the mean score from 56.6 to 55.1 without changing the conclusion.

All tables are in [`results/tables.md`](results/tables.md), and the full analysis is in the [report](report/report.pdf).

## How it works

```mermaid
flowchart LR
    I["Image"] --> CI["CLIP ViT-B/32<br/>(frozen)"]
    T["Tweet text<br/>English or Turkish"] --> CT["Multilingual encoder<br/>(frozen)"]
    CI --> D["Modality dropout<br/>(training only)"]
    CT --> D
    D --> F["Fusion<br/>concat, late or gated"]
    F --> O1["Informative"]
    F --> O2["Humanitarian"]
    F --> O3["Damage"]
```

A separate small network is trained for each task. The encoders stay frozen, so features are extracted once and the experiments run on a laptop.

| Experiment | What it tests |
|---|---|
| **E1** Main comparison | Image only, text only and three fusion methods, with 5 seeds |
| **E2** Modality contribution | Shapley values from removing each modality at test time |
| **E3** Robustness | Missing and noisy images or text |
| **E4** Turkish | Training on English or Turkish, testing on Turkish |
| **E5** Unseen earthquakes | Training without the Mexico and Iraq/Iran earthquakes, testing on them |

## Quick start

**1. Install**

```bash
git clone https://github.com/gocenalper/crisis-triage-mm.git
cd crisis-triage-mm/code
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Test the code on synthetic data** (no download needed)

```bash
python -m pytest -q
```

**3. Get the data and extract features** (about 2 GB of images, plus the model weights)

```bash
bash scripts/download_data.sh
python -m src.extract --root data/CrisisMMD_v2.0 --splits data/crisismmd_datasplit_all --out features
```

**4. Run all experiments and rebuild the report tables**

```bash
mkdir -p results
bash scripts/run_all.sh results/run1
python scripts/build_report_tables.py results/run1 ../report/tables
```

`extract` also translates the tweets into Turkish. The experiments in step 4 run on the CPU.

**5. Try it on your own posts** (after step 3)

```bash
python -m src.demo train --features features --out models    # a few seconds on a laptop CPU
python -m src.demo app --models models                        # web app at http://127.0.0.1:7860
python -m src.demo predict --models models --image photo.jpg --text "Buildings collapsed near the square"
```

The demo uses gated fusion with modality dropout on the multilingual CLIP encoder. Give a photo, a tweet (English or Turkish), or both. For each task the app shows the fused answer with its probabilities, and what the image alone and the tweet alone would say.

## Repository layout

```text
code/
  src/         data loading, feature extraction, models, training, experiments, analysis, demo app
  scripts/     download, full run, dataset checks, report tables, README charts, demo video
  tests/       unit tests and an end-to-end test on synthetic data
results/       raw records (runs.jsonl), tables and figures
report/        report (PDF and LaTeX) and experiment log
logs/          installation, download, translation and extraction logs
docs/          README charts
```

The dataset, the extracted features and the Turkish translations are not included because they contain or derive from the original tweets. The code recreates them.

## Limitations

- The Turkish text is machine-translated. Real Turkish disaster posts were not tested.
- The encoders were not fine-tuned.
- The system is a first sorting aid and does not replace human judgement.

## Data and references

This project uses [CrisisMMD v2.0](https://huggingface.co/datasets/QCRI/CrisisMMD). Please follow its terms of use and cite its authors:

- F. Alam, F. Ofli, M. Imran. *CrisisMMD: Multimodal Twitter Datasets from Natural Disasters.* ICWSM 2018. [arXiv:1805.00713](https://arxiv.org/abs/1805.00713)
- F. Ofli, F. Alam, M. Imran. *Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response.* ISCRAM 2020. [arXiv:2004.11838](https://arxiv.org/abs/2004.11838)

---

<p align="center"><sub>Alper Göçen · YZM 5110 Multimodal Learning, Project 2 · Yıldız Technical University</sub></p>
