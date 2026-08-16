# Calibrated & Explainable Chest X-Ray Diagnosis

Multi-class chest X-ray classification (COVID-19 / Viral Pneumonia / Lung Opacity / Normal) evaluated the way a
clinical deployment review would evaluate it — not just clean-test accuracy, but **calibration**, **explainability**,
and **robustness to imaging-quality shifts**.

## Why

Most public chest X-ray classifiers report a single clean-test accuracy number and stop there. That number alone
does not tell you whether the model is:
- **honest about its confidence** (a model can be 90% accurate and still be badly overconfident on the 10% it gets wrong),
- **looking at the right thing** (a well-documented failure mode in this dataset family is models learning
  scanner artifacts, laterality markers, or borders instead of lung pathology), or
- **robust to routine image variation** (different scanner, compression, exposure) rather than just the exact
  preprocessing pipeline it was trained on.

This project trains a DenseNet-121 transfer-learning classifier and then runs it through all three checks.

## Method

| Stage | What it measures | Technique |
|---|---|---|
| Discriminative performance | Is the model accurate? | Accuracy, macro-F1, macro-AUROC, confusion matrix |
| Calibration | Can you trust its confidence? | Expected Calibration Error (ECE), reliability diagrams, temperature scaling |
| Explainability | Is it looking at the right evidence? | Grad-CAM on the final dense block |
| Robustness | Does it hold up under real-world image variation? | Accuracy under 6 corruption types × 3 severities (Gaussian noise, blur, brightness, contrast, JPEG compression, low resolution) |

**Dataset:** [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
(Kaggle, ~21,000 images, CC-BY, used in multiple peer-reviewed papers). 70/15/15 stratified train/val/test split.

**Model:** DenseNet-121, ImageNet-pretrained (the standard backbone in the chest X-ray literature since CheXNet),
fine-tuned with class-weighted cross-entropy, mixed precision, cosine LR schedule, and early stopping on validation
macro-F1.

## Results

Evaluated on a held-out test set of 3,175 images (140 misclassified).

| Metric | Value |
|---|---|
| Clean test accuracy | 95.59% |
| Macro-F1 | 96.29% |
| Macro-AUROC | 99.57% |
| ECE before calibration | 1.77% |
| ECE after temperature scaling | 1.16% (T = 1.385) |
| Mean accuracy across corruptions (wild/OOD) | 68.82% |
| Robustness gap (clean − wild) | 26.77 points |

![Confusion Matrix](confusion_matrix.png)
![Calibration Reliability Diagrams](calibration_reliability.png)
![Robustness Curve](robustness_curve.png)
![Top Failure Cases with Grad-CAM](failure_cases_gradcam.png)

## Key findings

- **Clean performance is strong and well-calibrated.** 95.59% accuracy / 96.29% macro-F1 / 99.57% macro-AUROC on
  held-out test data, with low baseline miscalibration (1.77% ECE) that temperature scaling reduced further to
  1.16% — the model's confidence scores are close to trustworthy out of the box, and cheaply improvable with a
  single learned scalar.
- **The headline number hides a large robustness problem.** Mean accuracy collapses to 68.82% under the
  corruption benchmark — a **26.77-point gap** from clean performance. A model that looks deployment-ready on a
  standard test split is materially less reliable under routine imaging variation, which is exactly the failure
  mode a single clean-accuracy number hides.
- **Not all corruptions are equally dangerous — sensor-noise-like and resolution shifts are the failure mode
  that matters.** Gaussian noise causes a near-total collapse from 86.3% (mild) to 19.3% (moderate) to 17.1%
  (severe) — accuracy is already gone by the *second* severity level, not a gradual decline. Low resolution shows
  the same cliff at severity 3 (87.1% → 55.3% → 19.4%). Blur degrades more gradually but still ends low (93.6% →
  70.0% → 38.0%). By contrast, brightness and contrast shifts are handled well even at the most severe setting
  (95.4% → 91.7% → 79.9% and 95.8% → 95.1% → 91.6% respectively) — the model has effectively learned
  exposure-invariance but not noise- or resolution-invariance, which tracks with standard training-time
  augmentation (ColorJitter) covering the former but not the latter.
- **The most confident errors cluster around Normal ↔ Lung_Opacity confusion.** All 8 top misclassifications
  (each with >99.4% predicted confidence) involve Normal, Lung_Opacity, COVID, or Viral Pneumonia being confused
  pairwise — e.g. a true Normal case predicted Lung_Opacity at 99.99% confidence, and a true Lung_Opacity case
  predicted Normal at 99.70% confidence. These are the cases most worth a second human read in any deployment
  setting, since the model is maximally confident while being wrong.
- **Grad-CAM shows at least one plausible shortcut-learning case.** In the true-Lung_Opacity / predicted-COVID
  example, attention is split between a plausible lung region and the scanner marker/text in the image corner —
  suggesting the model may be partly keying off non-anatomical image artifacts rather than pathology alone, the
  same failure mode documented in the HAR project's baseline model. Worth a targeted follow-up (e.g. masking
  corner markers at training time) before trusting this class boundary.

## Repo structure

```
.
├── Chest_Xray_Calibrated_Explainable_CV.ipynb   # full pipeline, Colab-ready
├── predict.py                                    # standalone CLI inference on a trained checkpoint
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── results_summary.json                          # generated by the notebook
├── robustness_results.csv                        # generated by the notebook
├── top_failure_cases.csv                          # generated by the notebook (Section 10)
├── confusion_matrix.png                           # generated by the notebook
├── calibration_reliability.png                    # generated by the notebook
├── robustness_curve.png                           # generated by the notebook
└── failure_cases_gradcam.png                       # generated by the notebook (Section 10)
```

## How to run

1. Open `Chest_Xray_Calibrated_Explainable_CV.ipynb` in Google Colab (Runtime → GPU → T4).
2. Get a free Kaggle API token (kaggle.com → Settings → API → Create New Token) and paste it into the
   `KAGGLE_API_TOKEN` line in the setup cell.
3. Run all cells top to bottom (~25–35 min on a T4 for 12 epochs).
4. Download the generated PNGs, CSVs, and `results_summary.json`, and commit them alongside the notebook (see
   `.gitignore` — the raw dataset and the Kaggle token are excluded on purpose).

## Model weights

`best_model.pt` (the trained checkpoint, ~30MB) is **not committed to this repo** — GitHub rejects any file over
100MB outright, and even a smaller file like this one is bad practice to store directly in git history. This is
standard for ML repos; weights are versioned separately from code. Pick one:

- **Retrain it yourself** — run the notebook end-to-end; it reproduces `best_model.pt` in ~25–35 minutes on a free
  Colab T4. This is the path of least setup.
- **Host it on Hugging Face Hub** — create a free Model repo at huggingface.co, upload `best_model.pt` there, and
  link to it from this README. This is the standard place ML practitioners expect to find checkpoints, and it
  keeps `predict.py` usable without rerunning the whole notebook. Optionally have `predict.py` auto-download it
  with `huggingface_hub.hf_hub_download()`.
- **Attach it as a GitHub Release asset** — Releases allow files up to 2GB, separately from the repo's git
  history. Repo page → Releases → Create a new release → attach `best_model.pt`.

Whichever you pick, update the line below with the actual link or instructions once decided:

> Download weights: *[not yet hosted — see options above]*

### Running inference standalone

Once you have `best_model.pt` (from either path above), you don't need the notebook to use the model:

```bash
pip install -r requirements.txt
python predict.py --image path/to/xray.png --gradcam
```

`predict.py` is included in this repo regardless of whether the checkpoint is hosted yet — it's part of the
project's engineering surface (CLI inference, Grad-CAM overlay generation, batch support) and is meant to be read
even before you have weights to run it against.

## Relation to prior work

This robustness-benchmarking methodology (corruption types × severities, clean-vs-wild accuracy gap) mirrors the
approach used in my [Human Action Recognition project](../har-action-recognition) — applied here to a medical
imaging setting where the stakes of silent failure are higher.

## References

- Huang, G. et al. *Densely Connected Convolutional Networks*, CVPR 2017. (DenseNet-121 backbone)
- Selvaraju, R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- Guo, C. et al. *On Calibration of Modern Neural Networks*, ICML 2017. (temperature scaling / ECE methodology)
- Rahman, T. et al. *Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray
  Images*, Computers in Biology and Medicine, 2021. (dataset source paper)

## License

Code: MIT (see `LICENSE`). Dataset: CC-BY (COVID-19 Radiography Database, see Kaggle page for citation terms).
