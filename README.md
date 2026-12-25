# PalmFuse-CD

Code and results for the paper

> **Cross-Dataset Few-Shot Palmprint Recognition with Local Gabor Experts and Generic Features**
> Manar Abu Alkhair and Mohammed Alhanjouri
> Department of Computer Engineering, Islamic University of Gaza; University College of Applied Sciences (UCAS), Gaza.

We study palmprint recognition when the capture device changes and the test persons were never seen in training, with only a few images per person. The final model fuses three embeddings with equal weights: a spatial ResNet-18 and a local Gabor-amplitude ResNet-18, both trained on the source database (*PalmFuse S+A*), and a frozen ImageNet ResNet-18. Batch-norm statistics are re-estimated on unlabelled target images (AdaBN) in the cross-dataset settings.

## Repository layout

```
code/       the experiment code as it was run in Google Colab
  setup.py    data loading (PalmDS), spatial / Fourier networks, CosFace, few-shot evaluation
  models.py   reliability gate, PalmFuse v1, degradation (shift simulation), log-Gabor bank, PalmFuse2
  seeds.py    PalmFuse S+A (two experts), seed control, multi-seed runs
  extras.py   learnable Gabor, size-matched ensemble, FACT-style augmentation, AdaBN, Rank-1 / EER
  boot.py     loads the four files above; THU fixed crop, ImageNet init, official CompNet / CCNet, 256-px runs
scripts/    evaluation cells from the notebooks, collected into files
  final_eval.py   final model, 5-seed comparison, paired t-tests, inference time, parameter count
  lutbio_roi.py   palm ROI extraction for LUTBIO
  lutbio_eval.py  LUTBIO within-sensor and cross-sensor evaluation, orientation check
splits/     ROI metadata and person-disjoint 60/20/20 splits for 11K Hands and THUPALMLAB
results/    all result CSV files used for the tables and figures of the paper
```

The files in `code/` are the code that was run; only comments and printed messages were translated to English and one block that had been pasted twice in `boot.py` was removed, so the computations are unchanged. The files in `scripts/` were collected from notebook cells after the experiments and tidied for reading; small implementation details may differ from the cells that produced `results/`. The numbers in the paper come from the CSV files in `results/`.

## Data

No images are included in this repository. Each database must be obtained from its owners.

| Database | Use in the paper | Access |
|---|---|---|
| 11K Hands (Afifi, 2019) | source and target | public download from the authors' site |
| THUPALMLAB (Tsinghua) | source and target | on request from the owners |
| LUTBIO (Yang et al., *Information Fusion*, 2025) | test only | on request from the LUTBIO team; its licence does not allow redistribution |

`splits/split_11k.csv` and `splits/split_thu.csv` list every ROI image used, its palm identity and its split (train / val / test, divided by person). `splits/roi_thu_centers.csv` gives the detected palm centres for THUPALMLAB; the fixed crop has a half-size of 415 px around this centre.

## Setup

The experiments were run on Google Colab with one T4 GPU.

```bash
pip install -r requirements.txt
```

The code expects a working folder on Google Drive (`/content/drive/MyDrive/palmfuse`) holding the code files, the ROI archives and the checkpoints. Change `SAVE` in `code/setup.py` and `P` in `code/boot.py` to use another folder. `boot.py` clones the official CompNet and CCNet repositories into `/content`.

## Running

```python
# in Colab, with the GPU runtime and Drive mounted
exec(open("/content/drive/MyDrive/palmfuse/boot.py").read())

run_seed(1)                 # trains and evaluates the methods in METHODS for seed 1 (11K, adaptive THU crop)
train_queue(seeds=(1,))     # THU fixed crop
train_queue_pt(seeds=(1,))  # ImageNet initialisation (Spatial, PalmFuse S+A)
train_queue_bl(seeds=(1,))  # official CompNet and CCNet with our training recipe

exec(open("scripts/final_eval.py").read())
fe = eval_5seeds(seeds=(1, 2, 3, 4, 5))
paired_tests(fe)
```

Training uses AdamW with a one-cycle schedule (peak 1e-3), batch size 64, weight decay 5e-4, mixed precision, 40 epochs on 11K Hands and 100 on THUPALMLAB. The checkpoint with the best 5-shot accuracy on the source validation split is kept.

Protocol: 20-way 1-/5-shot accuracy with cosine prototypes (500 episodes), and Rank-1 / EER with a 50 % gallery/probe split per identity (seed 0). In-domain results use the test split; cross-dataset results use all target palms with AdaBN. The main comparison uses five seeds (1–5); the ablations use seeds 1–3.

### LUTBIO

```bash
python scripts/lutbio_roi.py --src /path/to/LUTBIO --out /content/roi_lutbio
```
```python
LUT_DIR = Path("/content/roi_lutbio")
exec(open("scripts/lutbio_eval.py").read())
lut = eval_lutbio(seeds=(1, 2, 3, 4, 5))
```

The ROI rule and the LUTBIO protocol were fixed before any LUTBIO result was computed. LUTBIO has three images per identity in each part, so it is evaluated with 1-shot and 2-shot accuracy.

## Main result files

| File | Content |
|---|---|
| `results_main_5seeds.csv` | main comparison, 5 seeds (Table "main") |
| `results_stats_paired.csv` | paired t-tests over the 5 seeds |
| `results_MAIN_TABLE.csv` | main comparison, earlier 3-seed version with 1-shot and CompCode |
| `results_final_eval.csv`, `results_seeds.csv` | component study (seeds 1–3) |
| `results_pretrained.csv`, `results_fusion_imagenet.csv` | ImageNet initialisation vs fusion |
| `results_adabn_realistic.csv`, `results_tta*.csv`, `results_scorenorm.csv` | AdaBN and test-time variants |
| `results_thu_fixedroi.csv`, `results_fixedroi_final.csv`, `results_resolution_256.csv` | ROI and resolution studies |
| `results_official_baselines.csv`, `results_baselines.csv` | CompNet, CCNet, CompCode, ImageNet |
| `results_lutbio.csv`, `results_lutbio_stats.csv`, `results_lutbio_flip.csv` | LUTBIO |
| `results_generic_dinov2.csv` | DINOv2 vs ResNet-18 as the generic expert |
| `results_inference_time.csv` | inference time per image (T4) |

## Notes

* CompNet and CCNet use the official network definitions (https://github.com/xuliangcs/compnet, https://github.com/Zi-YuanYang/CCNet) trained with our recipe. They contain no batch-norm layers, so AdaBN does not apply to them.
* The CompCode baseline and the DINOv2 comparison were run in notebook cells that are not included here.

## Use of generative AI

A generative AI assistant (Claude, Anthropic) helped with writing and debugging the code. The authors ran all experiments and checked the code and the results.

## Citation

If you use this code, please cite the paper (details will be added after publication).

## Licence

MIT (see `LICENSE`). The databases keep their own licences.
