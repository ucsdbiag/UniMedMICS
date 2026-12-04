<div align="center">

# UniMedMICS: Generalizing Training-free <u>Uni</u>versal <u>M</u>ultimodal <u>I</u>n-<u>C</u>ontext 3D <u>Med</u>ical Image <u>S</u>egmentation

### **WACV 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2612.01001-b31b1b.svg)](https://arxiv.org/abs/2612.01001)

[Soumitri Chattopadhyay](https://soumitri2001.github.io) · [Yinzhu Jin](https://yinzhu-jin.github.io/) · [Basar Demir](https://basardemir.com) · [Marc Niethammer](https://scholar.google.com/citations?hl=en&user=KqtBi6MAAAAJ&view_op=list_works&sortby=pubdate)

[UCSD Biomedical Image Analysis Group](https://cseweb.ucsd.edu/~mniethammer/)

</div>

<p align="center">
  <img src="assets/teaser.png" width="80%" alt="UniMedMICS overview">
</p>

## Framework

<p align="center">
  <img src="assets/unimedmics.png" width="80%" alt="Method">
</p>

## Usage

### Setup
```bash
pip install -r requirements.txt
```

**Note:** Before running the pipeline, configure your local codebase, checkpoint, and dataset paths in `src/setup_paths.py`, `configs/model_configs.yaml`, and `src/dataset_info.json` (and place the QC checkpoints under `ckpt/qc_regressor/`).

**Pretrained model checkpoints used in UniMedMICS:**
- BiomedParse V2: [GitHub](https://github.com/microsoft/BiomedParse) · [Hugging Face (`biomedparse_v2.ckpt`)](https://huggingface.co/microsoft/BiomedParse)
- Weak-ICL: [GitHub & checkpoints (`weak_ICL_bbox.ckpt`)](https://github.com/jiesihu/Weak-ICL)
- uniGradICON / multiGradICON: [GitHub](https://github.com/uncbiag/uniGradICON)
- Anatomix: [GitHub](https://github.com/neel-dey/anatomix) · [Hugging Face (`anatomix.pth`)](https://huggingface.co/neeldey/anatomix)
- nnInteractive: [GitHub](https://github.com/MIC-DKFZ/nnInteractive) · [Hugging Face (`nnInteractive_v1.0`)](https://huggingface.co/MIC-DKFZ/nnInteractive)
- MedSegQC: [GitHub & checkpoints](https://github.com/ucsdbiag/MedSegQC)

**Datasets:** Each dataset directory configured in `src/dataset_info.json` expects 3D `.npz` volumes (`imgs`, `gts`, `spacing`), following the [CVPR 2025 MedSegFM Challenge (`CVPR-BiomedSegFM`)](https://huggingface.co/datasets/junma/CVPR-BiomedSegFM) format.

### Intra-dataset segmentation

```bash
python src/chained_pipeline_one_dataset.py \
  --dataset MSD_Spleen \
  --classes 1 \
  --num_support 1 \
  --samplings_per_query 5 \
  --registration_network unigradicon
```

### Cross-dataset / cross-modal segmentation

```bash
python src/chained_pipeline_cross_dataset.py \
  --query_dataset CHAOS_T2 \
  --support_dataset BTCV \
  --setup crossmodal \
  --num_support 1 \
  --samplings_per_query 5 \
  --registration_network multigradicon
```

Key optional flags (supported by both scripts):
- `--branches {registration,icl,text,feat_sim}` — subset of proposal branches to enable (default: all).
- `--prompt_mode` / `--prompt_source {per_source,fused}` — prompt generation and `nnInteractive` prompting mode.
- `--fusion_mode {mean,confidence_weighted}` — branch probability fusion strategy.
- `--qc_threshold 0.5` / `--disable_qc` — QC-based branch gating threshold or toggle.
- `--eval_output_dir` — directory where evaluation `.json`, `_qc_selected.json`, and `.csv` reports are saved.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{chattopadhyay2027unimedmics,
  title     = {UniMedMICS: Generalizing Training-free Universal Multimodal In-Context 3D Medical Image Segmentation},
  author    = {Chattopadhyay, Soumitri and Jin, Yinzhu and Demir, Basar and Niethammer, Marc},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
