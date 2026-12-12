# MCG-GAT

![Overview of the MCG-GAT architecture](assets/main_figure.png)

**AAAI 2027 Open-Source Implementation**  
**Modeling Heterogeneous Pathological Relations for Fine-Grained Multimodal Alzheimer's Disease Prediction**

MCG-GAT is a multimodal graph learning framework for Alzheimer's disease prediction using paired structural MRI and FDG-PET volumes. It models hemispheric correspondence, cross-modal anatomical relationships, healthy-reference-guided deviations, and patch-wise inter-subject relationships. A sample-adaptive router aggregates representations from three hierarchical graph layers.

This repository provides a minimal implementation for two binary classification tasks. The manuscript uses **NC** (normal control); the equivalent class is named **CN** (cognitively normal) in command-line identifiers and dataset/cache filenames.

- **AD vs. NC** (`--task AD_vs_CN`): Alzheimer's disease versus cognitively normal control.
- **pMCI vs. sMCI**: progressive mild cognitive impairment versus stable mild cognitive impairment.

## Method Overview

The implementation includes:

- Independent MRI and PET patch encoders with 128-dimensional embeddings.
- Non-overlapping `25 × 25 × 25` voxel patches by default; `13` and `17` are also supported for the patch-size analysis.
- 80 patches per modality and 160 graph nodes after modality concatenation in the default configuration.
- Hemispheric Correspondence Relation (HCR).
- Cross-Modal Anatomical Relation (CMAR).
- Inter-subject Contrast Relation (ISCR) with a healthy reference anchor.
- L2 healthy-reference deviation encoding.
- Three hierarchical graph layers with residual connections.
- Global average and global max pooling at each layer.
- Sample-adaptive routing across layer-wise representations.
- Two-stage training with class-weighted cross-entropy: Stage 1 jointly trains both encoders and a temporary linear probe; Stage 2 discards the probe and trains the full MCG-GAT. With `--unfreeze_encoder`, Stage 2 fine-tunes the encoders at `1e-4` and the remaining parameters at `1e-3`.

## Repository Structure

```text
.
├── README.md
├── assets/
│   ├── main_figure.png          # Architecture overview displayed above
│   └── main_figure.pdf          # Vector source of the architecture figure
├── train.py                     # Two-task training, cross-validation, and evaluation
├── dataloader.py                # Raw data loading, preprocessing cache, and augmentation
├── configp.py                   # General dataset argument definitions
└── Net/
    ├── Backbone_MCG_GAT.py      # Patch preprocessing and modality-specific encoders
    ├── MCG_GAT.py               # Graph layers, healthy deviation, and routing
    └── MCG_Relationship.py      # HCR, CMAR, and ISCR implementations
```

## Environment

The reference environment uses:

- Python 3.12
- PyTorch 2.7.1
- NumPy
- scikit-learn
- NiBabel

Install the Python dependencies:

```bash
pip install numpy scikit-learn nibabel
```

Install a PyTorch build appropriate for your CUDA environment by following the instructions at [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/).

The training script uses CUDA BF16 autocast. A CUDA-capable GPU with BF16 support is recommended.

## Data Preparation

### Raw Data Layout

Place paired MRI and PET volumes under the following default relative directories:

```text
dataset/
├── mribrfiv/
│   ├── AD/
│   ├── CN/
│   ├── pMCI/
│   └── sMCI/
├── petmkfiv/
│   ├── AD/
│   ├── CN/
│   ├── pMCI/
│   └── sMCI/
└── preprocessed_data/
```

Each MRI volume must have a corresponding PET volume with the **same file name** in the matching class directory. NIfTI files are loaded through NiBabel.

The input volumes are expected to have already undergone the required spatial preprocessing and have a shape of `105 × 125 × 105` voxels. During cache generation, each volume is divided by its maximum intensity and expanded to include a channel dimension. Before encoding, the model center-crops each axis to the largest size divisible by the requested patch size, with an even number of patch rows on the hemispheric axis. The three reported settings produce:

| Patch size | Center-cropped volume | Patch grid | Patches per modality |
|---|---|---|---:|
| `13 × 13 × 13` | `104 × 117 × 104` | `8 × 9 × 8` | 576 |
| `17 × 17 × 17` | `102 × 119 × 102` | `6 × 7 × 6` | 252 |
| `25 × 25 × 25` (default) | `100 × 125 × 100` | `4 × 5 × 4` | 80 |

### Preprocessing Cache

The loader stores each class in three cache files:

```text
preprocessed_<CLASS>_mri.npy
preprocessed_<CLASS>_pet.npy
preprocessed_<CLASS>_paths.json
```

If class-specific cache files are absent, they are generated automatically from the raw volumes.

**Important for pMCI vs. sMCI:** this task uses all CN samples to construct a fixed healthy reference. The CN cache files must therefore exist before starting the MCI task. Running the AD vs. NC (`AD_vs_CN`) task first will generate them, or they can be prepared in advance using the same cache format.

### Custom Data Locations

The default paths are relative and contain no machine-specific locations. Override them when necessary:

```bash
python train.py \
  --mri_path ./dataset/mribrfiv/ \
  --pet_path ./dataset/petmkfiv/ \
  --preprocessed_dir ./dataset/preprocessed_data/ \
  ...
```

## Evaluation Protocol

For each task independently:

1. The dataset is split by subject into **80% outer training data** and **20% independent test data**, using stratified sampling with seed 42.
2. **Five-fold stratified cross-validation** is performed only within the outer training data.
3. Each fold runs the complete two-stage training procedure.
4. Within each fold, the best single checkpoint and the average of the Top-3 checkpoints are compared by validation AUC.
5. The final fold is selected using the highest selected validation AUC.
6. The independent test set is never used for training, fold selection, or hyperparameter selection.

All folds use the same training configuration; no additional hyperparameter grid search is performed. The summary reports cross-validation statistics and the test metrics of the selected fold.

## Training

Run the commands from the repository root.

### 1. AD vs. NC (`AD_vs_CN`)

```bash
python train.py \
  --task AD_vs_CN \
  --seed 42 \
  --n_folds 5 \
  --run_root runs \
  --unfreeze_encoder \
  --augment \
  --patch_size 25,25,25 \
  --max_seconds 3000
```

### 2. pMCI vs. sMCI

```bash
python train.py \
  --task pMCI_vs_sMCI \
  --seed 42 \
  --n_folds 5 \
  --run_root runs \
  --unfreeze_encoder \
  --patch_size 25,25,25 \
  --max_seconds 3000
```

Data augmentation is enabled only for AD vs. NC (`AD_vs_CN`). The MCI task uses a fixed healthy reference and an effective healthy-consistency loss weight of zero.

## Main Configuration

| Parameter | Default | Description |
|---|---:|---|
| `--task` | `AD_vs_CN` | Classification task |
| `--pre_epochs` | `30` | Stage-1 epochs per fold |
| `--epochs` | `30` | Stage-2 epochs per fold |
| `--batch_size` | `8` | Batch size |
| Optimizer | AdamW | Optimizer fixed in the training script |
| `--lr` | `1e-3` | Main learning rate |
| `--lmbda` | `1.0` | Healthy-consistency weight for AD vs. NC; forced to `0.0` for pMCI vs. sMCI |
| `--encoder_lr` | `1e-4` | Encoder learning rate when unfrozen in Stage 2 |
| `--weight_decay` | `0.0` | AdamW weight decay |
| `--warmup` | `5` | Linear warm-up epochs before cosine annealing |
| `--topk` | `3` | Number of checkpoints used for weight averaging |
| `--patch_size` | `25,25,25` | Non-overlapping 3D patch size |
| `--n_folds` | `5` | Cross-validation folds within the outer training set |
| `--seed` | `42` | Random seed |
| `--router_mode` | `original` | Softmax routing; `gate` is also available |
| `--router_norm` | `0` | Disable layer-wise deviation normalization |
| `--run_root` | `runs` | Output directory |
| `--max_seconds` | `270` | Time limit before checkpoint-based interruption |

The Stage-2 gradient clipping norm is `1.0`. Cross-entropy weights are computed from the class frequencies of each fold's training subset.

## Outputs and Resuming

A typical output directory has the following structure:

```text
runs/
├── fold_1/
│   ├── AD_vs_CN/
│   │   ├── ckpt_stage1.pt
│   │   ├── ckpt_stage2.pt
│   │   └── metrics.json
│   └── pMCI_vs_sMCI/
│       └── ...
├── fold_2/
│   └── ...
├── fold_3/
├── fold_4/
├── fold_5/
├── AD_vs_CN/
│   └── metrics.json
└── pMCI_vs_sMCI/
    └── metrics.json
```

Each fold's `metrics.json` contains the selected checkpoint type, validation metrics, and independent test metrics. The task-level summary contains:

- Mean, sample standard deviation, and per-fold values of validation ACC, SEN, SPE, and AUC.
- Selected fold and checkpoint type.
- Selected fold's validation and test metrics.
- Detailed results for all five folds.

Checkpoints are saved after every epoch. To resume an unfinished run, execute the same command again. Completed folds with an existing `metrics.json` are skipped automatically. If a run reaches `--max_seconds`, it stops after saving the latest completed epoch and can be resumed in the same way.

## Task-Specific Behavior

- **AD vs. NC (`AD_vs_CN`)**
  - Label 1: AD; label 0: CN.
  - The healthy prototype is rebuilt every epoch using CN samples from the current fold's training subset.
  - Training augmentation includes shared spatial translation, intensity scaling, and Gaussian noise.
  - The effective healthy-consistency loss weight is `1.0` by default.

- **pMCI vs. sMCI**
  - Label 1: pMCI; label 0: sMCI.
  - The healthy prototype is built once from all available CN samples and remains fixed.
  - Data augmentation is disabled in the provided training command.
  - The effective healthy-consistency loss weight is `0.0`.

## Reproducibility Notes

The outer split and cross-validation folds use seed 42. The implementation enables `torch.backends.cudnn.benchmark` for runtime performance, so exact numerical results may vary across hardware, CUDA versions, and repeated runs.

## Citation

If you find this code useful, please cite the associated AAAI 2027 paper. Complete citation information will be added when the publication details are finalized.

## License

This project is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).

See the [LICENSE](LICENSE) file for details.
