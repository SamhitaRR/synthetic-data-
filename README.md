# Synthetic Data–Based Cell Segmentation Pipeline

This repo covers the full pipeline for:

- generating synthetic training data,
- training a multi-channel nnU-Net segmentation model,
- running inference with a multi-channel nnU-Net segmentation model,
- converting its output into instance segmentation masks, and
- manually correcting/annotating cells with a napari plugin.

## Contents

| Folder | Process |
|---|---|
| [`01_synthetic_data_generation`](./01_synthetic_data_generation/README.md) | Generate synthetic 3D fluorescence training data, apply PSF blur, and prepare labels |
| [`02_nnunet_training`](./02_nnunet_training/README.md) | Train a multi-channel nnU-Net model |
| [`03_nnunet_setup_inference`](./03_nnunet_setup_inference/README.md) | Install nnU-Net, install a pretrained model (or use your own), and run inference on new images |
| [`04_instance_segmentation`](./04_instance_segmentation/README.md) | Convert nnU-Net's mask + centre outputs into per-cell instance segmentation masks |
| [`05_napari_ovoid_fitter`](./05_napari_ovoid_fitter/README.md) | A napari widget for manually segmenting cells by fitting 3D ovoids to clicked boundary points |

## Shared files

The [`shared/`](./shared) folder contains files used by more than one process:

- `shared/nnunetv2/` — the custom nnU-Net package folder, used by both step 02
  (training) and step 03 (inference).

## Suggested order

1. **Generate synthetic data** with `01_synthetic_data_generation`, if you want
   to use our script(s) to generate training data and train your own model from
   scratch.
   - Skip to **02** if you already have training data and just want to train a
     model on it.
   - Skip to **03** if you just want to use the pretrained models provided to run
     inference on your own images — no data generation or training required.
2. **Train a model** with `02_nnunet_training` to train a multi-channel nnU-Net
   model. Skip to **03** if you want to use the pretrained models provided.
3. **Run inference** with `03_nnunet_setup_inference` on your own images, using
   either your own model (from steps 1–2) or one of the pretrained models provided.
4. **Get instance segmentation** with `04_instance_segmentation`, from the
   outputs of step 3.
5. **Segment or correct manually** with `05_napari_ovoid_fitter`. This can be
   used independently, at any point.
