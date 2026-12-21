# nnU-Net Setup and Inference Guide

This guide walks through installing nnU-Net (v2), installing a pretrained
model, preparing images, and running inference.

Steps 1 and 2 are the same as in
[`02_nnunet_training`](../02_nnunet_training/README.md). If you have already
done them there, skip ahead.

## 1. Install nnU-Net

For full step-by-step detail beyond what's summarized here, see the
[official nnU-Net installation guide](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/getting-started/installation-and-setup.md).

> **Already have nnU-Net installed?** Skip to Step 2.

**Make a conda environment (Python 3.10+):**

```bash
conda create --name nnunet python=3.11
conda activate nnunet
```

**Install PyTorch for your hardware:**
Follow the selector at https://pytorch.org/get-started/locally/ and run the
command it gives you.

**Install nnU-Net v2:**

```bash
pip install nnunetv2
```

**Create the three storage locations:**

```bash
mkdir -p nnunet_data/nnUNet_raw
mkdir -p nnunet_data/nnUNet_preprocessed
mkdir -p nnunet_data/nnUNet_results
```

**Set the environment variables** (add these to `~/.bashrc` so they persist
across sessions, then `source ~/.bashrc`):

```bash
export nnUNet_raw="$(pwd)/nnunet_data/nnUNet_raw"
export nnUNet_preprocessed="$(pwd)/nnunet_data/nnUNet_preprocessed"
export nnUNet_results="$(pwd)/nnunet_data/nnUNet_results"
```

**Verify they're set correctly:**

```bash
echo $nnUNet_raw
echo $nnUNet_preprocessed
echo $nnUNet_results
```

Each command should print the path you set above.

## 2. Swap in the custom `nnunetv2` package folder

This step is specific to this workflow and is not covered by the official
nnU-Net guide.

> **Already have the custom `nnunetv2` folder swapped in?** Skip to Step 3.

Locate where nnU-Net was installed:

```bash
python -c "import nnunetv2, os; print(os.path.dirname(nnunetv2.__file__))"
```

Navigate to that location, rename the existing folder so you don't lose it,
then copy in the custom one provided in this repo
([`shared/nnunetv2`](../shared/nnunetv2)):

```bash
mv nnunetv2 nnunetv2_original
```

Then copy the custom `nnunetv2` folder into the same location (this is what
adds `MultiChannelPreprocessor`, `MultiChannelLabelManager`, and
`nnUNetTrainerMultiChannelSeg`).

---

## 3. Install a Pretrained Model

Two pretrained models are provided. **Either one can be used** — install whichever you need, or both (they install side by side because they have different dataset IDs).

Model `069` was trained on synthetic *S. cerevisiae* images, while model `076` was trained on this data plus synthetic *S. pombe* images.

| Model | Download | Dataset folder created | Dataset ID | Checkpoint |
|-------|----------|------------------------|------------|------------|
| `model_069` | [Download model_069.zip](https://github.com/SamhitaRR/synthetic-data-/releases/download/model_069/model_069.zip) | `Dataset069_Bigcells` | `069` | `checkpoint_epoch_1200.pth` |
| `model_076` | [Download model_076.zip](https://github.com/SamhitaRR/synthetic-data-/releases/download/Model_076/model_076.zip) | `Dataset076_yeastv2` | `076` | `checkpoint_epoch_300.pth` |

Install the one(s) you want:

```bash
nnUNetv2_install_pretrained_model_from_zip /path/of/model_069.zip
nnUNetv2_install_pretrained_model_from_zip /path/of/model_076.zip
```

After installation, you should see the corresponding dataset folder(s) (`Dataset069_Bigcells` and/or `Dataset076_yeastv2`) inside your `nnUNet_results` directory.

> **Already have a `Dataset069` or `Dataset076` folder in your results directory?** Rename it to something else before installing the new one to avoid it being overwritten.

## 4. Prepare Images for Inference

- Images must be in **TIFF** format with a single input channel.
- Each image filename must end in `_0000.tif`.
- Each image needs a corresponding spacing JSON file with the **same name as the image, minus the `_0000` suffix**.

### Option A: Create the spacing JSON manually (single image)

```json
{
  "spacing": [
    0.25,
    0.108,
    0.108
  ]
}
```

Copy this into a text editor and save it as a `.json` file with the appropriate name (matching your image name, minus the `_0000` suffix). Replace the spacing values with your own image's **z, y, and x** spacing, in that order.

### Option B: Generate spacing JSONs in bulk

Use the provided `make_spacing_jsons_single_folder.py` script:

```bash
python make_spacing_jsons_single_folder.py --base-dir /home/Samhita/images/ --spacing 0.25 0.108 0.108
```

- `--base-dir`: path to the folder containing your images
- `--spacing`: spacing values in **z y x** order

## 5. Run Inference

Run inference with whichever model you installed. Only the dataset ID (`-d`) and checkpoint (`-chk`) change between the two.

**Using `model_069`:**

```bash
python -m nnunetv2.inference.multi_channel_predictor \
  -i /path/of/input/images/ \
  -o /path/of/output/ \
  -d 069 \
  -c 3d_fullres \
  -f 0 \
  -tr nnUNetTrainerMultiChannelSeg \
  -chk checkpoint_epoch_1200.pth
```

**Using `model_076`:**

```bash
python -m nnunetv2.inference.multi_channel_predictor \
  -i /path/of/input/images/ \
  -o /path/of/output/ \
  -d 076 \
  -c 3d_fullres \
  -f 0 \
  -tr nnUNetTrainerMultiChannelSeg \
  -chk checkpoint_epoch_300.pth
```

**Flags:**
| Flag | Description |
|------|-------------|
| `-i` | Path to input images |
| `-o` | Path to output directory |
| `-d` | Dataset ID (`069` for model_069, `076` for model_076) |
| `-c` | Configuration (3d_fullres) |
| `-f` | Fold number (0) |
| `-tr` | Trainer class (nnUNetTrainerMultiChannelSeg) |
| `-chk` | Checkpoint file to use (`checkpoint_epoch_1200.pth` for model_069, `checkpoint_epoch_300.pth` for model_076) |

## 6. Understanding the Output

For each input image, inference produces **three output images**:

| Output | Contents | Notes |
|--------|----------|-------|
| `_seg0` | Predicted cell masks | Keep |
| `_seg1` | — | Can be deleted/ignored |
| `_seg2` | Predicted cell centres | Keep |

`_seg0` (masks) and `_seg2` (centres) can be combined to achieve **instance
segmentation** — see [`04_instance_segmentation`](../04_instance_segmentation/README.md)
for how to do that with the provided `watershed_instances.py` script.
