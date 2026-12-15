# Installing nnU-Net and Training a Multi-Channel Model

This folder covers installing nnU-Net (v2), preparing your data, and training a
multi-channel segmentation model with the custom nnU-Net package provided in
this repo.

> Replace every `DatasetXXX_YourDatasetName` / `XXX` placeholder below with
> your actual nnU-Net dataset ID and name (e.g. `Dataset020_YourDatasetName`).

## Contents of this folder

- `make_spacing_jsons_nnunet_dataset.py` — spacing JSON sidecar generator
- `generate_dataset_json_multichannel.py` — `dataset.json` generator

The custom nnU-Net package folder (multi-channel preprocessor, label manager,
trainer) is in [`shared/nnunetv2`](../shared/nnunetv2).

---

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

## 3. Get your data ready

In your `nnUNet_raw` folder, create a dataset folder named
`DatasetXXX_YourDatasetName`, where `XXX` is a number of your choice
(e.g. `020`), with two subfolders:

```bash
mkdir -p $nnUNet_raw/DatasetXXX_YourDatasetName/imagesTr
mkdir -p $nnUNet_raw/DatasetXXX_YourDatasetName/labelsTr
```

- **If you used our synthetic data generation** (see
  [`01_synthetic_data_generation`](../01_synthetic_data_generation/README.md)):
  copy the contents of the PSF-convolved `imagesTr` folder and the binarized
  `labelsTr` folder into the matching subfolders of your dataset folder:

  ```bash
  cp /path/to/synthetic_output/imagesTr/* $nnUNet_raw/DatasetXXX_YourDatasetName/imagesTr/
  cp /path/to/synthetic_output/labelsTr/* $nnUNet_raw/DatasetXXX_YourDatasetName/labelsTr/
  ```

- **If you have your own data:** copy your images into `imagesTr` and your
  labels into `labelsTr`.

Each image needs **3 corresponding label files**, and image filenames must end
in `_0000`. The folder should look like this:

```
nnUNet_raw/
└── DatasetXXX_YourDatasetName/
    ├── imagesTr/
    │   ├── img_000_0000.tif
    │   ├── img_001_0000.tif
    │   └── ...
    └── labelsTr/
        ├── img_000.tif          <- cell mask
        ├── img_000_seg1.tif     <- not used, but must be present
        ├── img_000_seg2.tif     <- cell centres
        ├── img_001.tif
        ├── img_001_seg1.tif
        ├── img_001_seg2.tif
        └── ...
```

- `img_XXX.tif` — plain foreground/background cell mask.
- `img_XXX_seg1.tif` — not needed downstream, but nnU-Net is set up to expect
  3 label channels per case, so it must be present.
- `img_XXX_seg2.tif` — cell centres. Once the model is trained, its predicted
  mask and predicted centres can be combined to get instance segmentation.

These three label channels per case are treated together as one multi-channel
segmentation target, not as three separate single-channel problems. Label
values must be `0`/`1` (binarized).

## 4. Generate the spacing JSONs

Each image and label file needs a spacing JSON sidecar with the same case ID,
e.g. `img_000.json` for both `img_000_0000.tif` (imagesTr) and `img_000.tif`
(labelsTr), with the spacing in **z, y, x** order:

```json
{
  "spacing": [0.25, 0.108, 0.108]
}
```

Use `make_spacing_jsons_nnunet_dataset.py` (included in this folder) to
generate these for the whole dataset in one go. Point `--base-dir` at the
**dataset root** (the folder containing `imagesTr/` and `labelsTr/`), not at
`imagesTr` itself; the script handles both subfolders internally:

```bash
python make_spacing_jsons_nnunet_dataset.py \
  --base-dir $nnUNet_raw/DatasetXXX_YourDatasetName \
  --spacing 0.25 0.108 0.108
```

Adjust the spacing values to match your imaging system's actual voxel size
(z y x). The script uses `labelsTr` filenames as the source of truth for case
IDs, so it correctly handles image filenames that happen to end in a 4-digit
sequence that isn't actually the nnU-Net channel suffix (e.g.
`v14img_0000.tif`). It'll print a warning if a case looks ambiguous, so skim
the output for `⚠️` lines and double check any it flags. Files that already
have a spacing JSON are skipped, so it's safe to re-run.

## 5. Generate `dataset.json`

Use `generate_dataset_json_multichannel.py` (included in this folder). It's
config-driven rather than argparse-driven: open it and edit the block near the
top before running:

```python
DATASET_ROOT  = "/path/to/nnUNet_raw/DatasetXXX_YourDatasetName"
DATASET_NAME  = "DatasetXXX_YourDatasetName"
DESCRIPTION   = "Describe this dataset/run here"
CONVERTED_BY  = "Your name"
```

Then run it:

```bash
python generate_dataset_json_multichannel.py
```

For each case in `imagesTr`, it checks that all three label files exist
(`{case}.tif`, `{case}_seg1.tif`, `{case}_seg2.tif`) and skips (with a warning)
any case that's missing one. The resulting `dataset.json` includes
`"num_label_channels": 3`. That's the field the custom `MultiChannelLabelManager`
reads to know it should also pick up the `_seg1`/`_seg2` sibling files for each
case, even though only the base label path is listed under `"training"`.

## 6. Preprocess

**a. Run initial planning + preprocessing:**

```bash
nnUNetv2_plan_and_preprocess -d XXX --verify_dataset_integrity
```

This creates `nnUNetPlans.json` under
`$nnUNet_preprocessed/DatasetXXX_YourDatasetName/`.

**b. Patch `nnUNetPlans.json` for the multi-channel setup:**

```bash
# Change preprocessor_name
sed -i 's/"preprocessor_name": "DefaultPreprocessor"/"preprocessor_name": "MultiChannelPreprocessor"/' \
  $nnUNet_preprocessed/DatasetXXX_YourDatasetName/nnUNetPlans.json

# Change label_manager
sed -i 's/"label_manager": "LabelManager"/"label_manager": "MultiChannelLabelManager"/' \
  $nnUNet_preprocessed/DatasetXXX_YourDatasetName/nnUNetPlans.json
```

**c. Re-run just preprocessing (not planning):**

Delete the old preprocessed data for the config you're using, then
re-preprocess with the patched plans:

```bash
rm -rf $nnUNet_preprocessed/DatasetXXX_YourDatasetName/nnUNetPlans_3d_fullres
nnUNetv2_preprocess -d XXX -c 3d_fullres -np 80
```

`-np` is the number of parallel processes. Adjust it to your CPU core count.

## 7. Train

```bash
nnUNetv2_train XXX 3d_fullres 0 -tr nnUNetTrainerMultiChannelSeg
```

`0` is the fold. Repeat for other folds (`1`–`4`) if you're doing full
cross-validation. Training checkpoints and logs land under
`$nnUNet_results/DatasetXXX_YourDatasetName/`.

Once training is done, see
[`03_nnunet_setup_inference`](../03_nnunet_setup_inference/README.md) to run
inference with your model.

---

## Notes

- Step 6 must happen in order: plan-and-preprocess first (so `nnUNetPlans.json`
  and the dataset fingerprint exist), *then* patch the plans file, *then*
  re-preprocess only the `3d_fullres` configuration. Do not delete the
  fingerprint or re-run `nnUNetv2_plan_and_preprocess`, or you'll overwrite
  your edits.
