# Synthetic Data Generation

This folder covers generating synthetic 3D fluorescence microscopy training
data, applying PSF blur, and preparing labels. The prepared data can then be
used to train a multi-channel nnU-Net model (see `02_nnunet_training`).

## Contents of this folder

- `01_synthetic_cell_data_ellipsoids.py` — synthetic data generator: ellipsoid cells (*S. cerevisiae*-like)
- `02_synthetic_cell_data_rods_clustered.py` — synthetic data generator: rod-shaped cells (*S. pombe*-like), crowded clusters
- `03_synthetic_cell_data_rods_random.py` — synthetic data generator: rod-shaped cells (*S. pombe*-like), random placement
- `convolute_psf.py` — PSF convolution script
- `PSF_NA1-4.tif` — the PSF used for convolution

---

## Requirements

```bash
pip install numpy scipy tifffile
```

Everything else the scripts use (`os`, `time`, `concurrent.futures`) is part of
the Python standard library. `convolute_psf.py` additionally needs
`scipy.signal` (included with scipy).

---

## 1. Generate synthetic training data

Three generator scripts are included: one for *S. cerevisiae*-like cells
(ellipsoids) and two for *S. pombe*-like cells (rod shapes). All three write
into the same `imagesTr_raw` / `labelsTr` folder structure. Use whichever one
fits your data, or run more than one and combine their output into a single
dataset (see "Combining generators" below).

| Script | Cell shape | Placement |
|---|---|---|
| `01_synthetic_cell_data_ellipsoids.py` | Ellipsoid (*S. cerevisiae*) | One at a time, random position; discarded if it overlaps existing cells beyond a threshold |
| `02_synthetic_cell_data_rods_clustered.py` | Rod (*S. pombe*) | Crowded, roughly parallel clusters: cells are seeded around cluster centres, then a physics-like relaxation step pushes overlapping rods apart in 3D until they only touch |
| `03_synthetic_cell_data_rods_random.py` | Rod (*S. pombe*) | One at a time, random position and orientation; discarded if it overlaps existing cells beyond a threshold (same style as 01, but rods) |

Run whichever script(s) you want:

```bash
python 01_synthetic_cell_data_ellipsoids.py
python 02_synthetic_cell_data_rods_clustered.py
python 03_synthetic_cell_data_rods_random.py
```

By default (`main()` in each script), this sweeps a grid of parameters (cell
counts, intensity means, radii, and for 02 also cluster count/spread) and
generates one synthetic volume per combination using a process pool. Key
parameters live in each file's `generate_synthetic_fluorescence()` if you want
to customize a single run (volume size, cell radius distribution, vacuole
fraction, blur, clustering, division probability, etc.) — see the docstring at
the top of each file for details on how it differs from the others.

Each script creates two folders in `out_dir` (if they do not already exist):
`imagesTr_raw` and `labelsTr`. A total of 4 files is written for each image
case across these two folders:

| File | Location | Contents |
|---|---|---|
| `img_XXX_0000.tif` | `imagesTr_raw/` | Synthetic fluorescence volume (single channel, normalized to 16-bit) |
| `img_XXX.tif` | `labelsTr/` | Plain foreground/background mask |
| `img_XXX_seg1.tif` | `labelsTr/` | Not needed for downstream analysis but required for nnU-Net training |
| `img_XXX_seg2.tif` | `labelsTr/` | Union of shrunken per-cell "centre" masks. Used later for instance seeding |

These three label channels per case are what the custom
`MultiChannelLabelManager` (see `02_nnunet_training`) expects. They are treated
together as one multi-channel segmentation target, not as three separate
single-channel images.

### Combining generators

You can use one or several of the scripts together. Run them one after the
other (or at the same time) and the images and labels from all of them go into
the same `imagesTr_raw` and `labelsTr` folders, giving a single mixed training
set (e.g. some ellipsoid cells, some rods). nnU-Net only requires images and
labels to have matching filenames, so they can all be used in one training run.

> **Note:** if you run the *same* script twice, its output files will be
> overwritten. If you don't want that, change the `start_filenumber`
> parameter in `main()` at the bottom of the script before running again.
> Each run numbers its files from `start_filenumber` upward (one per parameter
> combination), so set it higher than the highest file number you already have.

Before this data is ready for nnU-Net, the images need PSF convolution (Step 2)
and the labels need binarizing (Step 3). This applies regardless of which
generator(s) produced them.

---

## 2. Convolve images with the PSF

Images from Step 1 are convolved with a PSF using `convolute_psf.py`. The PSF
file it uses (`PSF_NA1-4.tif`) is included in this folder.

> This PSF was generated in Fiji with the
> [PSF Generator plugin](http://bigwww.epfl.ch/algorithms/psfgenerator/), based
> on the Born and Wolf 3D optical diffraction model, with a numerical aperture
> of 1.4, an emission wavelength of 520 nm, a refractive index of 1.5, and
> voxel dimensions of 250 x 108 x 108 nm. The resulting kernel was generated at
> a size of 16 x 64 x 64 voxels (z, y, x) and normalized so that its sum is
> equal to 1.
>
> If you modified the scripts so that the synthetic images have different voxel
> dimensions, or your microscope has different parameters, you can generate your
> own PSF with the same Fiji plugin.

Run:

```bash
python convolute_psf.py \
  --input-dir /path/to/synthetic_output/imagesTr_raw \
  --output-dir /path/to/synthetic_output/imagesTr \
  --psf /path/to/PSF_NA1-4.tif
```

- `--input-dir`: folder with the images from Step 1 (default: `imagesTr_raw`)
- `--output-dir`: folder for the convolved images, created if it doesn't exist (default: `imagesTr`)
- `--psf`: path to the PSF `.tif` file (default: `PSF_NA1-4.tif` in the same folder as the script)

This convolves every `.tif`/`.tiff` file in the input folder with the
normalized PSF (FFT convolution, same-size output) and writes the result to the
output folder under the same filename.

## 3. Binarize the label files

The synthetic data generation scripts write label masks scaled to 16-bit, not
the plain `0`/`1` integer values nnU-Net expects. Convert every file in
`labelsTr` before using it. You can copy and paste this whole block directly
into a terminal (with an environment that has `numpy` and `tifffile`
installed); just change the first line to your `labelsTr` path:

```bash
LABELS_DIR=/path/to/synthetic_output/labelsTr
python - "$LABELS_DIR" <<'EOF'
import os, sys
import numpy as np
import tifffile

labels_dir = sys.argv[1]
for fname in sorted(os.listdir(labels_dir)):
    if fname.lower().endswith((".tif", ".tiff")):
        path = os.path.join(labels_dir, fname)
        arr = tifffile.imread(path)
        tifffile.imwrite(path, (arr > 0).astype(np.uint8))
print("Binarized all label files in", labels_dir)
EOF
```

Run this once over `labelsTr` from Step 1's output. The files are overwritten
in place. It applies to all three
label files per case (`img_XXX.tif`, `_seg1`, `_seg2`).

The PSF-convolved images (`imagesTr`) and the binarized labels (`labelsTr`) are
now ready for nnU-Net training — see `02_nnunet_training`.
