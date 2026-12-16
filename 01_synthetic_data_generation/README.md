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

By default, each script sweeps a grid of parameter values (set in `main()`)
and generates one synthetic volume for every combination, running several
volumes in parallel. The next three sections cover what to check before
running, what runs by default, and where to change things.

### Before you run: number of CPU cores

Volumes are generated in parallel, and the number of parallel processes is set
near the bottom of `main()` in each script:

```python
n_workers = 4
```

**By default each script uses 4 cores** (4 volumes are generated at the same
time). Each process builds several full-size 3D volumes in memory
(512 x 512 x ~125-150 voxels), so plan on a few GB of RAM per worker (more for
the rod scripts, 02 especially, when cells are long). Too many workers for
your machine can make it very slow or run it out of memory and crash it.

- **Fewer than 4 cores or less than ~16 GB RAM:** lower `n_workers` (e.g. `2`, or `1` to run one volume at a time).
- **Many cores and plenty of RAM:** you can raise it to generate faster. As a rule of thumb, keep `n_workers` below your core count and `n_workers` x ~3 GB below your free RAM.

### What runs by default

If you run a script as is, it generates one volume for every combination of
the values below (all listed in `main()`). Files are numbered from `start_filenumber`
upward, in the order the combinations are looped over.

| Script | Values swept (lists in `main()`) | Volumes | File numbers |
|---|---|---|---|
| `01_synthetic_cell_data_ellipsoids.py` | `n_cells_values` = 16 to 38 in steps of 2 (12 values); `mean_across_values` = 300 to 625 in steps of 25 (14 values); `long_radius_mean_values` = 30, 40, 50 | 12 x 14 x 3 = **504** | `img_000` to `img_503` |
| `02_synthetic_cell_data_rods_clustered.py` | `n_cells_values` = 30, 40, 50; `mean_across_values` = 160, 170, 180, 190, 200; `long_radius_mean_values` = 50, 60, 70, 80; `n_clusters_values` = 8, 9, 10; `cluster_spread_xy_values` = 30, 40 | 3 x 5 x 4 x 3 x 2 = **360** | `img_pombe_clustered_000` to `img_pombe_clustered_359` |
| `03_synthetic_cell_data_rods_random.py` | `n_cells_values` = 30, 40, 50; `mean_across_values` = 160, 170, 180, 190, 200, 210, 220; `long_radius_mean_values` = 50, 60, 70, 80 | 3 x 7 x 4 = **84** | `img_pombe_random_360` to `img_pombe_random_443` |

The three scripts use different file name prefixes (`img_`,
`img_pombe_clustered_`, `img_pombe_random_`), so running different scripts into
the same folders never overwrites anything.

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
> (Different scripts use different file name prefixes, so they don't overwrite
> each other.)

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
