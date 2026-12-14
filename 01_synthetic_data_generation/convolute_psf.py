"""
Convolve 3D TIFF images with a point-spread function (PSF).

Every .tif/.tiff file in the input folder is convolved with the normalized PSF
(FFT convolution, same-size output) and written to the output folder under the
same filename.

Usage:
    python convolute_psf.py \
        --input-dir  /path/to/synthetic_output/imagesTr_raw \
        --output-dir /path/to/synthetic_output/imagesTr \
        --psf        /path/to/PSF_NA1-4.tif

All three arguments are optional. Defaults:
    --input-dir   imagesTr_raw
    --output-dir  imagesTr
    --psf         PSF_NA1-4.tif (in the same folder as this script)
"""

import argparse
import os
import sys

import numpy as np
from scipy.signal import fftconvolve
from tifffile import imread, imwrite

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convolve every .tif/.tiff image in a folder with a PSF."
    )
    parser.add_argument(
        "--input-dir", default="imagesTr_raw",
        help="Folder containing the images to convolve (default: imagesTr_raw)",
    )
    parser.add_argument(
        "--output-dir", default="imagesTr",
        help="Folder to write the convolved images to; created if it does "
             "not exist (default: imagesTr)",
    )
    parser.add_argument(
        "--psf", default=os.path.join(SCRIPT_DIR, "PSF_NA1-4.tif"),
        help="Path to the PSF TIFF (default: PSF_NA1-4.tif next to this script)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.isdir(args.input_dir):
        sys.exit(f"Input folder not found: {args.input_dir}")
    if not os.path.isfile(args.psf):
        sys.exit(f"PSF file not found: {args.psf}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load PSF and normalize so its sum is 1
    psf = imread(args.psf).astype(np.float32)
    psf /= psf.sum()

    filenames = sorted(
        f for f in os.listdir(args.input_dir)
        if f.lower().endswith((".tif", ".tiff"))
    )
    if not filenames:
        sys.exit(f"No .tif/.tiff files found in {args.input_dir}")

    for i, filename in enumerate(filenames, start=1):
        image = imread(os.path.join(args.input_dir, filename)).astype(np.float32)

        # Convolve with PSF
        simulated = fftconvolve(image, psf, mode="same")

        imwrite(os.path.join(args.output_dir, filename), simulated)
        print(f"[{i}/{len(filenames)}] {filename}")

    print("Convolution completed for all images!")


if __name__ == "__main__":
    main()
