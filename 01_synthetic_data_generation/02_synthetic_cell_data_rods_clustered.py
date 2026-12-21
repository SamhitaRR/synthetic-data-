"""
Synthetic 3D fluorescence microscopy data generator - "dimmer vacuoles"
variant.

Same as synthetic_cell_data_overlaps_centres.py, except vacuole intensity is
handled the way synthetic_fl_bigcentres_overlaps_samechannel_22jan.R does it:
instead of proportionally dimming each vacuole voxel relative to its own
cell's intensity, every vacuole location (across all cells) is accumulated
into a single global mask, and only after every cell's fluorescence has been
drawn are those voxels overwritten with fresh background-level noise
(~U(95, 115)) - i.e. a vacuole looks like background rather than "a dimmer
version of its cell".

Cells are rod-shaped (spherocylinders / capsules: a cylinder capped by two
hemispheres). They are laid out in crowded clusters of roughly parallel
cells (each cluster with its own direction, spanning several z-layers), plus
some scattered cells, and then pushed apart in 3D until they only touch
(see layout_clustered_rods). Where small overlaps remain, the later cell
owns the shared voxels. Some of the longer rods are
"dividing": their fluorescence is generated as ONE cell (shared brightness,
texture, spots and z falloff; one nucleus and one vacuole per daughter), and
then a gap roughly perpendicular to the long axis is cut through the image
(by default before blurring, so the blur softens it). The labels treat the two halves as separate
cells with separate centres. For each generated volume,
these stacks are written:

    imagesTr/img_XXX.tif        - synthetic fluorescence image
    labelsTr/img_XXX.tif        - plain foreground/background mask (no gaps)
    labelsTr/img_XXX_seg1.tif   - union of all cell-cell overlap regions
    labelsTr/img_XXX_seg2.tif   - union of shrunken per-cell "centre" masks

Requires: numpy, scipy, tifffile
"""

import os
import time
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter
import tifffile
from concurrent.futures import ProcessPoolExecutor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_rotation_matrix(u):
    """Build an orthonormal 3x3 basis with `u` (normalized) as the first
    column, matching the R version's get_rotation_matrix()."""
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)
    ref = np.array([0.0, 1.0, 0.0]) if abs(u[0]) > 0.1 else np.array([1.0, 0.0, 0.0])
    v = np.cross(u, ref)
    v = v / np.linalg.norm(v)
    w = np.cross(u, v)
    w = w / np.linalg.norm(w)
    return np.column_stack([u, v, w])  # columns: u, v, w


def _bbox(center, max_r, dims):
    """Integer bounding box (inclusive-exclusive, 0-indexed) clipped to dims."""
    width, height, depth = dims
    xmin = max(0, int(np.floor(center[0] - max_r)))
    xmax = min(width, int(np.ceil(center[0] + max_r)) + 1)
    ymin = max(0, int(np.floor(center[1] - max_r)))
    ymax = min(height, int(np.ceil(center[1] + max_r)) + 1)
    zmin = max(0, int(np.floor(center[2] - max_r)))
    zmax = min(depth, int(np.ceil(center[2] + max_r)) + 1)
    if xmin >= xmax or ymin >= ymax or zmin >= zmax:
        return None
    return xmin, xmax, ymin, ymax, zmin, zmax


def create_ellipsoid_mask(center, long_radius, short_radius, orient, dims):
    """Return (xmin, xmax, ymin, ymax, zmin, zmax, submask) for the ellipsoid,
    or None if it falls entirely outside the volume. `submask` is a boolean
    array of shape (xmax-xmin, ymax-ymin, zmax-zmin)."""
    box = _bbox(center, long_radius, dims)
    if box is None:
        return None
    xmin, xmax, ymin, ymax, zmin, zmax = box

    xs = np.arange(xmin, xmax)
    ys = np.arange(ymin, ymax)
    zs = np.arange(zmin, zmax)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=0).astype(float)

    p_minus_c = coords - np.asarray(center).reshape(3, 1)
    R = get_rotation_matrix(orient)
    local = R.T @ p_minus_c

    inside = ((local[0, :] / long_radius) ** 2 +
              (local[1, :] / short_radius) ** 2 +
              (local[2, :] / short_radius) ** 2) <= 1.0

    submask = inside.reshape(gx.shape)
    if not submask.any():
        return None
    return xmin, xmax, ymin, ymax, zmin, zmax, submask


def create_rod_mask(center, long_radius, short_radius, orient, dims):
    """Rod-shaped cell (spherocylinder / capsule).

    The rod is a cylinder of radius `short_radius` capped by two hemispheres
    of the same radius, aligned along `orient`. `long_radius` is the
    half-length of the whole rod tip-to-tip, so the straight cylindrical
    section has half-length (long_radius - short_radius). A voxel is inside
    if its distance to the central axis segment is <= short_radius.

    Returns (xmin, xmax, ymin, ymax, zmin, zmax, submask) like
    create_ellipsoid_mask, or None if it falls outside the volume."""
    short_radius = min(short_radius, long_radius)  # degenerate case -> sphere
    half_cyl = long_radius - short_radius

    box = _bbox(center, long_radius, dims)
    if box is None:
        return None
    xmin, xmax, ymin, ymax, zmin, zmax = box

    xs = np.arange(xmin, xmax)
    ys = np.arange(ymin, ymax)
    zs = np.arange(zmin, zmax)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=0).astype(float)

    p_minus_c = coords - np.asarray(center).reshape(3, 1)
    R = get_rotation_matrix(orient)
    local = R.T @ p_minus_c  # local[0] = along the rod axis

    # clamp the axial coordinate onto the central segment, then measure the
    # distance from each voxel to its closest point on that segment
    axial = np.clip(local[0, :], -half_cyl, half_cyl)
    d2 = (local[0, :] - axial) ** 2 + local[1, :] ** 2 + local[2, :] ** 2
    inside = d2 <= short_radius ** 2

    submask = inside.reshape(gx.shape)
    if not submask.any():
        return None
    return xmin, xmax, ymin, ymax, zmin, zmax, submask


def create_sphere_mask(center, radius, dims):
    """Same idea as create_ellipsoid_mask but for a sphere."""
    box = _bbox(center, radius, dims)
    if box is None:
        return None
    xmin, xmax, ymin, ymax, zmin, zmax = box

    xs = np.arange(xmin, xmax)
    ys = np.arange(ymin, ymax)
    zs = np.arange(zmin, zmax)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

    dx = gx - center[0]
    dy = gy - center[1]
    dz = gz - center[2]
    dist2 = dx * dx + dy * dy + dz * dz
    submask = dist2 <= radius ** 2
    if not submask.any():
        return None
    return xmin, xmax, ymin, ymax, zmin, zmax, submask


def signed_plane_distance(box, point, normal):
    """Signed distance of every voxel in `box` (xmin, xmax, ymin, ymax, zmin,
    zmax) to the plane through `point` with unit `normal`. Returns an array
    with the box's shape."""
    xmin, xmax, ymin, ymax, zmin, zmax = box
    gx, gy, gz = np.meshgrid(np.arange(xmin, xmax), np.arange(ymin, ymax),
                             np.arange(zmin, zmax), indexing="ij")
    return ((gx - point[0]) * normal[0] +
            (gy - point[1]) * normal[1] +
            (gz - point[2]) * normal[2])


# ---------------------------------------------------------------------------
# Clustered layout: rods as continuous geometry (no voxels)
# ---------------------------------------------------------------------------

def _segment_closest_params(p1, d1, p2, d2, eps=1e-9):
    """Vectorised closest points between segments p1 + s*d1 and p2 + t*d2
    (s, t in [0, 1]); all inputs are (K, 3). Returns s, t (each (K,))."""
    r = p1 - p2
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    a_safe = np.maximum(a, eps)
    e_safe = np.maximum(e, eps)
    denom = a * e - b * b

    s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0, 1), 0.0)
    t = (b * s + f) / e_safe
    s = np.where(t < 0, np.clip(-c / a_safe, 0, 1), s)
    s = np.where(t > 1, np.clip((b - c) / a_safe, 0, 1), s)
    t = np.clip(t, 0, 1)

    # degenerate segments (rod with no straight section = sphere)
    a0 = a <= eps
    e0 = e <= eps
    s = np.where(e0 & ~a0, np.clip(-c / a_safe, 0, 1), s)
    t = np.where(e0, 0.0, t)
    t = np.where(a0 & ~e0, np.clip(f / e_safe, 0, 1), t)
    s = np.where(a0, 0.0, s)
    return s, t


def _limit_tilt(U, sin_max):
    """Clamp each unit axis in U (N, 3) to at most the given out-of-plane
    tilt, keeping it unit length."""
    z = np.clip(U[:, 2], -sin_max, sin_max)
    xy = U[:, :2]
    xy_norm = np.linalg.norm(xy, axis=1)
    flat = xy_norm < 1e-9
    xy = np.where(flat[:, None], np.array([1.0, 0.0]), xy)
    xy_norm = np.where(flat, 1.0, xy_norm)
    xy = xy / xy_norm[:, None] * np.sqrt(1.0 - z ** 2)[:, None]
    return np.column_stack([xy, z])


def layout_clustered_rods(
    rng, dims, n_cells,
    long_radius_mean, long_radius_sd,
    short_radius_mean, short_radius_sd,
    n_clusters=4, cluster_frac=0.85,
    cluster_spread_xy=40.0, cluster_spread_z=20.0,
    cluster_align_sd_deg=10.0,
    tilt_sd_deg=10.0, max_tilt_deg=20.0,
    contact_overlap_vox=0.0,
    relax_iters=2000, relax_tol=0.5, relax_step=0.6, relax_rotation=1.0,
):
    """Place n_cells rods in crowded, roughly parallel clusters, then push
    them apart in 3D until they no longer overlap.

    1. Each cluster gets a random centre in the volume and its own in-plane
       direction.
    2. A fraction `cluster_frac` of the cells are assigned to a random
       cluster: their centre is the cluster centre + Gaussian offset
       (sd cluster_spread_xy in x/y, cluster_spread_z in z) and their
       direction is the cluster direction + Normal(0, cluster_align_sd_deg).
       The rest are scattered uniformly with random directions.
    3. Relaxation: every overlapping pair (rod-rod distance computed between
       their axis segments) is pushed apart along the line joining their
       closest points; off-centre contacts also rotate the rods slightly.
       Tilt out of the xy plane is capped at max_tilt_deg, and centres stay
       inside the volume (z kept >= radius from top/bottom). Stops when the
       largest overlap is below relax_tol voxels, or after relax_iters steps.

    contact_overlap_vox: how deeply two rods may still interpenetrate at the
    end (0 = touching only; > 0 leaves small overlaps for the overlap label).

    Returns centres (N,3), long radii (N,), short radii (N,), axes (N,3),
    cluster ids (N,; -1 = scattered) and a small info dict."""
    width, height, depth = dims
    n = int(n_cells)

    L = np.abs(rng.normal(long_radius_mean, long_radius_sd, n))
    r = np.maximum(rng.normal(short_radius_mean, short_radius_sd, n), 1.0)
    r = np.minimum(r, L)          # rod shorter than its width -> sphere
    h = L - r                     # half-length of the straight axis segment

    n_clusters = max(int(n_clusters), 0)
    cl_centre = np.column_stack([
        rng.uniform(0, width, n_clusters),
        rng.uniform(0, height, n_clusters),
        rng.uniform(0, depth, n_clusters),
    ]) if n_clusters > 0 else np.zeros((0, 3))
    cl_azimuth = rng.uniform(0, np.pi, n_clusters)

    if n_clusters > 0:
        cluster_id = np.where(rng.uniform(size=n) < cluster_frac,
                              rng.integers(0, n_clusters, n), -1)
    else:
        cluster_id = np.full(n, -1)

    C = np.empty((n, 3))
    az = np.empty(n)
    inc = cluster_id >= 0
    k = cluster_id[inc]
    m = int(inc.sum())
    C[inc, 0] = cl_centre[k, 0] + rng.normal(0, cluster_spread_xy, m)
    C[inc, 1] = cl_centre[k, 1] + rng.normal(0, cluster_spread_xy, m)
    C[inc, 2] = cl_centre[k, 2] + rng.normal(0, cluster_spread_z, m)
    az[inc] = cl_azimuth[k] + np.deg2rad(rng.normal(0, cluster_align_sd_deg, m))

    sc = ~inc
    m = int(sc.sum())
    C[sc, 0] = rng.uniform(0, width, m)
    C[sc, 1] = rng.uniform(0, height, m)
    C[sc, 2] = rng.uniform(0, depth, m)
    az[sc] = rng.uniform(0, 2 * np.pi, m)

    max_tilt = np.deg2rad(max_tilt_deg)
    tilt = np.clip(np.deg2rad(rng.normal(0, tilt_sd_deg, n)), -max_tilt, max_tilt)
    U = np.column_stack([np.cos(tilt) * np.cos(az),
                         np.cos(tilt) * np.sin(az),
                         np.sin(tilt)])

    z_lo = np.minimum(r, depth / 2.0)
    z_hi = np.maximum(depth - r, depth / 2.0)

    def clamp(C):
        C[:, 0] = np.clip(C[:, 0], 0, width)
        C[:, 1] = np.clip(C[:, 1], 0, height)
        C[:, 2] = np.clip(C[:, 2], z_lo, z_hi)
        return C

    C = clamp(C)
    sin_max = np.sin(max_tilt)
    iu, ju = np.triu_indices(n, 1)
    reach = L[iu] + L[ju]  # bounding-sphere test radius per pair

    it = 0
    max_ov = 0.0
    for it in range(1, relax_iters + 1):
        # cheap prefilter: bounding spheres
        near = np.linalg.norm(C[iu] - C[ju], axis=1) < reach
        i, j = iu[near], ju[near]
        if len(i) == 0:
            max_ov = 0.0
            break

        p1 = C[i] - h[i, None] * U[i]
        d1 = 2 * h[i, None] * U[i]
        p2 = C[j] - h[j, None] * U[j]
        d2 = 2 * h[j, None] * U[j]
        s, t = _segment_closest_params(p1, d1, p2, d2)
        q1 = p1 + s[:, None] * d1
        q2 = p2 + t[:, None] * d2
        nvec = q1 - q2
        dist = np.linalg.norm(nvec, axis=1)
        ov = (r[i] + r[j] - contact_overlap_vox) - dist

        hit = ov > 0
        max_ov = float(ov[hit].max()) if hit.any() else 0.0
        if max_ov < relax_tol:
            break

        i, j, s, t = i[hit], j[hit], s[hit], t[hit]
        nvec, dist, ov = nvec[hit], dist[hit], ov[hit]
        zero = dist < 1e-6
        if zero.any():
            nvec[zero] = rng.normal(size=(int(zero.sum()), 3))
            dist[zero] = np.linalg.norm(nvec[zero], axis=1)
        nhat = nvec / dist[:, None]
        push = 0.5 * ov[:, None] * nhat  # i moves +push, j moves -push

        dC = np.zeros_like(C)
        np.add.at(dC, i, push)
        np.add.at(dC, j, -push)

        # off-centre contacts rotate the rod (lever arm along its axis)
        dU = np.zeros_like(U)
        if relax_rotation > 0:
            for idx, lever_frac, f in ((i, s, push), (j, t, -push)):
                lever = (lever_frac - 0.5) * 2 * h[idx]
                f_perp = f - np.einsum("ij,ij->i", f, U[idx])[:, None] * U[idx]
                np.add.at(dU, idx,
                          relax_rotation * (lever / np.maximum(L[idx], 1.0) ** 2)[:, None] * f_perp)

        C = clamp(C + relax_step * dC)
        U = U + relax_step * dU
        U = U / np.linalg.norm(U, axis=1, keepdims=True)
        U = _limit_tilt(U, sin_max)

    info = {"relax_steps": it, "max_overlap_left": max_ov}
    return C, L, r, U, cluster_id, info


def save_stack(arr01, path, scale_16bit=True):
    """Write a (width, height, depth) array as a multi-page 16-bit TIFF,
    one page per z-slice, mirroring R's writeTIFF(..., bits.per.sample=16)
    behaviour on [0,1]-scaled data."""
    data = np.clip(arr01.astype(np.float64), 0.0, 1.0)
    if scale_16bit:
        data = np.round(data * 65535.0)
    data = data.astype(np.uint16)
    # (X, Y, Z) -> (Z, Y, X) for a conventional page/row/col TIFF layout
    data = np.transpose(data, (2, 1, 0))
    tifffile.imwrite(path, data)


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate_synthetic_fluorescence(
    width=512, height=512, depth=123,
    # number of rods placed by the layout (each dividing rod then becomes
    # two labelled cells, so the final label count can be higher)
    n_cells_target=100,
    # rod half-length (tip to centre): long_radius ~ Normal(mean, sd)
    long_radius_mean=15, long_radius_sd=10,
    # rod radius (half the width), drawn independently of the length:
    # short_radius ~ Normal(mean, sd). A small sd keeps cell widths similar
    # while lengths vary. (If a cell's short radius comes out >= its long
    # radius, the rod degenerates to a sphere.)
    short_radius_mean=5, short_radius_sd=0.5,
    # ---- clustered layout (see layout_clustered_rods) ----
    n_clusters=4,              # number of crowded patches
    cluster_frac=0.85,         # fraction of cells in clusters (rest scattered)
    cluster_spread_xy=40.0,    # sd of starting positions around a cluster centre
    cluster_spread_z=20.0,     #   (x/y and z, voxels); relaxation then spreads
                               #   them until they only touch
    cluster_align_sd_deg=10.0, # spread of directions within a cluster
    max_tilt_deg=20.0,         # hard cap on out-of-plane tilt
    contact_overlap_vox=0.0,   # allowed interpenetration (0 = just touching)
    target_z=53,
    erode_steps=4, erode_size=3,
    # Fluorescence params (16-bit units)
    MEANacross_16bit=200,
    SDacross_16bit=30,
    SDwithin_16bit=30,
    minthreshold=110,
    # vacuole radius as a fraction of the cell's short radius (rod radius):
    # radius ~ U(vac_min_frac, vac_max_frac) * short_radius. Keeping
    # vac_max_frac < 1 means a vacuole's diameter is always narrower than the
    # rod, so it can't span the whole cross-section.
    vac_min_frac=0.3, vac_max_frac=0.7,
    # nucleus: a sphere of radius ~ U(nuc_min_frac, nuc_max_frac) *
    # short_radius placed roughly at the centre of the cell. Its centre is
    # the cell centre plus a small random offset in the rod's own frame:
    #   along the long axis: Normal(0, nuc_axial_jitter * long_radius)
    #   across the rod:      Normal(0, nuc_radial_jitter * short_radius)
    # (offsets are clipped so the nucleus stays within the rod). Set both
    # jitters to 0 for a perfectly centred nucleus. Its voxels are the cell's
    # own intensity multiplied by nucleus_brightness (1.0 = same as the cell,
    # 1.3 = 30% brighter, 0.7 = 30% dimmer). The vacuole avoids the nucleus.
    add_nucleus=True,
    nuc_min_frac=0.3, nuc_max_frac=0.6,
    nucleus_brightness=1.3,
    nuc_axial_jitter=0.1,
    nuc_radial_jitter=0.1,
    blur_sigma=1.0,
    # z falloff control
    z_falloff_fraction_dim=0.3,
    # out-of-plane tilt of the rod long axis: tilt ~ Normal(0, tilt_sd_deg),
    # in degrees from the xy plane (0 = lying flat in xy)
    tilt_sd_deg=10.0,
    # "centre" sub-rod scale (fraction of the cell's long/short radius)
    center_scale=0.75,
    # ---- cell division ----
    # A placed rod with long_radius >= split_min_long (None -> long_radius_mean)
    # is split with probability split_prob into two daughter cells by a
    # plane roughly perpendicular to its long axis.
    #   split_pos_sd:        position of the cut along the axis,
    #                        Normal(0, split_pos_sd * long_radius) from the
    #                        middle (clipped so each daughter is at least as
    #                        long as it is wide)
    #   split_tilt_sd_deg:   tilt of the cut plane away from perpendicular
    #   split_gap_vox:       width of the gap between daughters (voxels); the
    #                        gap is background in the labels and is set to
    #                        background noise in the image. With blur_sigma=3
    #                        (gap cut before blur) the gap dips roughly 15%
    #                        (2 vox), 45% (4 vox), 55% (5 vox), 60% (6 vox),
    #                        80% (8 vox) of the way from cell to background.
    #   split_gap_before_blur: True -> cut the gap before blurring (soft,
    #                        realistic seam); False -> cut after blurring
    #                        (sharp line)
    #   split_centre_margin: extra voxels kept between each daughter's
    #                        centre mask and the cut, so centres never touch
    split_prob=0.0,
    split_min_long=None,
    split_pos_sd=0.05,
    split_tilt_sd_deg=5.0,
    split_gap_vox=2.0,
    split_gap_before_blur=True,
    split_centre_margin=2.0,
    rescale_to_target=False,
    filenumber=0,
    out_dir=".",
):
    rng = np.random.default_rng()
    dims = (width, height, depth)

    M_seg = np.zeros(dims, dtype=np.int32)
    M_fluoLab = np.zeros(dims, dtype=np.int32)
    M_overlap = np.zeros(dims, dtype=bool)
    M_center = np.zeros(dims, dtype=bool)

    # per segmentation instance (daughters count as separate cells)
    L_centers, L_long, L_short, L_orient = [], [], [], []
    divided_pairs = []  # (label_a, label_b) segmentation labels per division

    # Fluorescence is generated per "fluo cell": an undivided cell, or the
    # whole parent of a dividing pair. M_fluoLab holds fluo-cell ids, M_seg
    # holds segmentation-instance ids (they differ once a division happens).
    # F_sites[k] lists the nucleus/vacuole sites of fluo cell k+1:
    #   (centre, half_length, short_radius, orient, plane)
    # with plane = None, or (point, normal, side, half_gap) restricting the
    # site to one daughter.
    F_sites = []
    nfluo = 0
    # gap voxels of each dividing parent, stored as that parent's fluo id;
    # cut into the image after blurring
    M_gap = np.zeros(dims, dtype=np.int32)

    if split_min_long is None:
        split_min_long = long_radius_mean

    F_boxes = []  # bounding box of each fluo cell (for fast per-cell work)

    # ---- clustered layout + 3D relaxation (pure geometry, fast) ----
    lay_C, lay_L, lay_r, lay_U, lay_cluster, lay_info = layout_clustered_rods(
        rng, dims, n_cells_target,
        long_radius_mean, long_radius_sd,
        short_radius_mean, short_radius_sd,
        n_clusters=n_clusters, cluster_frac=cluster_frac,
        cluster_spread_xy=cluster_spread_xy, cluster_spread_z=cluster_spread_z,
        cluster_align_sd_deg=cluster_align_sd_deg,
        tilt_sd_deg=tilt_sd_deg, max_tilt_deg=max_tilt_deg,
        contact_overlap_vox=contact_overlap_vox,
    )
    print(f"layout: {lay_info['relax_steps']} relaxation steps, "
          f"largest remaining overlap {lay_info['max_overlap_left']:.2f} vox")

    ncell = 0

    # ---- rasterise each rod (later rods own any shared voxels) ----
    for center, long_radius, short_radius, orient in zip(lay_C, lay_L, lay_r, lay_U):
        result = create_rod_mask(center, long_radius, short_radius, orient, dims)
        if result is None:
            continue
        xmin, xmax, ymin, ymax, zmin, zmax, submask = result

        seg_region = M_seg[xmin:xmax, ymin:ymax, zmin:zmax]
        overlap_local = submask & (seg_region > 0)

        temp_label = ncell + 1       # segmentation label
        fluo_label = nfluo + 1       # fluorescence label
        box = (xmin, xmax, ymin, ymax, zmin, zmax)

        # ---- decide whether this rod divides ----
        daughters = None
        half_gap = split_gap_vox / 2.0
        if (split_prob > 0
                and long_radius >= split_min_long
                and rng.uniform() < split_prob):
            L, r = long_radius, min(short_radius, long_radius)
            # each daughter's half-length must be >= r (as long as it is wide)
            s_lo = 2 * r - L + half_gap
            s_hi = L - 2 * r - half_gap
            if s_lo <= s_hi:
                cut = np.clip(rng.normal(0.0, split_pos_sd * L), s_lo, s_hi)

                # cut-plane normal: the rod axis, tilted slightly
                R = get_rotation_matrix(orient)
                phi = rng.uniform(0, 2 * np.pi)
                theta = np.deg2rad(rng.normal(0.0, split_tilt_sd_deg))
                perp = R[:, 1] * np.cos(phi) + R[:, 2] * np.sin(phi)
                normal = np.cos(theta) * R[:, 0] + np.sin(theta) * perp
                plane_pt = center + cut * R[:, 0]

                d = signed_plane_distance(box, plane_pt, normal)
                mask_a = submask & (d < -half_gap)
                mask_b = submask & (d > half_gap)

                if mask_a.any() and mask_b.any():
                    # daughter geometry along the original axis
                    h_a = (cut - half_gap + L) / 2.0
                    h_b = (L - cut - half_gap) / 2.0
                    c_a = center + R[:, 0] * (-L + h_a)
                    c_b = center + R[:, 0] * (L - h_b)
                    gap_mask = submask & ~mask_a & ~mask_b
                    daughters = [
                        (mask_a, c_a, h_a, -1.0),  # -1: daughter on negative side
                        (mask_b, c_b, h_b, +1.0),
                    ]

        if daughters is None:
            # ---- ordinary (undivided) cell ----
            # record overlap BEFORE overwriting - persistent union across the run
            if overlap_local.any():
                M_overlap[xmin:xmax, ymin:ymax, zmin:zmax][overlap_local] = True

            # new cell occupies its full extent; shared voxels are overwritten
            # (no plane split, no gap)
            seg_region[submask] = temp_label
            M_fluoLab[xmin:xmax, ymin:ymax, zmin:zmax][submask] = fluo_label

            # "centre" sub-rod for this cell (same axis, shrunken length and radius)
            centre_result = create_rod_mask(
                center, long_radius * center_scale, short_radius * center_scale,
                orient, dims,
            )
            if centre_result is not None:
                cxmin, cxmax, cymin, cymax, czmin, czmax, csubmask = centre_result
                M_center[cxmin:cxmax, cymin:cymax, czmin:czmax][csubmask] = True

            ncell += 1
            L_centers.append(center)
            L_long.append(long_radius)
            L_short.append(short_radius)
            L_orient.append(orient)

            nfluo += 1
            F_sites.append([(center, long_radius, short_radius, orient, None)])
            F_boxes.append(box)
        else:
            # ---- dividing cell ----
            # fluorescence: the whole parent rod is ONE fluo cell (gap
            # included), so both halves share brightness and texture; the
            # gap is only cut into the image after blurring.
            M_fluoLab[xmin:xmax, ymin:ymax, zmin:zmax][submask] = fluo_label
            M_gap[xmin:xmax, ymin:ymax, zmin:zmax][gap_mask] = fluo_label
            sites = []

            # segmentation: two daughters, gap left untouched
            both = daughters[0][0] | daughters[1][0]
            ov = overlap_local & both
            if ov.any():
                M_overlap[xmin:xmax, ymin:ymax, zmin:zmax][ov] = True

            labels = (temp_label, temp_label + 1)
            for (dmask, dc, dh, side), lab in zip(daughters, labels):
                seg_region[dmask] = lab
                sites.append((dc, dh, short_radius, orient,
                              (plane_pt, normal, side, half_gap)))

                # daughter centre: shrunken rod about the daughter's middle,
                # also kept split_centre_margin voxels clear of the gap so
                # the two centres can never touch
                centre_result = create_rod_mask(
                    dc, dh * center_scale, short_radius * center_scale,
                    orient, dims,
                )
                if centre_result is not None:
                    cxmin, cxmax, cymin, cymax, czmin, czmax, csubmask = centre_result
                    cd = signed_plane_distance(
                        (cxmin, cxmax, cymin, cymax, czmin, czmax), plane_pt, normal)
                    csubmask = csubmask & (side * cd > half_gap + split_centre_margin)
                    M_center[cxmin:cxmax, cymin:cymax, czmin:czmax][csubmask] = True

                L_centers.append(dc)
                L_long.append(dh)
                L_short.append(short_radius)
                L_orient.append(orient)

            divided_pairs.append(labels)
            ncell += 2

            nfluo += 1
            F_sites.append(sites)
            F_boxes.append(box)

    print(f"{ncell} labelled cells, {len(divided_pairs)} of them divided pairs "
          f"({2 * len(divided_pairs)} daughter cells)")

    # ---- Morphology for vacuole placement ----
    struct = np.ones((erode_size, erode_size, erode_size), dtype=bool)
    M4 = binary_erosion(M_seg > 0, structure=struct, iterations=erode_steps, border_value=0)

    # ---- Fluorescence synthesis (16-bit absolute units) ----
    Mfluo = rng.uniform(95, 115, size=dims)

    # Global vacuole mask accumulator - vacuole voxels from every cell are
    # collected here and overwritten with background noise at the end,
    # rather than being dimmed in-place per cell.
    M_vacuoles = np.zeros(dims, dtype=bool)
    # Global nucleus mask (used to keep spots out of nuclei and returned
    # for reference; nucleus brightness is applied in place per cell)
    M_nuclei = np.zeros(dims, dtype=bool)

    def _on_side(coords, plane):
        """Boolean: which (N,3) voxel coords lie on this site's daughter side
        (clear of the gap). plane None -> all True."""
        if plane is None:
            return np.ones(len(coords), dtype=bool)
        pt, nrm, side, hg = plane
        d = (coords - pt) @ nrm
        return side * d > hg

    # All per-cell work below happens inside that cell's bounding box rather
    # than on the full volume (same result, much faster).
    for icell in range(1, nfluo + 1):
        print(f"{icell}th cell")
        bxmin, bxmax, bymin, bymax, bzmin, bzmax = F_boxes[icell - 1]
        bs = (slice(bxmin, bxmax), slice(bymin, bymax), slice(bzmin, bzmax))
        off = np.array([bxmin, bymin, bzmin])

        cm = (M_fluoLab[bs] == icell)          # this cell, box-local
        npix = int(cm.sum())
        if npix == 0:
            continue
        Mf = Mfluo[bs]                          # view into Mfluo

        def owned(sb):
            """This cell's voxels inside a (global) sub-box sb."""
            return M_fluoLab[sb] == icell

        # one brightness draw per fluo cell (shared by both daughters of a
        # dividing cell)
        MEANwithin = rng.normal(MEANacross_16bit, SDacross_16bit)
        MEANwithin = max(MEANwithin, minthreshold)

        vals = rng.normal(MEANwithin, SDwithin_16bit, size=npix)
        vals = np.clip(vals, 0, 65535)
        Mf[cm] = vals

        sites = F_sites[icell - 1]

        # --- nucleus per site: roughly at the (daughter) cell centre, placed
        # before the vacuoles so they can avoid it ---
        if add_nucleus:
            for (c0, long_r, short_r, orient_s, plane) in sites:
                R = get_rotation_matrix(orient_s)  # cols: axis, perp1, perp2

                nuc_frac = rng.uniform(nuc_min_frac, nuc_max_frac)
                nuc_radius = nuc_frac * short_r

                # offset along the rod axis, kept within the straight section
                half_cyl = max(long_r - short_r, 0.0)
                a = rng.normal(0.0, nuc_axial_jitter * long_r)
                a = np.clip(a, -half_cyl, half_cyl)
                # offset across the rod, kept small enough that the nucleus
                # stays inside the rod's cross-section
                p = rng.normal(0.0, nuc_radial_jitter * short_r, size=2)
                max_p = max(short_r - nuc_radius, 0.0)
                p_norm = np.linalg.norm(p)
                if p_norm > max_p:
                    p = p * (max_p / p_norm) if p_norm > 0 else p
                nuc_center = c0 + R[:, 0] * a + R[:, 1] * p[0] + R[:, 2] * p[1]

                sph = create_sphere_mask(nuc_center, nuc_radius, dims)
                if sph is None:
                    continue
                sxmin, sxmax, symin, symax, szmin, szmax, ssub = sph
                sb = (slice(sxmin, sxmax), slice(symin, symax), slice(szmin, szmax))
                local_nuc = ssub & owned(sb)
                if plane is not None:
                    pt, nrm, side, hg = plane
                    d = signed_plane_distance(
                        (sxmin, sxmax, symin, symax, szmin, szmax), pt, nrm)
                    local_nuc &= side * d > hg
                M_nuclei[sb] |= local_nuc

                # scale this cell's own voxel values (keeps the cell's
                # texture; z falloff below then applies to it as well)
                region = Mfluo[sb]
                region[local_nuc] *= nucleus_brightness

        # --- vacuole per site (avoids nuclei; a daughter's vacuole stays on
        # its own side of the cut) ---
        inner_idx_all = np.argwhere(M4[bs] & cm & ~M_nuclei[bs]) + off
        for (c0, long_r, short_r, orient_s, plane) in sites:
            inner_idx = inner_idx_all[_on_side(inner_idx_all, plane)]
            if len(inner_idx) == 0:
                continue
            vac_center = inner_idx[rng.integers(0, len(inner_idx))]

            # size from the rod's short radius, not the cell volume
            vac_frac = rng.uniform(vac_min_frac, vac_max_frac)
            vac_radius = vac_frac * short_r

            sph = create_sphere_mask(vac_center, vac_radius, dims)
            if sph is None:
                continue
            sxmin, sxmax, symin, symax, szmin, szmax, ssub = sph
            sb = (slice(sxmin, sxmax), slice(symin, symax), slice(szmin, szmax))
            local_vac = ssub & owned(sb) & ~M_nuclei[sb]
            if plane is not None:
                pt, nrm, side, hg = plane
                d = signed_plane_distance(
                    (sxmin, sxmax, symin, symax, szmin, szmax), pt, nrm)
                local_vac &= side * d > hg

            # accumulate into the global mask instead of dimming now
            M_vacuoles[sb] |= local_vac

        # --- add spots, avoiding any vacuole or nucleus ---
        # (candidate centres computed once per cell, not once per spot)
        spot_idx_pool = np.argwhere(cm & ~M_vacuoles[bs] & ~M_nuclei[bs]) + off
        if len(spot_idx_pool) > 0:
            for _ in range(35):
                brightness = rng.uniform(0.85, 0.95)
                spot_center = spot_idx_pool[rng.integers(0, len(spot_idx_pool))]

                spot_frac = rng.uniform(0.03, 0.05)
                spot_vol = spot_frac * npix
                spot_radius = (spot_vol * 3 / (4 * np.pi)) ** (1 / 3)

                sph = create_sphere_mask(spot_center, spot_radius, dims)
                if sph is None:
                    continue
                sxmin, sxmax, symin, symax, szmin, szmax, ssub = sph
                sb = (slice(sxmin, sxmax), slice(symin, symax), slice(szmin, szmax))
                local_mask = ssub & owned(sb) & ~M_vacuoles[sb] & ~M_nuclei[sb]
                if local_mask.any():
                    region = Mfluo[sb]
                    region[local_mask] *= brightness

        # --- per-cell z falloff (focus attenuation) ---
        cell_vox_idx = np.argwhere(cm)              # box-local
        z_coords = cell_vox_idx[:, 2]
        z0 = z_coords.mean()
        dz = np.abs(z_coords - z0)
        dz_max = dz.max()

        if dz_max > 0:
            target_min_scale = 1 - z_falloff_fraction_dim
            sigma = dz_max / np.sqrt(-2 * np.log(target_min_scale))
            scale_vec = np.exp(-(dz ** 2) / (2 * sigma ** 2))
        else:
            scale_vec = np.ones(len(z_coords))

        Mf[cell_vox_idx[:, 0], cell_vox_idx[:, 1], cell_vox_idx[:, 2]] *= scale_vec

    # ---- Vacuole intensity overwrite (background-like) ----
    n_vac = int(M_vacuoles.sum())
    if n_vac > 0:
        Mfluo[M_vacuoles] = rng.uniform(95, 115, size=n_vac)

    # ---- Division gaps ----
    # only where the dividing parent still owns the voxel (a later cell
    # placed on top of the gap keeps its own fluorescence)
    gap_final = (M_gap > 0) & (M_fluoLab == M_gap)
    n_gap = int(gap_final.sum())

    if split_gap_before_blur and n_gap > 0:
        Mfluo[gap_final] = rng.uniform(95, 115, size=n_gap)

    # ---- Blur (PSF-ish) ----
    Mfluo = gaussian_filter(Mfluo, sigma=blur_sigma)

    if not split_gap_before_blur and n_gap > 0:
        Mfluo[gap_final] = rng.uniform(95, 115, size=n_gap)

    # ---- Optional global rescale so average cell intensity hits MEANacross_16bit ----
    if rescale_to_target:
        cell_pixels = M_fluoLab > 0
        if cell_pixels.any():
            cur_mean = Mfluo[cell_pixels].mean()
            if np.isfinite(cur_mean) and cur_mean > 0:
                Mfluo = Mfluo * (MEANacross_16bit / cur_mean)
                Mfluo = np.clip(Mfluo, 0, 65535)

    # adding noise: -10% to +10% of its value
    Mfluo = Mfluo + rng.uniform(-0.1, 0.1, size=Mfluo.shape) * Mfluo

    # --- Downscale Z dimension ---
    original_z = Mfluo.shape[2]
    z_indices = np.round(np.linspace(0, original_z - 1, target_z)).astype(int)

    M_seg_down = M_seg[:, :, z_indices]
    M_overlap_down = M_overlap[:, :, z_indices]
    M_center_down = M_center[:, :, z_indices]
    Mfluo_down = Mfluo[:, :, z_indices]

    # ---- Save TIFFs ----
    images_dir = os.path.join(out_dir, "imagesTr_raw")
    labels_dir = os.path.join(out_dir, "labelsTr")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    base_name = f"img_pombe_clustered_{filenumber:03d}"

    # Label 1: plain foreground/background, no gaps
    gt = (M_seg_down > 0).astype(np.float64)
    save_stack(gt, os.path.join(labels_dir, f"{base_name}.tif"))

    # Label 2 (_seg1): union of all overlap regions
    ov = M_overlap_down.astype(np.float64)
    save_stack(ov, os.path.join(labels_dir, f"{base_name}_seg1.tif"))

    # Label 3 (_seg2): union of shrunken per-cell "centre" masks
    ce = M_center_down.astype(np.float64)
    save_stack(ce, os.path.join(labels_dir, f"{base_name}_seg2.tif"))

    # Synthetic fluorescence (normalized 0-1)
    fluo_norm = np.clip(Mfluo_down / 65535.0, 0, 1)
    save_stack(fluo_norm, os.path.join(images_dir, f"{base_name}_0000.tif"))

    print("images saved")

    return {
        "seg_plain": gt,
        "seg_overlap": ov,
        "seg_centre": ce,
        "fluorescence_16bit": Mfluo,
        "labels_segmentation": M_seg,
        "labels_fluo": M_fluoLab,
        "vacuoles": M_vacuoles,
        "nuclei": M_nuclei,
        "centers": L_centers,
        "long_radii": L_long,
        "short_radii": L_short,
        "orientations": L_orient,
        "divided_pairs": divided_pairs,
        "cluster_ids": lay_cluster,
        "division_gaps": gap_final,
    }


# ---------------------------------------------------------------------------
# Batch execution
# ---------------------------------------------------------------------------

def run_iteration(params):
    (n_cells, mean_across, long_radius_mean,
     n_clusters, cluster_spread_xy, filenumber) = params
    # Run the generator for its side effect (writing the TIFFs) and discard
    # its large return value: anything returned here is pickled and copied
    # back to the main process, which for full volumes is ~1 GB per image.
    generate_synthetic_fluorescence(
        width=512, height=512,
        n_cells_target=n_cells,
        depth=148,
        target_z=64,
        long_radius_mean=long_radius_mean,
        long_radius_sd = 12,
        n_clusters=n_clusters,
        cluster_frac=0.85,
        cluster_spread_xy=cluster_spread_xy,
        cluster_spread_z=20.0,
        cluster_align_sd_deg=5.0,
        max_tilt_deg=20.0,
        contact_overlap_vox=-1,
        MEANacross_16bit=mean_across,
        minthreshold=150,
        blur_sigma=3,
        SDacross_16bit=50,
        SDwithin_16bit=50,
        short_radius_mean=12,
        short_radius_sd=1.5,
        tilt_sd_deg=10.0,
        vac_min_frac=0.3,
        vac_max_frac=0.6,
        add_nucleus=True,
        nuc_min_frac=0.3,
        nuc_max_frac=0.6,
        nucleus_brightness=1.2,
        nuc_axial_jitter=0.1,
        nuc_radial_jitter=0.1,
        z_falloff_fraction_dim=0.3,
        center_scale=0.7,
        split_prob=0.5,
        split_min_long=42,
        split_pos_sd=0.05,
        split_tilt_sd_deg=5.0,
        split_gap_vox=5.0,
        split_gap_before_blur=True,
        split_centre_margin=3.0,
        rescale_to_target=False,
        filenumber=filenumber,
    )
    return filenumber  # small value only


def main():
    n_cells_values = [50, 60, 70]
    mean_across_values = [160, 170, 180, 190, 200]
    long_radius_mean_values = [ 36, 42, 48, 54]
    n_clusters_values = [8, 9, 10]
    cluster_spread_xy_values = [30, 40]

    param_grid = [
        (n_cells, mean_across, long_radius_mean, n_clusters, cluster_spread_xy)
        for n_cells in n_cells_values
        for mean_across in mean_across_values
        for long_radius_mean in long_radius_mean_values
        for n_clusters in n_clusters_values
        for cluster_spread_xy in cluster_spread_xy_values
    ]

    start_filenumber = 0
    params = [
        (*combo, start_filenumber + i)
        for i, combo in enumerate(param_grid)
    ]
    print(f"{len(params)} volumes to generate")

    n_workers = 100
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for done in executor.map(run_iteration, params):
            print(f"finished img_{done:03d}")


if __name__ == "__main__":
    main()
