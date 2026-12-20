# -*- coding: utf-8 -*-
"""
UCM-Filter: Unconstrained Cloth Simulation and Morphological Detection
for clustered noise removal in photogrammetric point clouds.

"""
from typing import Optional
from dataclasses import dataclass
from pathlib import Path
import time
import gc

import numpy as np
import pandas as pd
import open3d as o3d
import rasterio
from rasterio.transform import from_origin, xy
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max


# ============================================================
# 1. Parameter configuration
# ============================================================

@dataclass
class UCMConfig:
    input_ply: str
    output_dir: str

    # cloth simulation
    cloth_resolution: float = 5.0
    init_height_offset: float = 20.0
    gravity: float = 9.8
    dt: float = 0.1
    num_iter: int = 60
    collision_radius: Optional[float] = None
    unsupported_tolerance: float = 0.05

    # interpolation and smoothing
    smooth_sigma: float = 1.0

    # local maxima detection
    peak_min_distance: int = 3
    height_threshold_std: float = 0.5
    morphology_percentile: float = 35.0

    # noise removal
    xy_radius: float = 10.0
    z_radius: float = 5.0

    # output names
    raw_cloth_tif: str = "cloth_raw.tif"
    smooth_cloth_tif: str = "cloth_smooth.tif"
    noise_centers_csv: str = "noise_centers.csv"
    cleaned_ply: str = "pointcloud_cleaned.ply"


# ============================================================
# 2. Point cloud input and output
# ============================================================

def read_point_cloud(input_path: str):
    input_path = Path(input_path)
    pcd = o3d.io.read_point_cloud(str(input_path))

    if pcd.is_empty():
        raise ValueError(f"Point cloud is empty or cannot be read: {input_path}")

    points = np.asarray(pcd.points).astype(np.float64)
    print(f"Point cloud loaded: {points.shape[0]} points")

    return pcd, points


def write_point_cloud(output_path: str, points: np.ndarray, source_pcd: Optional[o3d.geometry.PointCloud] = None, mask=None):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    clean_pcd = o3d.geometry.PointCloud()
    clean_pcd.points = o3d.utility.Vector3dVector(points)

    # Preserve the original point colors when available
    if source_pcd is not None and source_pcd.has_colors() and mask is not None:
        colors = np.asarray(source_pcd.colors)
        clean_pcd.colors = o3d.utility.Vector3dVector(colors[mask])

    o3d.io.write_point_cloud(str(output_path), clean_pcd)
    print(f"Cleaned point cloud saved to: {output_path}")


# ============================================================
# 3. Point cloud inversion
# ============================================================

def invert_point_cloud(points: np.ndarray) -> np.ndarray:
    points_flipped = points.copy()
    points_flipped[:, 2] = -points_flipped[:, 2]
    return points_flipped


# ============================================================
# 4. Unconstrained cloth simulation
# ============================================================

def simulate_unconstrained_cloth(points_flipped: np.ndarray, cfg: UCMConfig):
    """
    Construct an unconstrained cloth particle grid above the inverted point cloud,
    and perform free-fall collision simulation.

    Returns:
        xv, yv, cloth_z_filtered, min_x, max_y
    """

    min_x, min_y = points_flipped[:, 0].min(), points_flipped[:, 1].min()
    max_x, max_y = points_flipped[:, 0].max(), points_flipped[:, 1].max()
    z_max = points_flipped[:, 2].max()

    res = cfg.cloth_resolution
    collision_radius = cfg.collision_radius if cfg.collision_radius is not None else res

    x_coords = np.arange(min_x, max_x + res, res)
    y_coords = np.arange(min_y, max_y + res, res)
    xv, yv = np.meshgrid(x_coords, y_coords)

    initial_z = z_max + cfg.init_height_offset
    cloth_z = np.full_like(xv, initial_z, dtype=np.float64)
    cloth_v = np.zeros_like(cloth_z, dtype=np.float64)

    pcd_flipped = o3d.geometry.PointCloud()
    pcd_flipped.points = o3d.utility.Vector3dVector(points_flipped)
    pcd_tree = o3d.geometry.KDTreeFlann(pcd_flipped)

    print(f"Cloth grid size: {cloth_z.shape[0]} × {cloth_z.shape[1]} = {cloth_z.size}")
    print(f"Cloth resolution: {res} m")
    print("Starting unconstrained cloth simulation...")

    for t in range(cfg.num_iter):
        cloth_v -= cfg.gravity * cfg.dt
        cloth_z += cloth_v * cfg.dt

        for row in range(cloth_z.shape[0]):
            for col in range(cloth_z.shape[1]):
                cx, cy, cz = xv[row, col], yv[row, col], cloth_z[row, col]

                k, idx, _ = pcd_tree.search_radius_vector_3d(
                    np.array([cx, cy, cz], dtype=np.float64),
                    collision_radius
                )

                if k > 0:
                    nearby = points_flipped[idx]
                    support_z = nearby[:, 2].max()

                    if cloth_z[row, col] <= support_z:
                        cloth_z[row, col] = support_z
                        cloth_v[row, col] = 0.0

        if (t + 1) % 10 == 0 or (t + 1) == cfg.num_iter:
            print(f"  Iteration {t + 1}/{cfg.num_iter}")

    # Theoretical final elevation of an unsupported cloth particle
    # The update sequence is v -= g*dt; z += v*dt
    # Total fall distance = g * dt^2 * n(n+1)/2
    theoretical_drop = cfg.gravity * (cfg.dt ** 2) * cfg.num_iter * (cfg.num_iter + 1) / 2.0
    unsupported_z = initial_z - theoretical_drop

    valid_mask = cloth_z > (unsupported_z + cfg.unsupported_tolerance)
    cloth_z_filtered = np.where(valid_mask, cloth_z, np.nan)

    print(f"Valid cloth particles: {np.sum(valid_mask)} / {cloth_z.size}")

    return xv, yv, cloth_z_filtered, min_x, max_y


# ============================================================
# 5. Save the cloth reference surface
# ============================================================

def save_cloth_raster(output_tif: str, cloth_z: np.ndarray, min_x: float, max_y: float, resolution: float):
    """
    Save cloth surface as GeoTIFF.

    Note:
        cloth_z is generated from y increasing upward.
        GeoTIFF rows are written from top to bottom, so np.flipud is used.
    """

    output_tif = Path(output_tif)
    output_tif.parent.mkdir(parents=True, exist_ok=True)

    transform = from_origin(min_x, max_y, resolution, resolution)

    with rasterio.open(
        output_tif,
        mode="w",              # Important: write mode must be specified
        driver="GTiff",
        height=cloth_z.shape[0],
        width=cloth_z.shape[1],
        count=1,
        dtype="float32",
        crs=None,
        transform=transform,
        nodata=np.nan
    ) as dst:
        dst.write(np.flipud(cloth_z.astype(np.float32)), 1)

    print(f"Raw cloth reference surface saved to: {output_tif}")


# ============================================================
# 6. Interpolation and smoothing
# ============================================================

def interpolate_and_smooth_surface(input_tif: str, output_tif: str, sigma: float = 1.0):
    input_tif = Path(input_tif)
    output_tif = Path(output_tif)
    output_tif.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_tif) as src:
        cloth_z = src.read(1).astype(np.float64)
        profile = src.profile

        nodata_value = src.nodata
        if nodata_value is not None and not np.isnan(nodata_value):
            cloth_z[cloth_z == nodata_value] = np.nan

    rows, cols = cloth_z.shape
    col_grid, row_grid = np.meshgrid(np.arange(cols), np.arange(rows))

    valid_mask = ~np.isnan(cloth_z)
    if np.sum(valid_mask) == 0:
        raise ValueError("No valid cloth particles available for interpolation.")

    sample_points = np.column_stack((col_grid[valid_mask], row_grid[valid_mask]))
    sample_values = cloth_z[valid_mask]

    cloth_interp = griddata(
        sample_points,
        sample_values,
        (col_grid, row_grid),
        method="linear"
    )

    nan_mask = np.isnan(cloth_interp)
    if np.any(nan_mask):
        cloth_nearest = griddata(
            sample_points,
            sample_values,
            (col_grid, row_grid),
            method="nearest"
        )
        cloth_interp[nan_mask] = cloth_nearest[nan_mask]

    cloth_smooth = gaussian_filter(cloth_interp, sigma=sigma)

    profile.update(dtype=rasterio.float32, nodata=None)

    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(cloth_smooth.astype(np.float32), 1)

    print(f"Interpolated and smoothed cloth surface saved to: {output_tif}")

    return cloth_smooth


# ============================================================
# 7. Detection using local maxima + gradient + Laplacian curvature
# ============================================================

def detect_noise_centers(reference_tif: str, output_csv: str, cfg: UCMConfig):
    reference_tif = Path(reference_tif)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(reference_tif) as src:
        z = src.read(1).astype(np.float64)
        transform = src.transform

        # Raster resolution
        x_res = abs(src.transform.a)
        y_res = abs(src.transform.e)

    z = np.nan_to_num(z, nan=np.nanmedian(z))

    # First-order gradient: slope magnitude
    gy, gx = np.gradient(z, y_res, x_res)
    gradient_magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # Second-order Laplacian curvature magnitude
    d2z_dx2 = np.gradient(gx, x_res, axis=1)
    d2z_dy2 = np.gradient(gy, y_res, axis=0)
    laplacian = d2z_dx2 + d2z_dy2
    curvature = np.abs(laplacian)

    # Initial screening of local elevation maxima
    threshold_abs = np.nanmean(z) + np.nanstd(z) * cfg.height_threshold_std

    coords = peak_local_max(
        z,
        min_distance=cfg.peak_min_distance,
        threshold_abs=threshold_abs,
        exclude_border=False
    )

    grad_th = np.percentile(gradient_magnitude, cfg.morphology_percentile)
    curv_th = np.percentile(curvature, cfg.morphology_percentile)

    sharp_peaks = []

    for row, col in coords:
        if gradient_magnitude[row, col] > grad_th and curvature[row, col] > curv_th:
            sharp_peaks.append((row, col))

    sharp_peaks = np.array(sharp_peaks, dtype=int)

    geo_points = []
    for row, col in sharp_peaks:
        x_coord, y_coord = xy(transform, row, col)
        z_value = z[row, col]
        geo_points.append((x_coord, y_coord, z_value))

    df = pd.DataFrame(geo_points, columns=["X", "Y", "Z_inverted"])
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"Detected noise centers: {len(df)}")
    print(f"Noise centers saved to: {output_csv}")
    print(f"Gradient threshold: {grad_th:.6f}")
    print(f"Laplacian curvature threshold: {curv_th:.6f}")

    return df


# ============================================================
# 8. Remove noise clusters from the original point cloud using detected centers
# ============================================================

def remove_clustered_noise(points: np.ndarray, centers_df: pd.DataFrame, cfg: UCMConfig):
    """
    Remove clustered noise around detected centers.

    centers_df stores Z in inverted space, so it is mapped back using:
        Z_original = -Z_inverted
    """

    if centers_df.empty:
        print("No noise centers detected. Original point cloud will be kept.")
        return np.ones(points.shape[0], dtype=bool)

    centers = centers_df[["X", "Y", "Z_inverted"]].values.astype(np.float64)
    centers[:, 2] = -centers[:, 2]  # map back to original elevation

    # Use a 2D KD-tree to accelerate XY neighborhood searches
    tree_xy = cKDTree(points[:, :2])

    keep_mask = np.ones(points.shape[0], dtype=bool)

    print("Removing clustered noise from original point cloud...")

    for i, (cx, cy, cz) in enumerate(centers, start=1):
        candidate_idx = tree_xy.query_ball_point([cx, cy], r=cfg.xy_radius)

        if len(candidate_idx) == 0:
            continue

        candidate_idx = np.array(candidate_idx, dtype=int)
        z_condition = np.abs(points[candidate_idx, 2] - cz) <= cfg.z_radius

        remove_idx = candidate_idx[z_condition]
        keep_mask[remove_idx] = False

        if i % 20 == 0 or i == len(centers):
            print(
                f"  Center {i}/{len(centers)} | "
                f"candidate={len(candidate_idx)} | removed={len(remove_idx)}"
            )

    removed_count = np.sum(~keep_mask)
    print(f"Removed points: {removed_count}")
    print(f"Remaining points: {np.sum(keep_mask)} / {len(keep_mask)}")

    return keep_mask


# ============================================================
# 9. Main workflow
# ============================================================

def run_ucm_filter(cfg: UCMConfig):
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_cloth_tif = output_dir / cfg.raw_cloth_tif
    smooth_cloth_tif = output_dir / cfg.smooth_cloth_tif
    noise_centers_csv = output_dir / cfg.noise_centers_csv
    cleaned_ply = output_dir / cfg.cleaned_ply

    total_start = time.perf_counter()

    # 1. Read point cloud
    t0 = time.perf_counter()
    pcd, points = read_point_cloud(cfg.input_ply)
    print(f"Time - read point cloud: {time.perf_counter() - t0:.2f} s")

    # 2. Invert point cloud
    t0 = time.perf_counter()
    points_flipped = invert_point_cloud(points)
    print(f"Time - invert point cloud: {time.perf_counter() - t0:.2f} s")

    # 3. Cloth simulation
    t0 = time.perf_counter()
    _, _, cloth_z_filtered, min_x, max_y = simulate_unconstrained_cloth(points_flipped, cfg)
    print(f"Time - cloth simulation: {time.perf_counter() - t0:.2f} s")

    # 4. Save raw cloth surface
    save_cloth_raster(
        output_tif=str(raw_cloth_tif),
        cloth_z=cloth_z_filtered,
        min_x=min_x,
        max_y=max_y,
        resolution=cfg.cloth_resolution
    )

    # 5. Interpolation and smoothing
    t0 = time.perf_counter()
    interpolate_and_smooth_surface(
        input_tif=str(raw_cloth_tif),
        output_tif=str(smooth_cloth_tif),
        sigma=cfg.smooth_sigma
    )
    print(f"Time - interpolation and smoothing: {time.perf_counter() - t0:.2f} s")

    # 6. Detect noise centers
    t0 = time.perf_counter()
    centers_df = detect_noise_centers(
        reference_tif=str(smooth_cloth_tif),
        output_csv=str(noise_centers_csv),
        cfg=cfg
    )
    print(f"Time - noise center detection: {time.perf_counter() - t0:.2f} s")

    # 7. Remove clustered noise
    t0 = time.perf_counter()
    keep_mask = remove_clustered_noise(points, centers_df, cfg)
    clean_points = points[keep_mask]
    print(f"Time - clustered noise removal: {time.perf_counter() - t0:.2f} s")

    # 8. Save cleaned point cloud
    t0 = time.perf_counter()
    write_point_cloud(
        output_path=str(cleaned_ply),
        points=clean_points,
        source_pcd=pcd,
        mask=keep_mask
    )
    print(f"Time - save cleaned point cloud: {time.perf_counter() - t0:.2f} s")

    total_time = time.perf_counter() - total_start
    print("=" * 60)
    print("UCM-Filter completed.")
    print(f"Total time: {total_time:.2f} s")
    print(f"Output point cloud: {cleaned_ply}")
    print("=" * 60)


# ============================================================
# 10. Batch processing entry point
# ============================================================

if __name__ == "__main__":

    JOBS = [
        {
            "input_ply": "data/input.ply",
            "output_dir": "results/"
        },
    ]

    CLOTH_RESOLUTION = 5.0
    INIT_HEIGHT_OFFSET = 20.0
    GRAVITY = 9.8
    DT = 0.1
    NUM_ITER = 60
    COLLISION_RADIUS = None
    UNSUPPORTED_TOLERANCE = 0.05

    SMOOTH_SIGMA = 1.0

    PEAK_MIN_DISTANCE = 3
    HEIGHT_THRESHOLD_STD = 0.5
    MORPHOLOGY_PERCENTILE = 35.0

    XY_RADIUS = 10.0
    Z_RADIUS = 5.0

    failed_jobs = []

    print(f"\nFound {len(JOBS)} UCM-Filter jobs.")

    for i, job in enumerate(JOBS, start=1):
        print("\n" + "=" * 80)
        print(f"Processing point cloud {i}/{len(JOBS)}")
        print(f"Input: {job['input_ply']}")
        print(f"Output directory: {job['output_dir']}")
        print("=" * 80)

        try:
            cfg = UCMConfig(
                input_ply=job["input_ply"],
                output_dir=job["output_dir"],
                cloth_resolution=CLOTH_RESOLUTION,
                init_height_offset=INIT_HEIGHT_OFFSET,
                gravity=GRAVITY,
                dt=DT,
                num_iter=NUM_ITER,
                collision_radius=COLLISION_RADIUS,
                unsupported_tolerance=UNSUPPORTED_TOLERANCE,
                smooth_sigma=SMOOTH_SIGMA,
                peak_min_distance=PEAK_MIN_DISTANCE,
                height_threshold_std=HEIGHT_THRESHOLD_STD,
                morphology_percentile=MORPHOLOGY_PERCENTILE,
                xy_radius=XY_RADIUS,
                z_radius=Z_RADIUS,
                raw_cloth_tif="cloth_raw_5m.tif",
                smooth_cloth_tif="cloth_smooth_5m.tif",
                noise_centers_csv="noise_centers_5m.csv",
                cleaned_ply="pointcloud_cleaned_5m.ply"
            )

            run_ucm_filter(cfg)
            print(f"\nPoint cloud {i}/{len(JOBS)} processed successfully.")

        except Exception as e:
            failed_jobs.append({
                "index": i,
                "input_ply": job["input_ply"],
                "output_dir": job["output_dir"],
                "error": str(e),
            })
            print(f"\nFailed to process point cloud {i}/{len(JOBS)}: {e}")
            print("Continuing with the next point cloud.")

        finally:
            if "cfg" in locals():
                del cfg
            gc.collect()

    print("\n" + "=" * 80)
    print("All UCM-Filter batch processing jobs finished.")
    print(f"Total jobs: {len(JOBS)}")
    print(f"Successful: {len(JOBS) - len(failed_jobs)}")
    print(f"Failed: {len(failed_jobs)}")

    if failed_jobs:
        print("\nFailed jobs:")
        for item in failed_jobs:
            print(
                f"\nJob {item['index']}"
                f"\nInput: {item['input_ply']}"
                f"\nOutput: {item['output_dir']}"
                f"\nError: {item['error']}"
            )

    print("=" * 80)
