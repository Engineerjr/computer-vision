import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import matplotlib.pyplot as plt


def generate_speckle_and_deformed(
    height: int = 240,
    width: int = 320,
    speckle_density: float = 0.08,
    speckle_sigma: float = 1.6,
    seed: int = 42,
):
    """Create a reference speckle image and a deformed image with known displacement."""
    rng = np.random.default_rng(seed)

    # Supersample on a 4x4 sub-pixel grid for smooth deformation warping
    scale = 4
    h_hi, w_hi = height * scale, width * scale
    y_hi, x_hi = np.mgrid[0:h_hi, 0:w_hi].astype(np.float64)

    # Random speckle dots smoothed with a Gaussian kernel
    dots = (rng.random((h_hi, w_hi)) < speckle_density).astype(np.float64)
    dots *= rng.uniform(0.5, 1.0, size=(h_hi, w_hi))
    speckle_hi = gaussian_filter(dots, sigma=speckle_sigma * scale)
    speckle_hi /= speckle_hi.max() + 1e-12

    # Reference image at native resolution
    ref = gaussian_filter(speckle_hi, sigma=1.0)[::scale, ::scale]
    ref = (ref - ref.mean()) / (ref.std() + 1e-12)

    # Prescribed displacement field (in pixels) on the high-res grid:
    # u_true: constant translation + gradient/stretch along x + slight bending in y
    # v_true: gentle vertical shift + transverse contraction
    xn = (x_hi / scale) / width - 0.5
    yn = (y_hi / scale) / height - 0.5

    u_true_hi = 4.5 + 3.0 * xn + 1.5 * (yn**2)
    v_true_hi = -2.2 + 2.0 * yn - 1.2 * (xn**2)

    # Backward mapping: sample reference at (y_hi - v_true_hi, x_hi - u_true_hi)
    coords_y = y_hi - v_true_hi * scale
    coords_x = x_hi - u_true_hi * scale
    def_hi = map_coordinates(speckle_hi, [coords_y, coords_x], order=1, mode="reflect")

    def_img = gaussian_filter(def_hi, sigma=1.0)[::scale, ::scale]
    def_img = (def_img - def_img.mean()) / (def_img.std() + 1e-12)

    # Native-resolution ground truth for comparison
    u_true = u_true_hi[::scale, ::scale]
    v_true = v_true_hi[::scale, ::scale]
    return ref, def_img, u_true, v_true


def subpixel_1d(corr_1d: np.ndarray, idx: int) -> float:
    """Quadratic peak refinement along a 1D correlation profile."""
    if idx <= 0 or idx >= len(corr_1d) - 1:
        return 0.0
    y_m1, y_0, y_p1 = corr_1d[idx - 1], corr_1d[idx], corr_1d[idx + 1]
    denom = 2.0 * (y_m1 - 2.0 * y_0 + y_p1)
    if abs(denom) < 1e-12:
        return 0.0
    delta = (y_m1 - y_p1) / denom
    return float(np.clip(delta, -0.5, 0.5))


def run_dic(
    ref: np.ndarray,
    def_img: np.ndarray,
    subset_size: int = 21,
    search_radius: int = 8,
    step: int = 10,
):
    """Estimate (u, v) displacement at grid centers using ZNCC + sub-pixel refinement."""
    assert subset_size % 2 == 1, "subset_size should be odd"
    half_s = subset_size // 2
    h, w = ref.shape

    margin = half_s + search_radius
    ys = np.arange(margin, h - margin, step)
    xs = np.arange(margin, w - margin, step)

    u_est = np.zeros((len(ys), len(xs)), dtype=np.float64)
    v_est = np.zeros((len(ys), len(xs)), dtype=np.float64)
    peak_zncc = np.zeros((len(ys), len(xs)), dtype=np.float64)

    offsets = np.arange(-search_radius, search_radius + 1)
    n_off = len(offsets)

    for iy, cy in enumerate(ys):
        for ix, cx in enumerate(xs):
            # Target patch from deformed image
            f_patch = def_img[cy - half_s : cy + half_s + 1, cx - half_s : cx + half_s + 1]
            f_zm = f_patch - f_patch.mean()
            f_norm = np.linalg.norm(f_zm) + 1e-12

            corr_map = np.zeros((n_off, n_off), dtype=np.float64)

            for r_idx, dv in enumerate(offsets):
                for c_idx, du in enumerate(offsets):
                    ry = cy + dv
                    rx = cx + du
                    g_patch = ref[ry - half_s : ry + half_s + 1, rx - half_s : rx + half_s + 1]
                    g_zm = g_patch - g_patch.mean()
                    g_norm = np.linalg.norm(g_zm) + 1e-12
                    # Positive (du, dv) in reference corresponds to positive displacement
                    corr_map[r_idx, c_idx] = np.sum(f_zm * g_zm) / (f_norm * g_norm)

            peak_flat = int(np.argmax(corr_map))
            pv, pu = np.unravel_index(peak_flat, corr_map.shape)
            peak_zncc[iy, ix] = corr_map[pv, pu]

            sub_u = subpixel_1d(corr_map[pv, :], pu)
            sub_v = subpixel_1d(corr_map[:, pu], pv)

            u_est[iy, ix] = offsets[pu] + sub_u
            v_est[iy, ix] = offsets[pv] + sub_v

    return xs, ys, u_est, v_est, peak_zncc


def plot_dic_results(ref, def_img, u_true, xs, ys, u_est, v_est):
    """Visualize reference speckles, measured displacement magnitude, and error."""
    mag_est = np.hypot(u_est, v_est)
    u_gt_grid = u_true[np.ix_(ys, xs)]
    err_u = u_est - u_gt_grid

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    axes[0].imshow(ref, cmap="gray")
    axes[0].set_title("Reference Speckle Pattern")
    axes[0].set_xlabel("x (px)")
    axes[0].set_ylabel("y (px)")

    im1 = axes[1].imshow(
        mag_est,
        extent=[xs.min(), xs.max(), ys.max(), ys.min()],
        cmap="viridis",
        aspect="auto",
    )
    axes[1].quiver(xs, ys, u_est, -v_est, color="white", angles="xy", scale_units="xy", scale=0.45)
    axes[1].set_title("DIC Displacement Magnitude & Vectors")
    axes[1].set_xlabel("x (px)")
    axes[1].set_ylabel("y (px)")
    fig.colorbar(im1, ax=axes[1], label="|d| (px)")

    im2 = axes[2].imshow(
        err_u,
        extent=[xs.min(), xs.max(), ys.max(), ys.min()],
        cmap="coolwarm",
        aspect="auto",
    )
    axes[2].set_title(f"Horizontal Error u_est - u_true (RMS={np.sqrt(np.mean(err_u**2)):.3f} px)")
    axes[2].set_xlabel("x (px)")
    axes[2].set_ylabel("y (px)")
    fig.colorbar(im2, ax=axes[2], label="Δu (px)")

    plt.show()


if __name__ == "__main__":
    ref_img, def_img, u_true, _ = generate_speckle_and_deformed()
    xs, ys, u_est, v_est, zncc = run_dic(ref_img, def_img, subset_size=21, search_radius=8, step=10)
    print(f"Mean peak ZNCC correlation: {zncc.mean():.4f}")
    plot_dic_results(ref_img, def_img, u_true, xs, ys, u_est, v_est)