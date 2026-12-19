"""Generate and display a colored 3D point cloud of a simple bunny model."""
# A point cloud  is unordered set of data points in 3D space -typically storing x,y , coordinates plus attributes like
#RGB color,intensity,surface normals,timestamps or semantic labels used to represent  surfaces and environment
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BODY_PARTS = [
    ((0.0, 0.02, 0.67), (0.40, 0.66, 0.46), (205, 205, 210), 0.0),
    ((0.0, -0.52, 1.18), (0.36, 0.38, 0.35), (218, 218, 222), 0.0),
    ((0.0, -0.82, 1.03), (0.22, 0.20, 0.15), (228, 228, 232), 0.0),
    ((-0.28, 0.26, 0.42), (0.27, 0.37, 0.31), (200, 200, 205), 0.0),
    ((0.28, 0.26, 0.42), (0.27, 0.37, 0.31), (200, 200, 205), 0.0),
    ((-0.19, -0.43, 0.17), (0.17, 0.31, 0.14), (218, 218, 222), 0.0),
    ((0.19, -0.43, 0.17), (0.17, 0.31, 0.14), (218, 218, 222), 0.0),
    ((-0.20, -0.53, 1.72), (0.13, 0.15, 0.53), (218, 218, 222), -0.15),
    ((0.20, -0.53, 1.72), (0.13, 0.15, 0.53), (218, 218, 222), 0.15),
    ((0.0, 0.68, 0.77), (0.18, 0.18, 0.18), (235, 235, 238), 0.0),
]

DETAILS = [
    ((-0.20, -0.69, 1.72), (0.075, 0.025, 0.39), (235, 145, 160), -0.15),
    ((0.20, -0.69, 1.72), (0.075, 0.025, 0.39), (235, 145, 160), 0.15),
    ((-0.27, -0.81, 1.26), (0.035, 0.035, 0.045), (35, 35, 40), 0.0),
    ((0.27, -0.81, 1.26), (0.035, 0.035, 0.045), (35, 35, 40), 0.0),
    ((0.0, -1.005, 1.03), (0.055, 0.035, 0.045), (235, 125, 145), 0.0),
]


def rotation_about_y(angle):
    """Return a matrix that tilts an ellipsoid around the y axis."""
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]]
    )


def sample_ellipsoid(center, radii, count, rng, angle=0.0):
    """Sample points over an ellipsoid's surface."""
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    rotation = rotation_about_y(angle)
    points = (directions * radii) @ rotation.T + center
    return points


def is_inside_ellipsoid(points, center, radii, angle):
    """Return a mask for points inside an ellipsoid."""
    local_points = (points - center) @ rotation_about_y(angle)
    return np.sum((local_points / radii) ** 2, axis=1) < 0.98


def generate_bunny_point_cloud(points_per_part=1400, seed=7):
    """Return XYZ points and their RGB colors for a procedural bunny."""
    rng = np.random.default_rng(seed)
    point_parts = []
    color_parts = []

    for index, (center, radii, color, angle) in enumerate(BODY_PARTS):
        center = np.asarray(center)
        radii = np.asarray(radii)
        points = sample_ellipsoid(center, radii, points_per_part, rng, angle)

        visible = np.ones(len(points), dtype=bool)
        for other_index, (other_center, other_radii, _, other_angle) in enumerate(
            BODY_PARTS
        ):
            if other_index == index:
                continue
            visible &= ~is_inside_ellipsoid(
                points,
                np.asarray(other_center),
                np.asarray(other_radii),
                other_angle,
            )

        point_parts.append(points[visible])
        color_parts.append(np.tile(color, (visible.sum(), 1)))

    for center, radii, color, angle in DETAILS:
        points = sample_ellipsoid(
            np.asarray(center), np.asarray(radii), points_per_part // 3, rng, angle
        )
        point_parts.append(points)
        color_parts.append(np.tile(color, (len(points), 1)))

    return np.concatenate(point_parts), np.concatenate(color_parts)


def save_as_ply(path, points, colors):
    """Write the colored point cloud in ASCII PLY format."""
    with path.open("w", encoding="ascii") as ply_file:
        ply_file.write(
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {len(points)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        for point, color in zip(points, colors):
            ply_file.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{color[0]} {color[1]} {color[2]}\n"
            )


def main():
    points, colors = generate_bunny_point_cloud()
    output_path = Path(__file__).with_name("bunny_point_cloud.ply")
    save_as_ply(output_path, points, colors)

    figure = plt.figure(figsize=(8, 8))
    axes = figure.add_subplot(111, projection="3d")
    axes.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=colors / 255.0,
        s=1.5,
        depthshade=False,
    )
    axes.set_title("Bunny 3D Point Cloud")
    axes.set_xlabel("X")
    axes.set_ylabel("Y")
    axes.set_zlabel("Z")
    axes.set_box_aspect(np.ptp(points, axis=0))
    axes.view_init(elev=18, azim=-60)
    plt.tight_layout()
    plt.show()
    print(f"Saved {len(points):,} colored points to {output_path}")


if __name__ == "__main__":
    main()
