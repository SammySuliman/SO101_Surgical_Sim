"""Build the compact SO-101 collision point clouds used by the placement planner.

The planner checks the arm against the hand and forearm without Isaac Sim. It
needs each link's collision geometry in the URDF link frame. This script reads
the STL meshes that the URDF names, places them with the collision origins,
samples their surfaces, voxel-downsamples the samples and writes
``link_points.npz`` next to the URDF.

The STL files are not stored in this repo (about 16 MB). Pass a folder that
holds them, or let the script download them from TheRobotStudio/SO-ARM100
(Apache-2.0), the same source as ``so101_new_calib.urdf``:

    python util/so101_urdf/make_link_points.py [--stl-dir DIR] [--voxel-mm 3]
"""

import argparse
import struct
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URDF = HERE / "so101_new_calib.urdf"
SOURCE = "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/main/Simulation/SO101/"


def read_stl(path):
    data = Path(path).read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        values = [float(v) for line in data.decode().splitlines()
                  if line.strip().startswith("vertex") for v in line.split()[1:4]]
        return np.array(values).reshape(-1, 3, 3)
    count = struct.unpack("<I", data[80:84])[0]
    records = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                            count=count, offset=84)
    return records["v"].astype(float)


def sample_surface(triangles, spacing, rng):
    a, b, c = triangles.transpose(1, 0, 2)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    count = max(int(area.sum() / spacing**2 * 4), 1)
    pick = rng.choice(len(area), size=count, p=area / area.sum())
    u, v = rng.random((2, count))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    samples = a[pick] + u[:, None] * (b - a)[pick] + v[:, None] * (c - a)[pick]
    return np.vstack((samples, triangles.reshape(-1, 3)))


def voxel_downsample(points, voxel):
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((inverse.max() + 1, 3))
    np.add.at(sums, inverse.ravel(), points)
    return sums / np.bincount(inverse.ravel())[:, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stl-dir", type=Path, help="Folder containing the URDF's assets/*.stl")
    parser.add_argument("--voxel-mm", type=float, default=3.0)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(HERE.parent))
    from blade_frame import URDFModel, rpy_matrix

    model = URDFModel(URDF)
    rng = np.random.default_rng(0)
    voxel = args.voxel_mm / 1000
    out = {}
    for link, items in model.collisions.items():
        parts = []
        for origin_xyz, origin_rpy, filename in items:
            path = (args.stl_dir / filename) if args.stl_dir else HERE / ".stl_cache" / filename
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                print(f"downloading {filename}")
                urllib.request.urlretrieve(SOURCE + filename, path)
            triangles = read_stl(path)
            rotation = rpy_matrix(origin_rpy)
            triangles = triangles @ rotation.T + origin_xyz
            parts.append(sample_surface(triangles, voxel, rng))
        points = voxel_downsample(np.vstack(parts), voxel)
        out[link] = points.astype(np.float32)
        print(f"{link}: {len(points)} points, extent {np.ptp(points, axis=0).round(3)} m")
    np.savez_compressed(HERE / "link_points.npz", voxel_m=voxel, **out)
    print(f"wrote {HERE / 'link_points.npz'}")


if __name__ == "__main__":
    main()
