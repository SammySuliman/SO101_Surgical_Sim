"""Move /World/HandFrame to a planned hand placement (so101.hand_placement.v1).

Only the HandFrame transform changes: the hand mesh, its internal transforms and
the robot stay as they are. The transform is written as one ``xformOp:transform``
(4x4) so the rotation and position match the planner exactly.

Command line (any Python with usd-core, or Isaac Sim's Python)::

    # write a new scene file
    python util/apply_placement.py util/mpcc_data/placement_current.json \
        --scene so101_surgical_sim.usd --out /tmp/scene_placed.usd
    # or change the scene in place
    python util/apply_placement.py util/mpcc_data/placement_current.json --in-place

Isaac Sim Script Editor (scene open)::

    import sys; sys.path.insert(0, "<repo>/util")
    import apply_placement, omni.usd
    apply_placement.apply_to_stage(omni.usd.get_context().get_stage(),
                                   "<repo>/util/mpcc_data/placement_current.json")
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HAND_FRAME = "/World/HandFrame"
FORMAT = "so101.hand_placement.v1"


def load_placement(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file.")
    matrix = np.asarray(data["hand_frame"]["matrix"], dtype=float)
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9) or np.linalg.det(rotation) < 0:
        raise ValueError("The placement matrix is not a rigid transform.")
    if not data.get("feasible", False):
        print(f"WARNING: {path} is marked infeasible: {data.get('violations')}")
    return data, matrix


def apply_to_stage(stage, placement_path, prim_path=HAND_FRAME):
    """Set the HandFrame transform on an open stage. Returns the 4x4 world matrix written."""
    from pxr import Gf, UsdGeom

    _, matrix = load_placement(placement_path)
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise ValueError(f"{prim_path} is missing from the stage.")
    parent = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(0) if prim.GetParent() else None
    if parent is not None and not np.allclose(np.asarray(parent), np.eye(4), atol=1e-12):
        raise ValueError("HandFrame's parent must have an identity transform (world = robot base frame).")
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    for name in prim.GetPropertyNames():
        if name.startswith("xformOp:"):
            prim.RemoveProperty(name)
    # USD stores row-vector matrices: transpose of the column-vector matrix.
    xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(matrix.T.tolist()))
    written = np.asarray(xform.ComputeLocalToWorldTransform(0)).T
    if not np.allclose(written, matrix, atol=1e-12):
        raise RuntimeError("HandFrame transform did not round-trip.")
    return written


def check_scene(stage_file, placement_path):
    """Recompute the hand's lowest point from the mesh and compare with the planned support."""
    import sys
    sys.path.insert(0, str(HERE))
    from blade_frame import TABLE_TOP_Z
    from check_contour_surface import load_hand_triangles

    data, matrix = load_placement(placement_path)
    triangles = load_hand_triangles(stage_file)  # HandFrame coordinates
    world = triangles.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    lowest = world[:, 2].min() - TABLE_TOP_Z
    planned = data["support"]["hand_support_height_m"]
    print(f"hand lowest point above tabletop: {1000 * lowest:.3f} mm (planned support {1000 * planned:.3f} mm)")
    print(f"hand extent in world (m): min {world.min(axis=0).round(4)}, max {world.max(axis=0).round(4)}")
    if abs(lowest - planned) > 2e-4:
        raise RuntimeError("The hand does not rest on the planned support.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("placement", type=Path)
    parser.add_argument("--scene", type=Path, default=ROOT / "so101_surgical_sim.usd")
    parser.add_argument("--out", type=Path, help="Write the changed scene here (any USD format)")
    parser.add_argument("--in-place", action="store_true", help="Save the change into --scene")
    args = parser.parse_args()
    if bool(args.out) == args.in_place:
        parser.error("Give exactly one of --out or --in-place.")

    from pxr import Usd

    if args.in_place:
        stage = Usd.Stage.Open(str(args.scene), load=Usd.Stage.LoadNone)
        matrix = apply_to_stage(stage, args.placement)
        stage.GetRootLayer().Save()
        target = args.scene
    else:
        # Copy the root layer so relative asset paths keep resolving, then edit the copy.
        from pxr import Sdf
        source = Sdf.Layer.FindOrOpen(str(args.scene))
        layer = Sdf.Layer.CreateNew(str(args.out))
        layer.TransferContent(source)
        if args.out.resolve().parent != args.scene.resolve().parent:
            # re-anchor relative asset paths to the original scene folder
            from pxr import UsdUtils  # noqa: F401
            base = args.scene.resolve().parent
            for prim_spec in _walk(layer.pseudoRoot):
                for key in ("payload", "references"):
                    listop = prim_spec.GetInfo(key) if prim_spec.HasInfo(key) else None
                    if listop is None:
                        continue
                    items = [type(i)(str((base / i.assetPath).resolve()) if i.assetPath.startswith(".") else i.assetPath,
                                     i.primPath) for i in listop.prependedItems]
                    listop.prependedItems = items
                    prim_spec.SetInfo(key, listop)
        layer.Save()
        stage = Usd.Stage.Open(str(args.out), load=Usd.Stage.LoadNone)
        matrix = apply_to_stage(stage, args.placement)
        stage.GetRootLayer().Save()
        target = args.out
    print(f"HandFrame set in {target}:\n{np.round(matrix, 6)}")
    check_scene(target, args.placement)


def _walk(spec):
    for child in spec.nameChildren:
        yield child
        yield from _walk(child)


if __name__ == "__main__":
    main()
