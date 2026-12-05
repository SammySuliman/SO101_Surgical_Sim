"""Write rl/assets/hand_placed.usda: the hand mesh at the planned placement, for Isaac Lab playback.

Run from the repo root (needs usd-core):
  python rl/make_hand_asset.py [--placement util/mpcc_data/placement_current.json]

The file has one default prim /Hand (identity) -> HandFrame (placement transform) ->
hand_base_mesh (payload of assets/hand/hand_base_mesh.usd with the same internal
transforms as so101_surgical_sim.usd, including the unitsResolve ops). Spawn it at
the env origin with no extra transform; it is visual only (no collision).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rl/assets/hand_placed.usda"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placement", type=Path, default=ROOT / "util/mpcc_data/placement_current.json")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    matrix = np.array(json.loads(args.placement.read_text())["hand_frame"]["matrix"])

    scene = Usd.Stage.Open(str(ROOT / "so101_surgical_sim.usd"), load=Usd.Stage.LoadNone)
    src = scene.GetPrimAtPath("/World/HandFrame/hand_base_mesh")

    stage = Usd.Stage.CreateNew(str(args.out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Hand")
    stage.SetDefaultPrim(root.GetPrim())
    frame = UsdGeom.Xform.Define(stage, "/Hand/HandFrame")
    frame.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(matrix.T.tolist()))
    mesh = UsdGeom.Xform.Define(stage, "/Hand/HandFrame/hand_base_mesh")
    rel = Path("../../assets/hand/hand_base_mesh.usd")
    mesh.GetPrim().GetPayloads().AddPayload(Sdf.Payload(rel.as_posix()))
    for attr in src.GetAttributes():
        if attr.GetName().startswith("xformOp") and attr.GetName() != "xformOpOrder":
            mesh.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
    mesh.GetPrim().CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray).Set(
        src.GetAttribute("xformOpOrder").Get())
    stage.GetRootLayer().Save()

    # check: composed hand points match the scene's hand under the same HandFrame
    sys.path.insert(0, str(ROOT / "util"))
    from check_contour_surface import load_hand_triangles
    check = Usd.Stage.Open(str(args.out))
    cache = UsdGeom.XformCache()
    pts = []
    for prim in Usd.PrimRange(check.GetPrimAtPath("/Hand")):
        if prim.IsA(UsdGeom.Mesh):
            local = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            m = np.asarray(cache.GetLocalToWorldTransform(prim))
            pts.append(local @ m[:3, :3] + m[3, :3])
    pts = np.vstack(pts)
    ref = load_hand_triangles(ROOT / "so101_surgical_sim.usd").reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    err = max(np.abs(pts.min(0) - ref.min(0)).max(), np.abs(pts.max(0) - ref.max(0)).max())
    print(f"wrote {args.out}; bounding box differs from the scene's placed hand by {1000 * err:.4f} mm")
    if err > 1e-5:
        raise RuntimeError("The hand asset does not match the scene.")


if __name__ == "__main__":
    main()
