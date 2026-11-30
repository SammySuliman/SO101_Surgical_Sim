"""clean_scene.py — rewrite so101_surgical_sim.usd into a consistent layout.

Usage (any Python with the USD library, e.g. `pip install usd-core`):
    python clean_scene.py so101_surgical_sim.usd so101_surgical_sim_clean.usda

Run it from the repo folder; the output must sit next to assets/ so the relative
payload paths (./assets/hand/...) still resolve. The input file is not modified.

Resulting conventions (world frame = robot base frame):
  * /World has no offset; z is up, metres.
  * Robot root (base link origin) is the world origin, identity rotation.
    The bottom of the robot's base is 0.030 m above its origin, so the tabletop is at z = TABLETOP_Z.
  * Table and both floors are placed from the table's own collision box.
  * /World/HandFrame: unit scale, z up, origin on the tabletop under the hand's centre.
    Move the hand only by moving HandFrame. Paths should be expressed in HandFrame.
  * /World/so101_new_calib/gripper/tool_tip: the scalpel handle's far end (no blade in the scene).

Measured offsets come from scene_report.txt (Isaac Sim 6.2 assets, 2026-11-30).
"""
import sys
from pxr import Gf, Sdf, Usd, UsdGeom

# ---- measured from scene_report.txt (relative to each asset's own root, metres) -------------
BASE_BOTTOM_ABOVE_ROBOT_ROOT = 0.0299        # base collision min z (-0.285) - robot root z (-0.3149)
TABLE_TOP_BELOW_TABLE_ROOT = 0.0033          # collision cube top (-0.141) vs table root (-0.1377)
TABLE_HEIGHT = 1.0000                        # collision cube z extent (-1.141 .. -0.141)
TABLE_Y_EXTENT = (-0.4835, 0.7965)           # collision cube y range relative to table root
ROBOT_FOOTPRINT_Y_MAX = 0.0465               # base y max relative to robot root

# ---- layout choices (edit these) -------------------------------------------------------------
TABLETOP_Z = BASE_BOTTOM_ABOVE_ROBOT_ROOT    # robot base rests on the tabletop
EDGE_MARGIN = 0.010                          # robot base sits 1 cm inside the table's +y edge
TABLE_ROOT = Gf.Vec3d(0.0,
                      ROBOT_FOOTPRINT_Y_MAX + EDGE_MARGIN - TABLE_Y_EXTENT[1],
                      TABLETOP_Z + TABLE_TOP_BELOW_TABLE_ROOT)
FLOOR_Z = TABLE_ROOT[2] - TABLE_TOP_BELOW_TABLE_ROOT - TABLE_HEIGHT
HAND_CENTER_XY = (0.0, -0.21)                # ~0.16 m in front of the shoulder joint; check reach by jogging joints
TOOL_TIP_IN_GRIPPER = Gf.Vec3d(-0.0022, -0.0007, -0.1498)   # scalpel handle far end, gripper link frame


def set_translate(prim, v):
    """Set the translate op that already exists in the prim's op stack (keeps other ops)."""
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate and not op.IsInverseOp() and op.GetOpName() == "xformOp:translate":
            op.Set(Gf.Vec3d(*v))
            return
    raise RuntimeError(f"no xformOp:translate on {prim.GetPath()}")


def strip_xform(spec):
    """Remove locally authored transform properties from a prim spec (falls back to the asset's)."""
    for name in list(spec.properties.keys()):
        if name.startswith("xformOp") or name == "xformOpOrder":
            spec.RemoveProperty(spec.properties[name])


def remove_spec(layer, path):
    edit = Sdf.BatchNamespaceEdit()
    edit.Add(Sdf.Path(path), Sdf.Path.emptyPath)
    if not layer.Apply(edit):
        raise RuntimeError(f"could not remove {path}")


def main(src, dst):
    out = Sdf.Layer.CreateNew(dst)
    out.TransferContent(Sdf.Layer.FindOrOpen(src))
    stage = Usd.Stage.Open(out, load=Usd.Stage.LoadNone)   # payloads not needed for these edits
    stage.SetEditTarget(out)

    # 1. no whole-scene offset; robot base = world origin
    set_translate(stage.GetPrimAtPath("/World"), (0, 0, 0))
    set_translate(stage.GetPrimAtPath("/World/so101_new_calib"), (0, 0, 0))

    # 2. gripper: drop the saved link pose (physics places links from joint values);
    #    add a tool-tip marker at the scalpel's far end
    strip_xform(out.GetPrimAtPath("/World/so101_new_calib/gripper"))
    tip = UsdGeom.Xform.Define(stage, "/World/so101_new_calib/gripper/tool_tip")
    tip.AddTranslateOp().Set(TOOL_TIP_IN_GRIPPER)
    out.GetPrimAtPath("/World/so101_new_calib/gripper").specifier = Sdf.SpecifierOver  # Define() turned it into a def

    # 3. table: undo the edit inside the asset, place the whole table instead
    geom = out.GetPrimAtPath("/World/table/Visuals/TableGeom")
    if geom:
        strip_xform(geom)
        visuals = out.GetPrimAtPath("/World/table/Visuals")
        if not geom.properties and not geom.nameChildren:
            remove_spec(out, "/World/table/Visuals/TableGeom")
        if not visuals.properties and not visuals.nameChildren:
            remove_spec(out, "/World/table/Visuals")
    set_translate(stage.GetPrimAtPath("/World/table"), TABLE_ROOT)

    # 4. one floor: visible mesh and physics plane at the same height, under the table legs
    set_translate(stage.GetPrimAtPath("/World/GroundPlane"), (0, 0, FLOOR_Z))
    set_translate(stage.GetPrimAtPath("/World/GroundPlane/CollisionMesh"), (0, 0, 0))
    set_translate(stage.GetPrimAtPath("/World/GroundPlane/CollisionPlane"), (0, 0, 0))

    # 5. hand: put it under a clean HandFrame on the tabletop
    frame = UsdGeom.Xform.Define(stage, "/World/HandFrame")
    frame.AddTranslateOp().Set(Gf.Vec3d(HAND_CENTER_XY[0], HAND_CENTER_XY[1], TABLETOP_Z))
    Sdf.CopySpec(out, "/World/hand_base_mesh", out, "/World/HandFrame/hand_base_mesh")
    remove_spec(out, "/World/hand_base_mesh")
    stage = Usd.Stage.Open(out)                               # reload so the hand payload composes
    stage.SetEditTarget(out)
    hand = stage.GetPrimAtPath("/World/HandFrame/hand_base_mesh")
    set_translate(stage.GetPrimAtPath("/World/HandFrame/hand_base_mesh/hand_base_mesh"), (0, 0, 0))
    set_translate(hand, (0, 0, 0))
    # centre the hand on the frame origin in x/y and rest its lowest point on z = 0 (the tabletop)
    xc = UsdGeom.XformCache()
    T_frame_inv = xc.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/HandFrame")).GetInverse()
    lo, hi = [1e9] * 3, [-1e9] * 3
    for p in Usd.PrimRange(hand):
        if p.IsA(UsdGeom.Mesh):
            M = xc.GetLocalToWorldTransform(p) * T_frame_inv
            for q in UsdGeom.Mesh(p).GetPointsAttr().Get():
                v = M.Transform(Gf.Vec3d(q))
                lo = [min(a, b) for a, b in zip(lo, v)]
                hi = [max(a, b) for a, b in zip(hi, v)]
    set_translate(hand, (-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))

    out.Save()
    print(f"wrote {dst}")
    print(f"tabletop z = {TABLETOP_Z:.4f}, table root = {tuple(round(c, 4) for c in TABLE_ROOT)}, floor z = {FLOOR_Z:.4f}")
    print(f"HandFrame origin = ({HAND_CENTER_XY[0]}, {HAND_CENTER_XY[1]}, {TABLETOP_Z:.4f}); hand size = "
          f"{tuple(round(h - l, 4) for l, h in zip(lo, hi))}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
