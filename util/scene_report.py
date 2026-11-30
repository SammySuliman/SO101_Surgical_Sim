# scene_report.py
# Run inside Isaac Sim with so101_surgical_sim.usd open:
#   Window > Script Editor > paste (or File > Open) > Run
# Prints world-space bounding boxes and physics setup for the objects in the scene,
# so the table top, robot base and floor heights can be checked against each other.
# The same text is saved to scene_report.txt next to the open .usd file.
import os
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()
t = Usd.TimeCode.Default()
visual = UsdGeom.BBoxCache(t, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
everything = UsdGeom.BBoxCache(t, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                   UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
xforms = UsdGeom.XformCache(t)
lines = []


def out(*parts):
    text = " ".join(str(p) for p in parts)
    lines.append(text)
    print(text)


def fmt(v):
    return "(" + ", ".join(f"{x:+.3f}" for x in v) + ")"


def box(cache, prim):
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return "empty" if r.IsEmpty() else f"min {fmt(r.GetMin())}  max {fmt(r.GetMax())}"


out("stage upAxis", UsdGeom.GetStageUpAxis(stage), "| metersPerUnit", UsdGeom.GetStageMetersPerUnit(stage))

out("\n--- what you see (render geometry), world frame, metres ---")
for path in ["/World/table", "/World/so101_new_calib", "/World/HandFrame/hand_base_mesh",
             "/World/so101_new_calib/gripper/ScalpelMount", "/World/GroundPlane/CollisionMesh"]:
    prim = stage.GetPrimAtPath(path)
    out(f"{path}: {box(visual, prim) if prim else 'MISSING'}")

out("\n--- frame origins (world) ---")
for path in ["/World/so101_new_calib", "/World/table", "/World/HandFrame", "/World/so101_new_calib/gripper/tool_tip"]:
    prim = stage.GetPrimAtPath(path)
    out(f"{path:42s} {fmt(xforms.GetLocalToWorldTransform(prim).ExtractTranslation()) if prim else 'MISSING'}")

out("\n--- robot link origins ---")
for link in ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper"]:
    prim = stage.GetPrimAtPath(f"/World/so101_new_calib/{link}")
    if prim:
        out(f"{link:10s} {fmt(xforms.GetLocalToWorldTransform(prim).ExtractTranslation())}")

out("\n--- what physics sees (prims with collision / rigid body / articulation root) ---")
apis = (("collision", UsdPhysics.CollisionAPI), ("rigid_body", UsdPhysics.RigidBodyAPI),
        ("articulation_root", UsdPhysics.ArticulationRootAPI))
for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
    tags = [name for name, api in apis if prim.HasAPI(api)]
    if tags:
        out(f"{str(prim.GetPath()):70s} {','.join(tags):28s} {box(everything, prim)}")

report_path = os.path.join(os.path.dirname(stage.GetRootLayer().realPath) or os.path.expanduser("~"), "scene_report.txt")
with open(report_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print("\nSaved report to:", report_path)
