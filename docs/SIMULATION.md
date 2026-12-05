# Simulation setup

This document describes the current Isaac Sim scene, `so101_surgical_sim.usd`: the assets it uses, how each is placed, the coordinate frames, and the key positions and dimensions.

- **Isaac Sim version:** 6.2.0 (robot and table assets come from the `Isaac/6.2` asset path)
- **Where the numbers come from:**
  - Values for assets stored in this repo (hand, scalpel, placements) are read from the scene file.
  - Robot and table dimensions were measured in Isaac Sim with `util/scene_report.py`.
  - Robot joint limits and link offsets come from the SO-101 URDF ([TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), `Simulation/SO101/so101_new_calib.urdf`).
  - All distances are in metres unless stated otherwise.

---

## Contents

1. [Overview](#overview)
2. [Conventions](#conventions)
3. [Coordinate frames](#coordinate-frames)
4. [How transforms are stored in USD](#how-transforms-are-stored-in-usd)
5. [Scene hierarchy](#scene-hierarchy)
6. [Robot: SO-101](#robot-so-101)
7. [Scalpel and tool tip](#scalpel-and-tool-tip)
8. [Hand and HandFrame](#hand-and-handframe)
9. [Hand placement planner](#hand-placement-planner)
10. [Table](#table)
11. [Floor, physics and lighting](#floor-physics-and-lighting)
12. [Asset files](#asset-files)
13. [Incision path file](#incision-path-file)
14. [Checking the scene](#checking-the-scene)
15. [Working with the scene](#working-with-the-scene)
16. [Known limitations](#known-limitations)

---

## Overview

![Scene layout](figures/scene_layout.png)

*Figure 1: Current layout in the world frame. (a) Whole scene from the side. (b) Workspace from the side. (c) Workspace from above. The robot is drawn as its links' bounding boxes, in the pose it loads in before Play. When Play is pressed the arm moves to its joint values.*

The scene contains:

| Object | What it is | Where it comes from |
|---|---|---|
| **SO-101 arm** | 5-DoF arm plus gripper, fixed to the tabletop | NVIDIA asset server (`Isaac/Robots/RobotStudio/so101_new_calib`) |
| **Scalpel** | Handle only, held between the gripper jaws, moves with the gripper | `assets/hand/scalpel.usd` |
| **Hand** | Rigid visual mesh of a human hand lying on the tabletop | `assets/hand/hand_base_mesh.usd` |
| **Table** | Lab table; physics is a single box | NVIDIA asset server (`Isaac/Props/Mounts/SeattleLabTable`) |
| **Floor** | Visible grey plane plus infinite physics plane, at the bottom of the table legs | Defined in the scene file |
| **Light** | One distant light | Defined in the scene file |

The arm sits at the +y edge of the table and reaches toward −y. The hand lies in front of it with its fingers pointing away from the robot.

---

## Conventions

| Item | Value |
|---|---|
| Up axis | **+z** |
| Units | **metres** (`metersPerUnit = 1`) |
| World frame | **Identical to the robot base frame.** `/World` has no transform, and the robot root sits at the origin with no rotation. |
| Robot's forward direction (toward the hand) | **−y** |
| Default prim | `/World` |
| Timeline | 60 time codes per second (timeline only; physics settings are at their defaults) |

Because the world frame is the robot base frame, positions read from the simulator (tool tip, hand, path points) are already in the frame that forward kinematics and the controllers use. No extra transform is needed.

### Key heights

| Surface | World z |
|---|---|
| Robot base origin | 0.000 |
| Tabletop (top of the table's physics box) and bottom of the robot base | **0.030** (0.0299) |
| `HandFrame` origin | 0.030 |
| Top of the hand | 0.071 |
| Floor (visible and physics) | −0.970 |

The robot's base origin is **3 cm below the bottom of its base geometry**. That is how the asset is built. It's why the tabletop sits at z = 0.030 rather than 0.

---

## Coordinate frames

| Frame | USD prim | Origin (world) | Orientation | Purpose |
|---|---|---|---|---|
| **World / robot base** | `/World`, `/World/so101_new_calib` | (0, 0, 0) | z up | Reference frame for everything |
| **Gripper link** | `/World/so101_new_calib/gripper` | Set by the joints; ≈ (0.021, −0.278, 0.267) in the default pose | Set by the joints | The link that holds the scalpel |
| **Jaw centre** | not a prim; URDF `gripper_frame_link` | (−0.0079, −0.0002, −0.0981) in the gripper link frame | Same as gripper link | Point between the jaws |
| **Tool tip** | `/World/so101_new_calib/gripper/tool_tip` | (−0.0022, −0.0007, −0.1498) in the gripper link frame | Same as gripper link | Cutting point: the far end of the scalpel handle |
| **HandFrame** | `/World/HandFrame` | (0, −0.210, 0.0299) | Same as world (no rotation, scale 1) | Frame the hand lives in; incision paths should be expressed here |
| **Table root** | `/World/table` | (0, −0.740, 0.0332) | Same as world | Origin of the table asset; 3.3 mm above the tabletop |

To convert a point from `HandFrame` to world, add the HandFrame origin, because the frame has no rotation or scale:

$$p^{W} = p^{H} + (0,\,-0.210,\,0.0299)$$

To get the tool tip in world, chain the gripper link's pose with the tool tip offset:

$$p^{W}_{\text{tip}} = T^{W}_{\text{gripper}}(q)\;\begin{bmatrix}-0.0022\\-0.0007\\-0.1498\\1\end{bmatrix}$$

Here $T^{W}_{\text{gripper}}(q)$ is the gripper link's pose from forward kinematics at joint angles $q$. In Isaac Sim you can also read the world pose of the `tool_tip` prim directly.

---

## How transforms are stored in USD

Every prim stores a list of transform operations (`xformOp:translate`, `xformOp:orient`, `xformOp:scale`, …) in the order given by `xformOpOrder`. The prim's local transform is the product of these operations in list order:

$$T_{\text{local}} = T_{\text{op}_1}\,T_{\text{op}_2}\cdots T_{\text{op}_n}$$

A point is transformed by the **last** operation first. A prim's world transform is the product of the local transforms of all its ancestors, from `/World` down to the prim.

### Unit conversion operations (`unitsResolve`)

The hand and scalpel files were authored **Y-up in centimetres**, but the scene is **Z-up in metres**. When such a file is brought into the scene, Isaac Sim adds two operations to the prim that loads it:

- `xformOp:rotateX:unitsResolve = 90`: turns Y-up into Z-up.
- `xformOp:scale:unitsResolve = 0.01`: turns centimetres into metres.

These are correct and should be left alone.

### Worked example: the hand

`/World/HandFrame/hand_base_mesh` has

```
xformOpOrder = [translate, orient, scale, rotateX:unitsResolve, scale:unitsResolve]
translate = (-0.0034, 0.1860, -0.0076)   orient = identity   scale = 1303
rotateX:unitsResolve = 90°               scale:unitsResolve = 0.01
```

so a vertex $p$ from the hand file reaches the world as

$$p^{W} = T_{\text{HandFrame}}\;T_{(-0.0034,\,0.1860,\,-0.0076)}\;S_{1303}\;R_X(90^\circ)\;S_{0.01}\;p$$

Reading right to left, the vertex is:

1. converted from centimetres to metres;
2. rotated to Z-up;
3. scaled by 1303, because the source mesh is extremely small;
4. shifted so the hand is centred on `HandFrame`;
5. placed by `HandFrame` itself.

The net scale is 1303 × 0.01 = **13.03**. Because of this, the inner prim `/World/HandFrame/hand_base_mesh/hand_base_mesh` sits inside the ×13.03 scaling: moving it by 1 mm moves the hand by 13 mm. Its translate is zero and should stay that way. **Move the hand only by moving `HandFrame`.**

---

## Scene hierarchy

![Scene hierarchy](figures/frame_tree.png)

*Figure 2: Prim hierarchy. Each box is a prim and the transform shown is relative to its parent.*

| Prim | Type | Local transform | Notes |
|---|---|---|---|
| `/World` | Xform | identity | Default prim |
| `/World/GroundPlane` | Xform | T = (0, 0, −0.9701) | Floor group |
| `…/GroundPlane/CollisionMesh` | Mesh | identity | **Visible** grey 50 × 50 m plane. Has **no** collision, despite its name. |
| `…/GroundPlane/CollisionPlane` | Plane | identity | **Physics** floor: infinite plane with `PhysicsCollisionAPI`, hidden (`purpose = guide`) |
| `/World/so101_new_calib` | (from payload) | identity | Robot root; payload from the NVIDIA asset server |
| `…/so101_new_calib/<links>` | rigid bodies | set by joints | `base`, `shoulder`, `upper_arm`, `lower_arm`, `wrist`, `gripper`, `moving_jaw_so101_v1` |
| `…/so101_new_calib/joints/*` | revolute joints | — | Initial positions and velocities 0 |
| `…/so101_new_calib/root_joint` | joint | — | Articulation root |
| `…/gripper/ScalpelMount` | Xform | T = (0.0019, 0, 0) | Holder for the scalpel |
| `…/ScalpelMount/scalpel` | (from payload) | see [Scalpel](#scalpel-and-tool-tip) | `assets/hand/scalpel.usd`; rigid-body schemas removed |
| `…/gripper/tool_tip` | Xform | T = (−0.0022, −0.0007, −0.1498) | Tool tip marker |
| `/World/table` | (from payload) | T = (0, −0.740, 0.0332) | SeattleLabTable from the NVIDIA asset server |
| `/World/HandFrame` | Xform | T = (0, −0.210, 0.0299) | Hand frame on the tabletop |
| `…/HandFrame/hand_base_mesh` | (from payload) | see [worked example](#worked-example-the-hand) | `assets/hand/hand_base_mesh.usd` |
| `/Environment/defaultLight` | DistantLight | rotation only | Scene light |
| `/PhysicsScene` | PhysicsScene | — | `PhysxSceneAPI` and `NewtonSceneAPI` applied, no settings authored |
| `/Render`, `/OmniverseKit_*` | — | — | Render settings and viewport cameras (created by Isaac Sim) |

A **payload** is a reference to another file that is loaded into the scene at that prim. The scene file only stores the payload's placement and any local overrides on top of it.

---

## Robot: SO-101

**Source:** `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Robots/RobotStudio/so101_new_calib/so101_new_calib.usd`. This is NVIDIA's Isaac Sim version of TheRobotStudio's SO-101 ("new calibration" variant). It is loaded at runtime and not stored in the repo.

### Placement

- The root is at the world origin with no rotation.
- The base rests on the tabletop. The bottom of the base is at z = 0.030, and its back (+y) edge is 1 cm inside the table's +y edge.
- Base footprint (world): x ∈ [−0.034, 0.077], y ∈ [−0.048, 0.047].
- `root_joint` carries the articulation root. In Isaac Sim's imported robots this is the joint that fixes the base to the world, so the base should not move when physics runs.

### Links

Each link is a rigid body with its own collision meshes (`<link>/collisions/<part>/mesh`):

| Link prim | Collision parts |
|---|---|
| `base` | `base_so101_v2`, `base_motor_holder_so101_v1`, `sts3215_03a_v1`, `waveshare_mounting_plate_so101_v2` |
| `shoulder` | `rotation_pitch_so101_v1`, `motor_holder_so101_base_v1`, `sts3215_03a_v1` |
| `upper_arm` | `upper_arm_so101_v1`, `sts3215_03a_v1` |
| `lower_arm` | `under_arm_so101_v1`, `motor_holder_so101_wrist_v1`, `sts3215_03a_v1` |
| `wrist` | `wrist_roll_pitch_so101_v2`, `sts3215_03a_no_horn_v1` |
| `gripper` | `wrist_roll_follower_so101_v1`, `sts3215_03a_v1` |
| `moving_jaw_so101_v1` | `moving_jaw_so101_v1` |

Link prims are **siblings** under the robot root, not nested inside each other. Each link's pose comes from the joints, not from the prim hierarchy.

### Joints

All joints are revolute, and their initial positions are 0 rad. The limits below are from the SO-101 URDF; confirm them in Isaac Sim's joint properties if precision matters.

| Joint | Connects | Lower limit | Upper limit |
|---|---|---|---|
| `shoulder_pan` | base → shoulder | −1.920 rad (−110.0°) | +1.920 rad (+110.0°) |
| `shoulder_lift` | shoulder → upper_arm | −1.745 rad (−100.0°) | +1.745 rad (+100.0°) |
| `elbow_flex` | upper_arm → lower_arm | −1.690 rad (−96.8°) | +1.690 rad (+96.8°) |
| `wrist_flex` | lower_arm → wrist | −1.658 rad (−95.0°) | +1.658 rad (+95.0°) |
| `wrist_roll` | wrist → gripper | −2.744 rad (−157.2°) | +2.841 rad (+162.8°) |
| `gripper` | gripper → moving jaw | −0.175 rad (−10.0°) | +1.745 rad (+100.0°) |

### Link offsets (distance between consecutive joint axes)

| From → to | Length |
|---|---|
| `shoulder_lift` → `elbow_flex` (upper arm) | 0.116 |
| `elbow_flex` → `wrist_flex` (lower arm) | 0.135 |
| `wrist_flex` → `wrist_roll` | 0.064 |
| gripper link origin → jaw centre | 0.098 |
| gripper link origin → `tool_tip` | 0.150 |

These match the link origins measured in Isaac Sim to within 1 mm. The exception is base → shoulder, which measures 0.100 m in Isaac Sim against 0.074 m in the URDF, because the Isaac asset's base origin is 3 cm lower than the URDF's `base_link`.

### Default pose (before Play)

The robot loads with its links at the asset's stored pose: the upper arm points up and the forearm reaches horizontally toward −y, above the hand. The measured link origins in the world/base frame (±1 mm) are:

| Link | Origin |
|---|---|
| `base` | (0.000, 0.000, 0.000) |
| `shoulder` | (0.021, −0.024, 0.095) |
| `upper_arm` (shoulder_lift axis) | (0.003, −0.054, 0.149) |
| `lower_arm` (elbow axis) | (0.003, −0.082, 0.262) |
| `wrist` (wrist_flex axis) | (0.003, −0.217, 0.267) |
| `gripper` | (0.021, −0.278, 0.267) |
| `tool_tip` | ≈ (0.020, −0.427, 0.265) |

The `gripper` and `tool_tip` values are the least certain; confirm them with `util/scene_report.py`. When Play is pressed, physics places the links according to the joint values (all 0), so the arm may move away from this pose.

---

## Scalpel and tool tip

![Scalpel in the gripper link frame](figures/gripper_tool.png)

*Figure 3: The scalpel handle, jaw centre and tool tip in the gripper link frame.*

**Attachment.** The scalpel is a child of the gripper link (`gripper/ScalpelMount/scalpel`), with its rigid-body schemas removed. It is not a separate physics object. It moves rigidly with the gripper link, it has **no collision**, and it adds no mass.

**Geometry in the gripper link frame:**

| Item | Value |
|---|---|
| Handle axis | along the gripper link's **−z** axis |
| Handle extent | z from −0.043 to −0.150 (length **0.107**) |
| Jaw centre (URDF `gripper_frame_link`) | (−0.0079, −0.0002, −0.0981) |
| Tool tip (`tool_tip` prim) | (−0.0022, −0.0007, −0.1498), the far end of the handle, **5.2 cm** past the jaw centre |

The handle's middle sits between the jaws, so its near half runs back toward the wrist.

**Transform chain** from the gripper link to the handle mesh:

```
gripper (link)
└─ ScalpelMount           translate (0.0019, 0, 0)
   └─ scalpel             translate (-0.0052, -0.0010, -0.0503), orient q = (0.5, 0.5, 0.5, 0.5)
                          + rotateX:unitsResolve 90°, scale:unitsResolve 0.01
      └─ scalpel (Xform)  identity
         └─ mesh___________________Scalp_0   (the handle; local override:)
                          translate (-0.030, 0.179, 5.057) cm, orient ≈ 90° about x, scale 5
```

**Meshes in the scalpel file.** The file contains five meshes. Only the handle is active in the scene:

| Mesh | What it is | In the scene |
|---|---|---|
| `mesh___________________Scalp_0` | Handle (the underscores replaced a non-Latin name in the source OBJ) | **active**, scaled ×5 |
| `mesh_0_Scalp_0` | Blade mounted on the end of the handle | inactive |
| `mesh_1_Scalp_0`, `mesh_2_Scalp_0`, `mesh_5_Scalp_0` | Spare blades laid out beside the handle | inactive |

The blades are not scaled with the handle. Each would be about 6 mm long and sit inside the gripper, which is why they are switched off. **The scene therefore has no blade, and `tool_tip` is the cutting point.**

---

## Hand and HandFrame

![Hand in HandFrame](figures/hand_frame.png)

*Figure 4: The hand in `HandFrame` coordinates. Colour is height above the tabletop.*

**HandFrame** (`/World/HandFrame`) is a plain Xform and the hand is a child of it. Its pose is set by the hand placement planner (see [Hand placement planner](#hand-placement-planner)) and written as a single `xformOp:transform` (4×4, rotation and translation, scale 1) by `util/apply_placement.py`. The current scene uses `util/mpcc_data/placement_current.json`:

| | Value |
|---|---|
| Position (world, m) | (0.0345, −0.3627, 0.0774) |
| Rotation | yaw −90°, pitch 7°, roll −80° (R = Rz·Rx·Ry): the hand lies on its side |
| Quaternion (w, x, y, z) | (0.51292, −0.42060, −0.48674, −0.56841) |
| Support | the hand's lowest point rests on the tabletop (0.000 mm); the forearm needs a 41 mm support |

The original pose (origin (0, −0.210, 0.0299), no rotation) is the "baseline" in the placement JSON. On that pose the blade cannot stay square to the skin (42° bevel). The legacy RL task and the old MPCC warm start still use it.

The tables below give the hand **inside** HandFrame. They do not depend on the placement.

- **To move the hand,** move `HandFrame`.
- **Express incision paths in `HandFrame`,** so they move with the hand.

**Placement of the hand inside HandFrame:**

| Item | Value (HandFrame coordinates) |
|---|---|
| Size | 0.091 (x) × 0.185 (y) × 0.041 (z) |
| Bounding box | x ∈ [−0.0455, 0.0455], y ∈ [−0.0924, 0.0924], z ∈ [0, 0.0409] |
| Orientation | fingertips toward **−y** (away from the robot); cut-off wrist end toward **+y** (toward the robot); thumb on the **−x** side |
| Lowest point | thumb tip, at z = 0 (touching the tabletop) |
| Heights of other parts above the tabletop | palm underside ≈ 5.5 mm · wrist end ≈ 10 mm · four fingers ≈ 17 mm |

With the current placement the hand occupies x ∈ [−0.059, 0.124], y ∈ [−0.356, −0.323], z ∈ [0.030, 0.119] in world coordinates. In the original unrotated pose it occupied x ∈ [−0.046, 0.046], y ∈ [−0.302, −0.118], z ∈ [0.030, 0.071].

**Physics.** The hand has no collision and no rigid body. It never moves, and nothing in the simulation can touch it. Contact and cutting depth have to be computed geometrically, for example from the scalpel tip's position relative to the hand surface.

**Mesh.** The hand is one skin surface with 336,060 vertices and about 500,000 triangles. It is split into six meshes, `CL_Body3_10_CL_Body3_10_0` … `_0_5`, each with at most 65,533 vertices. The split comes from the source OBJ. All six pieces span the whole hand; they are **not** anatomical layers. All six use one grey OmniPBR material (`/World/Looks/CL_Body3_10`, diffuse 0.735).

---

## Hand placement planner

`util/plan_placement.py` takes an incision contour (JSON, in HandFrame) and returns the best physically sensible HandFrame pose for the agreed cut. It needs only numpy and scipy:

```
python util/plan_placement.py util/mpcc_data/surface_path_drag_refit.json --out util/mpcc_data/placement_current.json
python util/apply_placement.py util/mpcc_data/placement_current.json --in-place     # writes HandFrame into the scene
python util/prepare_contour.py <contour.json>                                      # plan + apply + RL data, in one go
```

**The cut.** The cut is two strokes, both from apex A to apex B, one along each side of the closed contour. Along each stroke:
- the blade is square to the skin, with bevel ≤ 10°;
- the edge leads, with edge yaw ≤ 10° from the direction of travel;
- the handle leans ≤ 30° along the direction of travel.

The tip is on the contour to within 0.1 mm at every sample. The apexes are chosen so the two strokes turn through similar amounts.

**Blade model** (`util/blade_frame.py`). The handle axis is h = gripper −z. The edge is e = gripper·(cos c, sin c, 0), where c, the blade mounting angle, is chosen by the planner. The skin normal is n, the travel heading t is a chord over a 5 mm window (the drawn contour is jittery), and b = n × t. From these:
- bevel = asin(h·b);
- lean = asin(h·t);
- edge yaw = the in-plane angle of e from t.

The kinematics come from the SO-101 URDF (`util/so101_urdf/`). They are exact against the USD/PhysX articulation, with the base and gripper offsets given in `blade_frame.py`; `util/tests` checks this.

**Placement rules.**
1. The hand may have any rotation and sit anywhere on the table.
2. The hand's lowest point rests on the tabletop or on a support ≤ 76.2 mm high.
3. The forearm, modelled as a capsule of radius 30 mm and length 250 mm from the wrist end, and the hand must not intersect the robot at any configuration along the strokes. Clearance is checked against voxelised robot links and the scalpel handle.
4. The hand is rigid.

**Search.**
1. An orientation screen over 3,024 rotations, with a support check.
2. A reach screen with closed-form planar IK for the three parallel joints.
3. Pointwise IK at 36 contour points.
4. Local refinement.
5. Continuation of the full strokes with task-priority IK: position first, then orientation in the 2-D null space, with joint-limit and continuity terms. This runs over 3 apex choices × both directions, followed by a clearance check.
6. Stroke-level refinement.

It takes about 2 minutes on one CPU core.

**Output** (`so101.hand_placement.v1`) has these fields:
- `hand_frame`: position, quaternion, Euler angles and 4×4 matrix;
- `support`: hand and forearm support heights;
- `apex` and `blade.mounting_angle_deg`;
- `strokes`: per stroke, the starting joints and a full joint trajectory with bevel, lean and edge yaw per sample;
- `clearance`, `alternatives`, and `baseline_current_scene` (the old pose, evaluated).

The planner exits with status 2 and lists the violations if nothing feasible is found.

**Current contour.**

| Metric | Stroke 1 | Stroke 2 |
|---|---|---|
| Length | 45.8 mm | 45.8 mm |
| Bevel max / mean | 7.5° / 1.2° | 8.2° / 2.0° |
| Lean max | 11.1° | 10.6° |
| Edge yaw max | 0.19° | 0.22° |
| Smallest joint-limit margin | 20.5° | 18.6° |

Clearance: hand 12.4 mm, forearm 42.3 mm, tabletop 18.8 mm.

**Check in Isaac Sim.** `python util/check_placement_in_isaac.py` puts the PhysX articulation at each stroke's starting joints. It checks the tool tip against the planner's FK and against apex A (< 1 mm) and prints bevel, lean and edge yaw.

**Limitation: 5 DoF.** `shoulder_lift`, `elbow_flex` and `wrist_flex` are parallel, so the handle always lies in the vertical plane through the pan axis (within 0.18 mm). For a given tip position only one orientation DoF is free (the pitch in that plane) besides `wrist_roll`. A square blade along a curved contour therefore needs `wrist_roll` to sweep about 180° per stroke, and bevel can be held only within a few degrees, not exactly. This is why the hand's placement matters so much, and why the planner searches the hand pose rather than the robot's.

---

## Table

**Source:** `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Props/Mounts/SeattleLabTable/table.usd`, loaded at runtime. The scene does not change anything inside the asset.

| Item | Value |
|---|---|
| Root (`/World/table`) | (0, −0.740, 0.0332), no rotation, scale 1 |
| Physics shape | `Collisions/Cube`, a static box collider (no rigid body) |
| Physics box size | 0.910 (x) × 1.280 (y) × 1.000 (z) |
| Physics box in world | x ∈ [−0.455, 0.455], y ∈ [−1.224, 0.056], z ∈ [−0.970, 0.030] |
| Tabletop | z = 0.030, which is 3.3 mm below the table root |
| Table origin relative to the box | 0.455 from each x side; 0.484 from the −y edge, 0.796 from the +y edge |
| Visible geometry | `Visuals/TableGeom`, as shipped with the asset |

---

## Floor, physics and lighting

**Floor.** `/World/GroundPlane` is at z = −0.970, the bottom of the table's physics box. It has two children at the same height:
- `CollisionMesh`: the visible 50 × 50 m grey square, with no collision;
- `CollisionPlane`: the physics floor, an infinite plane, hidden.

**Physics scene.** `/PhysicsScene` has `PhysxSceneAPI` and `NewtonSceneAPI` applied, but no settings authored. Gravity, time step and solver settings are Isaac Sim's defaults.

**Physics objects in the scene:**

| Object | Rigid body | Collision |
|---|---|---|
| Robot links | yes (articulation, base fixed) | yes, per link |
| Table | no (static) | yes, one box |
| Floor | no (static) | yes, infinite plane |
| Hand | no | **no** |
| Scalpel | no (part of the gripper's hierarchy) | **no** |

**Lighting.** `/Environment/defaultLight` is a DistantLight: intensity 3000, exposure 1.5, angle 1°, rotated by the quaternion (0.653, 0.271, 0.271, 0.653).

---

## Asset files

| File | Format | Authored as | Contents | Used by the scene |
|---|---|---|---|---|
| `so101_surgical_sim.usd` | USD (binary) | Z-up, metres | The scene described in this document | **Open this file** |
| `assets/hand/hand_base_mesh.usd` | USD (binary), 24.8 MB | **Y-up, centimetres** | `/World/hand_base_mesh` with 6 meshes; material `/World/Looks/CL_Body3_10`. Native size only 0.0070 × 0.0031 × 0.0142 units, hence the ×1303 scale in the scene. | Yes, payload under `HandFrame` |
| `assets/hand/hand_base_mesh.obj` | OBJ, 85.7 MB | — | Source mesh (6 objects, 336,060 vertices, 499,996 faces) | No; source for the .usd |
| `assets/hand/hand_base_mesh.mtl` | MTL | — | One grey diffuse material for the OBJ | No |
| `assets/hand/scalpel.usd` | USD (binary), 116 KB | **Y-up, centimetres** | `/World/scalpel` with 5 meshes (handle + 4 blades); white OmniPBR material `/World/Looks/Scalp` | Yes, payload under the gripper |
| `assets/hand/scalpel.obj` | OBJ | — | Source mesh (5 objects, 1,853 vertices) | No |
| `assets/hand/scalpel.mtl` | MTL | — | Material; refers to `Scalp.png`, `metalnessMap1.png`, `normalMap1.png`, which are **not in the repo**, so the scalpel renders plain white | No |
| `assets/Hand.usd` | USD (binary) | Y-up, centimetres | A different, low-poly hand (4,039 vertices) | **No** |
| `assets/Hand.obj` | OBJ | — | Source of `Hand.usd`; refers to a `Hand.mtl` that is not in the repo | No |
| `surface_path.npy` | NumPy array | metres | Incision path, see below | No (data file) |

The robot and table are **not** in the repo; see [Robot](#robot-so-101) and [Table](#table) for their sources.

**Utility scripts** (in `util/`):

| Script | Run it | What it does |
|---|---|---|
| `scene_report.py` | Inside Isaac Sim (Window → Script Editor) with the scene open | Prints and saves (`scene_report.txt`, next to the scene) the world-space boxes of the table, robot, hand, scalpel and floor, the main frame origins, the robot link origins, and every prim with collision, rigid body or articulation root |
| `clean_scene.py` | Any Python with `usd-core` | The script that produced the current layout. It documents the measured offsets used for placement. |

---

## Incision path file

`surface_path.npy` is a `(120, 3)` float64 array: a closed, roughly elliptical loop about 50 × 24 mm, with a perimeter of 0.119 m and point spacing of 0.6–1.3 mm. The points are nearly coplanar (within 0.8 mm of a plane).

**It is expressed in an older world frame and does not line up with the hand in the current scene.** Treat it as an example of the data format only. New paths should be generated in `HandFrame` coordinates.

---

## Checking the scene

Run `util/scene_report.py` in Isaac Sim (see the [README](../README.md#running-the-simulation)). With the scene as described here, the report should show approximately:

| Report line | Expected |
|---|---|
| `/World/HandFrame/hand_base_mesh` | min (−0.046, −0.302, 0.030), max (0.046, −0.118, 0.071) |
| `/World/table` (visible geometry) | close to the physics box below |
| `/World/table/Collisions/Cube` | min (−0.455, −1.224, −0.970), max (0.455, 0.056, 0.030) |
| `/World/so101_new_calib/base` (rigid body) | min (−0.034, −0.048, 0.030), max (0.077, 0.047, 0.102) |
| `/World/GroundPlane/CollisionMesh` and `CollisionPlane` | z = −0.970 |
| Frame origin `/World/so101_new_calib` | (0, 0, 0) |
| Frame origin `/World/table` | (0, −0.740, 0.033) |
| Frame origin `/World/HandFrame` | (0, −0.210, 0.030) |
| Frame origin `…/gripper/tool_tip` | ≈ (0.020, −0.427, 0.265) before Play |
| Robot link origins (`base` … `gripper`) | see [Default pose](#default-pose-before-play) |

**Also check by eye:**
- The visible table should coincide with its physics box: top at z = 0.030, footprint as above.
- On Play, the base should stay put, and no link should start inside the table.

---

## Working with the scene

- **Moving the hand:** change the translate (or add a rotation) on `/World/HandFrame`. Leave the hand prim and its inner prim alone.
- **Moving the robot:** keep the robot root at the origin, so the world frame stays the robot base frame. Move the table and `HandFrame` instead.
- **Tabletop height:** z = 0.030. Objects placed on the table should have their lowest point there.
- **Adding objects:** put them under `/World`, in metres, z up. Assets authored in other units get `unitsResolve` operations added automatically; don't remove them.
- **Paths and targets:** define them in `HandFrame`. Convert to world (= robot base) by adding the HandFrame origin.
- **Robot pose:** set joint positions (or drive targets) rather than dragging link prims in the viewport. Dragging a link writes a pose that physics overrides when Play is pressed.
- **Saving:** Isaac Sim writes changes into `so101_surgical_sim.usd` on File → Save. Re-run `util/scene_report.py` after layout changes and update this document if anything moves.

---

## Known limitations

- **No blade.** The scalpel is only its handle, and `tool_tip` marks the handle's far end.
- **Hand is a rigid visual mesh.** It has no collision and no skin or tissue layers. Cutting must be modelled geometrically.
- **Hand contact.** In the planned pose the hand rests on its lowest point and the forearm on a notional support (41 mm); neither support is modelled in the scene.
- **5-DoF arm.** The blade cannot be held exactly square along a curved contour (see [Hand placement planner](#hand-placement-planner)).
- **Hand mesh is heavy** (about 500k triangles). It isn't suitable as a collision shape without simplification.
- **`surface_path.npy`** does not line up with the current hand placement.
- **Reach** is now checked by the placement planner (offline URDF kinematics) and, in Isaac Sim, by `util/check_placement_in_isaac.py`.
- **Physics settings** are Isaac Sim defaults; nothing has been tuned.
