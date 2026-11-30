"""Open and run this file in Isaac Sim's Script Editor with the SO-101 stage open."""

import builtins
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import omni.ui as ui
from omni.kit.viewport.utility import get_active_viewport_and_window
from omni.ui import scene as sc
from pxr import Gf, Sdf, Usd, UsdGeom


FRAME = Sdf.Path("/World/HandFrame")
HAND = FRAME.AppendChild("hand_base_mesh")
CURVE = FRAME.AppendChild("SurfacePathPreview")
FORMAT = "so101.surface_path.v1"
WIDTH = 0.001
COLOR = (0.1, 0.95, 0.25)
EDITOR_KEY = "_so101_surface_path_editor"


def validate_points(values, closed):
    if type(closed) is not bool or not isinstance(values, list):
        raise ValueError("Expected a points array and a boolean closed flag.")
    points = []
    for row in values:
        if (not isinstance(row, list) or len(row) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)):
            raise ValueError("Each point must contain three finite numbers.")
        points.append(tuple(float(v) for v in row))
    if any(a == b for a, b in zip(points, points[1:])):
        raise ValueError("Consecutive points must be distinct.")
    if closed and (len(set(points)) < 3 or points[0] == points[-1]):
        raise ValueError("A closed loop needs three distinct points and no repeated endpoint.")
    return points


def world_to_hand(stage, position, time):
    frame = stage.GetPrimAtPath(FRAME)
    matrix = UsdGeom.XformCache(time).GetLocalToWorldTransform(frame)
    if abs(matrix.GetDeterminant()) < 1e-12:
        raise ValueError("The hand transform is singular.")
    return tuple(matrix.GetInverse().Transform(Gf.Vec3d(*position)))


def draw_preview(stage, layer, points, closed):
    with Usd.EditContext(stage, layer):
        stage.RemovePrim(CURVE)
        if not points:
            return
        if len(points) == 1:
            # BasisCurves requires at least two vertices.
            marker = UsdGeom.Sphere.Define(stage, CURVE)
            marker.CreateRadiusAttr(WIDTH / 2)
            marker.AddTranslateOp().Set(Gf.Vec3d(*points[0]))
            marker.CreateDisplayColorAttr([COLOR])
            return
        curve = UsdGeom.BasisCurves.Define(stage, CURVE)
        vertices = points + points[:1] if closed else points
        curve.CreateTypeAttr(UsdGeom.Tokens.linear)
        curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        curve.CreateCurveVertexCountsAttr([len(vertices)])
        curve.CreatePointsAttr(vertices)
        curve.CreateWidthsAttr([WIDTH])
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        curve.CreateDisplayColorAttr([COLOR])
        bounds = [
            Gf.Vec3f(*(selector(p[axis] for p in vertices) + margin for axis in range(3)))
            for selector, margin in ((min, -WIDTH / 2), (max, WIDTH / 2))
        ]
        curve.CreateExtentAttr(bounds)


class SurfacePathEditor:
    def __init__(self):
        self.viewport, viewport_window = get_active_viewport_and_window()
        self.stage = self.viewport.stage if self.viewport else None
        if (not self.stage or not self.stage.GetPrimAtPath(FRAME)
                or not self.stage.GetPrimAtPath(HAND)):
            raise RuntimeError("Open the SO-101 scene with the hand payload loaded first.")
        if not math.isclose(UsdGeom.GetStageMetersPerUnit(self.stage), 1.0):
            raise RuntimeError("The surface path editor expects a stage in metres.")
        if self.stage.GetPrimAtPath(CURVE):
            raise RuntimeError(f"The preview prim path is already in use: {CURVE}")

        self.points = []
        self.closed = False
        self.history = []
        self.pending = None
        self.is_open = True
        self.session = self.stage.GetSessionLayer()
        self.layer = Sdf.Layer.CreateAnonymous("surface_path_preview.usda")
        self.overlay = viewport_window.get_frame("so101.surface_path_editor")
        self.scene_view = None
        self.window = None
        try:
            self.session.subLayerPaths.insert(0, self.layer.identifier)
            with self.overlay:
                self.scene_view = sc.SceneView()
                with self.scene_view.scene:
                    self.screen = sc.Screen(gesture=sc.ClickGesture(
                        mouse_button=0, on_ended_fn=self.pick))
            self.viewport.add_scene_view(self.scene_view)
            self.window = ui.Window("SO-101 Surface Path", width=510, height=210)
            with self.window.frame:
                with ui.VStack(spacing=6):
                    self.enabled = ui.SimpleBoolModel(False)
                    with ui.HStack(height=24):
                        ui.CheckBox(self.enabled, width=24)
                        ui.Label("Draw with left clicks in the viewport")
                    with ui.HStack(height=26, spacing=4):
                        ui.Button("Undo", clicked_fn=self.undo)
                        ui.Button("Clear", clicked_fn=self.clear)
                        ui.Button("Close loop", clicked_fn=self.close_loop)
                    stage_file = self.stage.GetRootLayer().realPath
                    default = Path(stage_file).parent / "surface_path.json" if stage_file else ""
                    self.filename = ui.SimpleStringModel(str(default))
                    ui.StringField(self.filename, height=24)
                    with ui.HStack(height=26, spacing=4):
                        ui.Button("Save / Export JSON", clicked_fn=self.save)
                        ui.Button("Load JSON", clicked_fn=self.load)
                        ui.Button("Exit", clicked_fn=self.shutdown)
                    self.status = ui.Label("", word_wrap=True, height=0)
            self.enabled.add_value_changed_fn(self.toggle)
            self.toggle(self.enabled)
            self.window.set_visibility_changed_fn(self.visibility_changed)
        except Exception:
            self.shutdown()
            raise

    def visibility_changed(self, visible):
        if not visible and self.is_open:
            self.enabled.set_value(False)

    def report(self, message):
        mode = "closed" if self.closed else "open"
        self.status.text = f"{len(self.points)} points · {mode} | {message}"

    def toggle(self, model):
        self.pending = None
        self.overlay.visible = model.as_bool
        self.report("Click the visible hand to add a point." if model.as_bool
                    else "Drawing paused. Enable it when the hand is in view.")

    def pick(self, sender):
        if not self.is_open or not self.enabled.as_bool or self.viewport.stage != self.stage:
            return
        if self.closed:
            self.report("Undo closure or clear the path before adding points.")
            return
        if self.pending is not None:
            return
        pixel, inside = self.viewport.map_ndc_to_texture_pixel(sender.gesture_payload.mouse)
        if not inside:
            return
        if not self.stage.GetPrimAtPath(FRAME):
            self.report("HandFrame is missing.")
            return
        ticket = object()
        self.pending = ticket

        def complete(path, position, *_):
            if self.pending is not ticket:
                return
            self.pending = None
            if self.viewport.stage != self.stage or not self.stage.GetPrimAtPath(FRAME):
                self.report("The stage changed. Reopen the editor for the new stage.")
                return
            hit = self.stage.GetPrimAtPath(path) if path else None
            if not hit or not hit.GetPath().HasPrefix(HAND) or not hit.IsA(UsdGeom.Mesh):
                self.report("Click an exposed part of the hand mesh.")
                return
            try:
                point = world_to_hand(self.stage, position, self.viewport.time)
                if self.points and math.dist(self.points[-1], point) < 1e-6:
                    self.report("Point is too close to the previous one.")
                    return
                self.apply(self.points + [point], False, "Point added.")
            except Exception as error:
                self.report(f"Could not add point. {error}")

        try:
            self.viewport.request_query(pixel, complete, query_name="so101.surface_path_editor")
        except Exception as error:
            self.pending = None
            self.report(f"Viewport query failed. {error}")

    def apply(self, points, closed, message, remember=True):
        self.pending = None
        if self.viewport.stage != self.stage or not self.stage.GetPrimAtPath(FRAME):
            raise RuntimeError("Reopen the editor with the SO-101 stage active.")
        draw_preview(self.stage, self.layer, points, closed)
        if remember:
            self.history.append((self.points, self.closed))
        self.points, self.closed = points, closed
        self.report(message)

    def undo(self):
        self.pending = None
        if not self.history:
            self.report("No edits to undo.")
            return
        try:
            self.apply(*self.history[-1], "Undid the last edit.", remember=False)
            self.history.pop()
        except Exception as error:
            self.report(str(error))

    def clear(self):
        self.pending = None
        if self.points:
            try:
                self.apply([], False, "Path cleared.")
            except Exception as error:
                self.report(str(error))

    def close_loop(self):
        if self.closed:
            return
        self.pending = None
        points = self.points
        if len(points) > 1 and math.dist(points[0], points[-1]) < 1e-6:
            points = points[:-1]
        try:
            validate_points([list(point) for point in points], True)
            self.apply(points, True, "Loop closed.")
        except Exception as error:
            self.report(str(error))

    def file_path(self):
        value = self.filename.as_string.strip()
        if not value or Path(value).suffix.lower() != ".json":
            raise ValueError("Enter a path ending in .json.")
        return Path(value).expanduser().resolve()

    def save(self):
        temporary = None
        try:
            path = self.file_path()
            data = dict(format=FORMAT, frame=str(FRAME), units="m",
                        closed=self.closed, points=self.points)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                    delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.write("\n")
            temporary.replace(path)
            self.report(f"Saved {path.name}.")
        except (OSError, ValueError) as error:
            self.report(f"Save failed. {error}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load(self):
        self.pending = None
        try:
            path = self.file_path()
            data = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("format") != FORMAT
                    or data.get("frame") != str(FRAME) or data.get("units") != "m"):
                raise ValueError("Expected a SO-101 HandFrame path in metres.")
            points = validate_points(data.get("points"), data.get("closed"))
            self.apply(points, data["closed"], f"Loaded {path.name}.")
        except Exception as error:
            self.report(f"Load failed. {error}")

    def shutdown(self):
        self.is_open = False
        self.pending = None
        self.overlay.visible = False
        if self.scene_view is not None:
            try:
                self.viewport.remove_scene_view(self.scene_view)
            except ReferenceError:
                pass
            self.scene_view.scene.clear()
            self.overlay.clear()
        if self.layer.identifier in self.session.subLayerPaths:
            self.session.subLayerPaths.remove(self.layer.identifier)
        if self.window is not None:
            self.window.set_visibility_changed_fn(None)
            self.window.destroy()
            self.window = None
        if getattr(builtins, EDITOR_KEY, None) is self:
            delattr(builtins, EDITOR_KEY)


def start_editor():
    existing = getattr(builtins, EDITOR_KEY, None)
    if existing is not None:
        existing.shutdown()
    setattr(builtins, EDITOR_KEY, SurfacePathEditor())


start_editor()
