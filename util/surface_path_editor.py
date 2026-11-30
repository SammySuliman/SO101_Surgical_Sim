"""Open and run this file in Isaac Sim's Script Editor with the SO-101 stage open."""

import asyncio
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
FORMAT = "so101.surface_path.v2"
LEGACY_FORMAT = "so101.surface_path.v1"
DEFAULT_TOLERANCE_MM = 0.25
PIXEL_SPACING = 3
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


def segment_distance(point, start, end):
    direction = tuple(b - a for a, b in zip(start, end))
    length_sq = sum(v * v for v in direction)
    if length_sq == 0:
        return math.dist(point, start)
    fraction = sum((p - a) * v for p, a, v in zip(point, start, direction)) / length_sq
    fraction = min(1.0, max(0.0, fraction))
    return math.dist(point, tuple(a + fraction * v for a, v in zip(start, direction)))


def simplify_open(points, tolerance):
    if len(points) <= 2:
        return points[:]
    kept = {0, len(points) - 1}
    spans = [(0, len(points) - 1)]
    while spans:
        start, end = spans.pop()
        if end - start <= 1:
            continue
        distance, index = max(
            (segment_distance(points[i], points[start], points[end]), i)
            for i in range(start + 1, end)
        )
        if distance > tolerance:
            kept.add(index)
            spans.extend([(start, index), (index, end)])
    return [points[i] for i in sorted(kept)]


def simplify_stroke(points, closed, tolerance):
    if not closed:
        return simplify_open(points, tolerance)
    # Split the ring into two open spans with distinct endpoints.
    opposite = max(range(1, len(points)), key=lambda i: math.dist(points[0], points[i]))
    first = simplify_open(points[:opposite + 1], tolerance)
    second = simplify_open(points[opposite:] + points[:1], tolerance)
    reduced = first[:-1] + second[:-1]
    if len(set(reduced)) >= 3:
        return reduced
    # Keep the input ring if the tolerance would collapse it below three anchors.
    return points[:]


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
        markers = UsdGeom.Points.Define(stage, CURVE.AppendChild("KeyPoints"))
        markers.CreatePointsAttr(points)
        markers.CreateWidthsAttr([WIDTH * 1.8])
        markers.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        markers.CreateDisplayColorAttr([(1.0, 0.65, 0.1)])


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

        self.raw_points = []
        self.points = []
        self.tolerance_mm = DEFAULT_TOLERANCE_MM
        self.closed = False
        self.history = []
        self.stroke = None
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
                    # SceneView lines are separate from the USD geometry queried by picking.
                    self.live_preview = sc.Transform()
                    self.screen = sc.Screen(gesture=sc.DragGesture(
                        mouse_button=0, on_began_fn=self.begin_stroke,
                        on_changed_fn=self.sample_stroke, on_ended_fn=self.end_stroke))
            self.viewport.add_scene_view(self.scene_view)
            self.window = ui.Window("SO-101 Surface Path", width=510, height=245)
            with self.window.frame:
                with ui.VStack(spacing=6):
                    self.enabled = ui.SimpleBoolModel(False)
                    with ui.HStack(height=24):
                        ui.CheckBox(self.enabled, width=24)
                        ui.Label("Draw by dragging with the left mouse button")
                    with ui.HStack(height=26, spacing=4):
                        ui.Button("Undo", clicked_fn=self.undo)
                        ui.Button("Clear", clicked_fn=self.clear)
                        ui.Button("Close loop", clicked_fn=self.close_loop)
                    with ui.HStack(height=26, spacing=4):
                        ui.Label("Simplify tolerance (mm)")
                        self.tolerance = ui.SimpleStringModel(str(self.tolerance_mm))
                        ui.StringField(self.tolerance, width=80)
                        ui.Button("Re-simplify", clicked_fn=self.resimplify)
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
        self.status.text = (
            f"{len(self.raw_points)} samples · {len(self.points)} key points · {mode} | {message}"
        )

    def toggle(self, model):
        self.cancel_stroke()
        self.overlay.visible = model.as_bool
        self.report("Drag across the visible hand to draw a stroke." if model.as_bool
                    else "Drawing paused.")

    def cancel_stroke(self):
        if self.stroke is None:
            return
        self.stroke = None
        self.live_preview.clear()
        if self.viewport.stage == self.stage and self.stage.GetPrimAtPath(FRAME):
            draw_preview(self.stage, self.layer, self.points, self.closed)

    def begin_stroke(self, sender):
        if (not self.is_open or not self.enabled.as_bool or self.viewport.stage != self.stage
                or not self.stage.GetPrimAtPath(FRAME)):
            return
        self.cancel_stroke()
        self.stroke = dict(samples={}, pending=0, ended=False, last_pixel=None, missed=False,
                           preview_hits={}, preview_index=0, preview_point=None, preview_lines=[])
        draw_preview(self.stage, self.layer, [], False)
        self.report("Drawing. Release to simplify the stroke.")
        self.sample_stroke(sender)

    def sample_stroke(self, sender, final=False):
        stroke = self.stroke
        if stroke is None or stroke["ended"] or stroke["missed"]:
            return
        pixel, inside = self.viewport.map_ndc_to_texture_pixel(sender.gesture_payload.mouse)
        if not inside:
            stroke["missed"] = True
            return
        pixel = tuple(pixel)
        previous = stroke["last_pixel"]
        if previous is not None and (pixel == previous or
                                     (not final and math.dist(previous, pixel) < PIXEL_SPACING)):
            return
        stroke["last_pixel"] = pixel
        index = len(stroke["samples"])
        stroke["samples"][index] = None
        stroke["pending"] += 1

        def complete(path, position, *_):
            if self.stroke is not stroke:
                return
            try:
                if self.viewport.stage != self.stage or not self.stage.GetPrimAtPath(FRAME):
                    raise RuntimeError("The stage changed.")
                hit = self.stage.GetPrimAtPath(path) if path else None
                if hit and hit.GetPath().HasPrefix(HAND) and hit.IsA(UsdGeom.Mesh):
                    stroke["samples"][index] = world_to_hand(self.stage, position, self.viewport.time)
                    stroke["preview_hits"][index] = tuple(position)
                else:
                    stroke["missed"] = True
            except Exception:
                stroke["missed"] = True
            stroke["pending"] -= 1
            self.extend_live_preview(stroke)
            self.finish_stroke(stroke)

        try:
            self.viewport.request_query(pixel, complete,
                                        query_name=f"so101.stroke.{id(stroke)}.{index}")
        except Exception:
            stroke["missed"] = True
            stroke["pending"] -= 1

    def extend_live_preview(self, stroke):
        hits = stroke["preview_hits"]
        index = stroke["preview_index"]
        previous = stroke["preview_point"]
        # Queries can finish out of order. Draw only the confirmed contiguous prefix.
        with self.live_preview:
            while index in hits:
                point = hits.pop(index)
                if previous is not None and math.dist(previous, point) >= 1e-6:
                    line = sc.Line(previous, point, color=(*COLOR, 1.0), thickness=3)
                    stroke["preview_lines"].append(line)
                previous = point
                index += 1
        stroke["preview_index"] = index
        stroke["preview_point"] = previous

    def end_stroke(self, sender):
        stroke = self.stroke
        if stroke is None:
            return
        self.sample_stroke(sender, final=True)
        stroke["ended"] = True
        self.finish_stroke(stroke)
        if self.stroke is stroke:
            asyncio.ensure_future(self.expire_stroke(stroke))

    async def expire_stroke(self, stroke):
        await asyncio.sleep(2)
        if self.stroke is stroke:
            self.cancel_stroke()
            self.report("Viewport sampling timed out. Try drawing again.")

    def finish_stroke(self, stroke):
        if self.stroke is not stroke or not stroke["ended"] or stroke["pending"]:
            return
        if stroke["missed"]:
            self.cancel_stroke()
            self.report("Stroke left the visible hand. Draw again with the hand in view.")
            return
        points = []
        for point in stroke["samples"].values():
            if not points or math.dist(points[-1], point) >= 1e-6:
                points.append(point)
        try:
            if len(points) < 2:
                raise ValueError("Drag farther across the hand to capture a stroke.")
            closed = len(set(points[:-1])) >= 3 and math.dist(points[0], points[-1]) < 1e-6
            if closed:
                points.pop()
            self.apply(points, closed, self.read_tolerance(), "Stroke simplified.")
        except Exception as error:
            self.cancel_stroke()
            self.report(str(error))

    def read_tolerance(self):
        value = float(self.tolerance.as_string)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Enter a positive simplification tolerance in millimetres.")
        return value

    def apply(self, raw_points, closed, tolerance_mm, message, remember=True):
        if self.viewport.stage != self.stage or not self.stage.GetPrimAtPath(FRAME):
            raise RuntimeError("Reopen the editor with the SO-101 stage active.")
        points = simplify_stroke(raw_points, closed, tolerance_mm / 1000)
        draw_preview(self.stage, self.layer, points, closed)
        self.live_preview.clear()
        self.stroke = None
        if remember:
            self.history.append((self.raw_points, self.closed, self.tolerance_mm))
        self.raw_points, self.points, self.closed = raw_points, points, closed
        self.tolerance_mm = tolerance_mm
        self.tolerance.set_value(str(tolerance_mm))
        self.report(message)

    def undo(self):
        self.cancel_stroke()
        if not self.history:
            self.report("No edits to undo.")
            return
        try:
            self.apply(*self.history[-1], "Undid the last edit.", remember=False)
            self.history.pop()
        except Exception as error:
            self.report(str(error))

    def clear(self):
        self.cancel_stroke()
        if self.raw_points:
            try:
                self.apply([], False, self.tolerance_mm, "Path cleared.")
            except Exception as error:
                self.report(str(error))

    def close_loop(self):
        self.cancel_stroke()
        if self.closed:
            return
        points = self.raw_points
        if len(points) > 1 and math.dist(points[0], points[-1]) < 1e-6:
            points = points[:-1]
        try:
            validate_points([list(point) for point in points], True)
            self.apply(points, True, self.read_tolerance(), "Loop closed.")
        except Exception as error:
            self.report(str(error))

    def resimplify(self):
        self.cancel_stroke()
        try:
            if self.raw_points:
                self.apply(self.raw_points, self.closed, self.read_tolerance(), "Stroke simplified.")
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
                        closed=self.closed, points=self.points, raw_points=self.raw_points,
                        tolerance_mm=self.tolerance_mm)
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
        self.cancel_stroke()
        try:
            path = self.file_path()
            data = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("format") not in (FORMAT, LEGACY_FORMAT)
                    or data.get("frame") != str(FRAME) or data.get("units") != "m"):
                raise ValueError("Expected a SO-101 HandFrame path in metres.")
            if data["format"] == LEGACY_FORMAT:
                points = validate_points(data.get("points"), data.get("closed"))
                self.apply(points, data["closed"], self.tolerance_mm, f"Loaded {path.name}.")
            else:
                closed = data.get("closed")
                raw = validate_points(data.get("raw_points"), closed)
                points = validate_points(data.get("points"), closed)
                tolerance = data.get("tolerance_mm")
                if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance <= 0:
                    raise ValueError("Invalid simplification tolerance.")
                if points != simplify_stroke(raw, closed, tolerance / 1000):
                    raise ValueError("Key points do not match the saved stroke and tolerance.")
                self.apply(raw, closed, tolerance, f"Loaded {path.name}.")
        except Exception as error:
            self.report(f"Load failed. {error}")

    def shutdown(self):
        self.is_open = False
        self.stroke = None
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

