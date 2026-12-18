"""Play the hardware-candidate two-stroke MPCC simulation in Script Editor."""

import asyncio
import builtins
import json
from contextlib import ExitStack
from importlib import invalidate_caches, reload
from inspect import signature
from pathlib import Path
import sys
from tempfile import mkdtemp
import traceback

import omni.kit.app
import omni.timeline
import omni.ui as ui
import omni.usd
from omni.kit.async_engine import run_coroutine
from pxr import Sdf

from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager


SESSION_KEY = "_so101_two_stroke_demo"
WINDOW_KEY = "_so101_two_stroke_window"
DEPTH = "A"
PREVIEW_PATH = Sdf.Path("/World/HandFrame/MPCCReferencePreview")
PREVIEW_LAYER_NAME = "so101_reference_preview.usda"


def clear_preview(stage):
    session = stage.GetSessionLayer()
    for identifier in list(session.subLayerPaths):
        if identifier.startswith("anon:") and identifier.endswith(":" + PREVIEW_LAYER_NAME):
            session.subLayerPaths.remove(identifier)
    setattr(builtins, "_so101_candidate_reference_layer", None)



def prepare_drawing(source, folder):
    """Use the benchmark's planner and exporter on a snapshot of the selected JSON."""
    import numpy as np
    import make_stage_a_path

    if "include_starts" not in signature(make_stage_a_path.build).parameters:
        reload(make_stage_a_path)
    from plan_placement import plan, to_jsonable

    snapshot = folder / "drawing.json"
    snapshot.write_bytes(source.read_bytes())
    placement, _, _ = plan(snapshot)
    if not placement["feasible"]:
        violations = ", ".join(placement["violations"])
        raise ValueError(f"No feasible two-stroke placement found. {violations}")
    placement_file = folder / "placement.json"
    placement_file.write_text(json.dumps(to_jsonable(placement), indent=2), encoding="utf-8")
    path_file = folder / "strokes.npz"
    np.savez(path_file, **make_stage_a_path.build(placement_file, include_starts=False))
    return path_file


async def run_demo(source, report):
    context = omni.usd.get_context()
    stage = context.get_stage()
    scene = Path(stage.GetRootLayer().realPath) if stage else None
    if scene is None or scene.name != "so101_surgical_sim.usd":
        raise RuntimeError("Open the integration branch's so101_surgical_sim.usd first.")
    repo = scene.resolve().parent
    runner_folder = repo / "eval"
    if not (runner_folder / "sim_runner.py").is_file():
        raise RuntimeError("The candidate package is missing.")
    if getattr(builtins, SESSION_KEY, False):
        raise RuntimeError("A two-stroke demo is already running. Press Stop to end it.")
    setattr(builtins, SESSION_KEY, True)
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    callback_id = None
    iterator = None
    layer = None
    previous_device = None
    try:
        sys.path.insert(0, str(repo / "rl"))
        sys.path.insert(0, str(runner_folder))
        invalidate_caches()
        # Kit keeps Python imports across Script Editor runs. Refresh dependencies
        # before the runner so it binds to the updated command shaper and logger.
        shared_modules = ("common", "hardware_limits", "so101_mpcc_stroke",
                          "controllers", "eval_logger", "sim_runner")
        for name in shared_modules:
            loaded = sys.modules.get(name)
            if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(repo):
                raise RuntimeError("Restart Isaac Sim to unload the previously used MPCC modules.")
        for name in shared_modules:
            if name in sys.modules:
                reload(sys.modules[name])
        import hardware_limits
        import sim_runner

        if not hasattr(hardware_limits.CommandGuard, "preview"):
            raise RuntimeError("The candidate command shaper could not be loaded.")

        timeline.stop()
        await app.next_update_async()
        if context.get_stage() != stage:
            raise RuntimeError("The scene changed before playback.")
        folder = Path(mkdtemp(prefix="so101_hardware_candidate_"))
        output = folder / "mpcc.csv"
        options = ["--controller", "mpcc", "--scenario", "S1", "--depth", DEPTH,
                   "--tissue", "on", "--out", str(output),
                   "--hardware-candidate", "--transfer-approach", "--hardware-speed-scale", "0.25",
                   "--hardware-qdot", "0.25", "--hardware-qdd", "0.5"]
        prepared_path = None
        if source is not None:
            report(f"Planning two strokes for {source.name}. See Script Editor for progress.")
            prepared_path = await asyncio.to_thread(prepare_drawing, source, folder)
            if context.get_stage() != stage or not timeline.is_stopped():
                raise RuntimeError("The scene or timeline changed during planning. Run again to use this drawing.")
            options.extend(("--shape", source.stem))
        else:
            prepared_path = repo / "util" / "candidate_surface_path.npz"
            options.extend(("--shape", "surface_path", "--saved-transfer-path"))
        clear_preview(stage)
        args = sim_runner.parse(options)
        layer = Sdf.Layer.CreateAnonymous("so101_two_stroke_demo.usda")
        session = stage.GetSessionLayer()
        session.subLayerPaths.insert(0, layer.identifier)
        finished = False
        completed = False
        failure = None
        previous_device = SimulationManager.get_physics_sim_device()
        with ExitStack() as cleanup:
            iterator = sim_runner.run_steps(args, stage=stage, edit_layer=layer, cleanup=cleanup,
                                 path_file=prepared_path)
            next(iterator)
            timeline.play()
            for _ in range(300):
                await app.next_update_async()
                if timeline.is_stopped() or context.get_stage() != stage:
                    return
                if SimulationManager.get_physics_simulation_view() is not None:
                    break
            else:
                raise RuntimeError("PhysX did not initialize for the two-stroke demo.")

            def advance(dt, context_event):
                nonlocal finished, completed, failure
                if finished or timeline.is_stopped() or context.get_stage() != stage:
                    return
                try:
                    if abs(dt - 1 / args.physics_hz) > 1e-6:
                        raise RuntimeError(f"Expected 100 Hz physics, got a {dt:g} s step.")
                    next(iterator)
                except StopIteration:
                    completed = True
                    finished = True
                except Exception as error:
                    failure = error
                    finished = True

            callback_id = SimulationManager.register_callback(advance, IsaacEvents.POST_PHYSICS_STEP)
            print(f"Two-stroke MPCC demo started. Run logs: {output}")
            report("Running the slower candidate with tissue resistance. Use Stop to end playback.")
            while not finished and not timeline.is_stopped() and context.get_stage() == stage:
                await app.next_update_async()
            if failure is not None:
                raise failure
            report(f"{'Run ended' if completed else 'Stopped'}. Check episode results: {output}")
    finally:
        if callback_id is not None:
            SimulationManager.deregister_callback(callback_id)
        if iterator is not None:
            iterator.close()
        if layer is not None:
            if context.get_stage() == stage:
                timeline.stop()
                await app.next_update_async()
            with Sdf.ChangeBlock():
                if context.get_stage() == stage and layer.GetPrimAtPath(PREVIEW_PATH):
                    preview = Sdf.Layer.CreateAnonymous(PREVIEW_LAYER_NAME)
                    Sdf.CreatePrimInLayer(preview, PREVIEW_PATH.GetParentPath())
                    Sdf.CopySpec(layer, PREVIEW_PATH, preview, PREVIEW_PATH)
                    setattr(builtins, "_so101_candidate_reference_layer", preview)
                    session.subLayerPaths.insert(0, preview.identifier)
                session.subLayerPaths.remove(layer.identifier)
        if previous_device is not None:
            SimulationManager.set_device(previous_device)
        delattr(builtins, SESSION_KEY)



def show_window():
    previous = getattr(builtins, WINDOW_KEY, None)
    if previous is not None:
        if getattr(builtins, SESSION_KEY, False):
            previous.visible = True
            return
        previous.destroy()
    window = ui.Window("SO-101 MPCC Hardware Candidate (Simulation)", width=780, height=150)
    setattr(builtins, WINDOW_KEY, window)
    stage = omni.usd.get_context().get_stage()
    scene_file = stage.GetRootLayer().realPath if stage else ""
    default = str(Path(scene_file).parent / "surface_path.json") if scene_file else ""
    filename = ui.SimpleStringModel(default)
    picker = None

    def report(message):
        if getattr(builtins, WINDOW_KEY, None) is window:
            status.text = message

    def browse():
        nonlocal picker
        try:
            from omni.kit.window.filepicker import FilePickerDialog

            def choose(name, directory):
                filename.set_value(str(Path(directory) / name))
                picker.hide()

            if picker is None:
                picker = FilePickerDialog("Select a closed contour JSON", apply_button_label="Select",
                                          click_apply_handler=choose,
                                          click_cancel_handler=lambda *_: picker.hide())
            picker.show()
        except ImportError:
            report("Paste the full JSON path into the text field.")

    async def launch(use_drawing):
        if getattr(builtins, SESSION_KEY, False):
            return
        try:
            source = None
            if use_drawing:
                source = Path(filename.as_string.strip()).expanduser().resolve()
                if source.suffix.lower() != ".json" or not source.is_file():
                    raise ValueError("Select an existing contour JSON.")
            await run_demo(source, report)
        except Exception as error:
            report(str(error))
            traceback.print_exc()

    with window.frame:
        with ui.VStack(spacing=6):
            ui.Label("Closed Surface Path Editor JSON", height=20)
            with ui.HStack(height=24, spacing=4):
                ui.StringField(filename)
                ui.Button("Browse", width=80, clicked_fn=browse)
            with ui.HStack(height=24, spacing=4):
                ui.Button("Prepare and run JSON", clicked_fn=lambda: run_coroutine(launch(True)))
                ui.Button("Run saved two-stroke path", clicked_fn=lambda: run_coroutine(launch(False)))
                ui.Button("Hide path", clicked_fn=lambda: clear_preview(omni.usd.get_context().get_stage())
                          if omni.usd.get_context().get_stage() else None)
            status = ui.Label("Select a drawing or run the bundled demo.", word_wrap=True)


show_window()
