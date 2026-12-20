"""Open the composite in Isaac Sim and run a short drive, reach and grip sequence."""
import argparse
import math
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--headless", action="store_true", help="Run without a viewport and exit after the sequence.")
args, kit_options = parser.parse_known_args()
sys.argv = [sys.argv[0], *kit_options]
from isaacsim import SimulationApp

app = SimulationApp({"headless": args.headless, "multi_gpu": False, "disable_viewport_updates": args.headless})


def run():
    import numpy as np
    import omni.physics.tensors as tensors
    from isaacsim.core.experimental.utils import app as sim_app, stage as stages
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdPhysics

    path = Path(__file__).resolve().with_name("inspection.usda")
    ok, stage = stages.open_stage(str(path))
    if not ok:
        raise RuntimeError(f"Unable to open {path}")
    app.update()
    root = next(p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    SimulationManager.set_physics_dt(1 / 120)
    sim_app.play()
    app.update()
    sim = tensors.create_simulation_view("numpy", stage_id=stages.get_stage_id(stage))
    robot = sim.create_articulation_view(str(root.GetPath()))
    if robot.count != 1:
        raise RuntimeError("Expected one mobile manipulator")
    names = list(robot.shared_metatype.dof_names)
    index = np.array([0], dtype=np.uint32)
    from swerve import Swerve
    arm = [names.index(f"joint{i}") for i in range(1, 7)]
    finger = names.index("gripper_finger1_joint")
    home = robot.get_dof_position_targets()[0, arm].copy()
    drive = Swerve(robot, root).command

    def tool(pose_rad, jaw_deg):
        targets = robot.get_dof_position_targets().copy()
        targets[0, arm] = pose_rad
        targets[0, finger] = math.radians(jaw_deg)
        robot.set_dof_position_targets(targets, index)

    def advance(seconds, vx=0., yaw=0.):
        if args.headless:
            for _ in range(round(seconds * 120)):
                drive(vx, yaw)
                SimulationManager.step(steps=1)
        else:
            end = SimulationManager.get_simulation_time() + seconds
            while app.is_running() and sim_app.is_playing() and SimulationManager.get_simulation_time() < end:
                drive(vx, yaw)
                app.update()
            if not app.is_running() or not sim_app.is_playing():
                raise InterruptedError("Demo interrupted in the viewport")

    advance(0.6)
    advance(1.5, vx=.18)
    advance(1.3, yaw=.32)
    advance(0.5)
    working_pose = home + np.radians([12, 9, -9, 8, 10, -12])
    tool(working_pose, -28.0)
    advance(1.3)
    tool(working_pose, -2.0)
    advance(1.0)
    tool(home, 0.0)
    advance(1.1)
    print("Demo complete.", flush=True)
    sim_app.pause()
    if not args.headless:
        while app.is_running():
            app.update()


exit_code = 0
try:
    run()
except InterruptedError:
    pass
except Exception:
    import traceback
    traceback.print_exc()
    exit_code = 1
finally:
    app.close(exit_code=exit_code)
