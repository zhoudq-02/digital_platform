"""Match elapsed time with whole PhysX steps in the operator view only."""
import time


class StepBudget:
    """Quantize the previous display interval without banking a long stall."""
    def __init__(self, hz):
        self.hz = hz
        # ArmMotion.steps integrates at most 60 ms per update.
        self.limit = max(1, int(hz * .060))
        self.fraction = 0.

    def interval(self, elapsed):
        ticks = elapsed * self.hz + self.fraction
        whole = max(1, min(self.limit, round(ticks)))
        # Recover up to half a frame of jitter, but discard long stalls
        # (e.g. shader builds) instead of trying to replay the lost time.
        if elapsed * self.hz > 2 * self.limit:
            self.fraction = 0.
        else:
            self.fraction = min(self.limit // 2, max(-.5, ticks - whole))
        return whole / self.hz


class Realtime:
    def __init__(self):
        import carb.settings
        import omni.physx
        from omni.kit.loop import _loop

        self.runner = _loop.acquire_loop_interface()
        self.settings = carb.settings.get_settings()
        self.physics_time = 0.
        self.subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(self.physics_step)
        self.previous = None
        self.budget = None

    def physics_step(self, dt):
        self.physics_time += dt

    def bind(self, stage):
        from pxr import PhysxSchema, Usd

        scene = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
        hz = scene.GetTimeStepsPerSecondAttr().Get()
        # Only override the running session. Keep authored assets and editor intact.
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            scene.CreateEnableGPUDynamicsAttr(False)
            scene.CreateBroadphaseTypeAttr("MBP")
        self.settings.set_bool("/app/player/useFixedTimeStepping", False)
        self.settings.set_int("/persistent/simulation/minFrameRate", 16)
        self.settings.set_bool("/app/runLoops/main/rateLimitEnabled", True)
        self.settings.set_float("/app/runLoops/main/rateLimitFrequency", 60.)
        self.runner.set_manual_mode(True)
        self.runner.set_manual_step_size(1. / 60.)
        self.budget = StepBudget(hz)
        self.previous = None

    def update(self, playing, label):
        if self.budget is None:
            return
        if not playing:
            if self.previous is not None:
                self.runner.set_manual_step_size(1. / 60.)
                self.previous = None
                label.text = "实时倍率 --"
            return
        now = time.perf_counter()
        if self.previous is None:
            self.previous = self.window = now
            self.start_sim = self.physics_time
            self.budget.fraction = 0.
            return
        self.runner.set_manual_step_size(self.budget.interval(now - self.previous))
        self.previous = now
        if now - self.window >= 1.:
            factor = (self.physics_time - self.start_sim) / (now - self.window)
            label.text = f"实时倍率 {factor:.2f}x"
            self.window, self.start_sim = now, self.physics_time
