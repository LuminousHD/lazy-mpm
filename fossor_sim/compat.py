"""Small shims so the scripts run on both Isaac Lab 3.0 and Isaac Lab main."""
import inspect


def make_scene(cfg, sim):
    """InteractiveScene(cfg) on Isaac Lab 3.0, InteractiveScene(cfg, sim) on main."""
    from isaaclab.scene import InteractiveScene
    if "sim" in inspect.signature(InteractiveScene.__init__).parameters:
        return InteractiveScene(cfg, sim)
    return InteractiveScene(cfg)
