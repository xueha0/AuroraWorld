__all__ = ["WanTrainingModule"]


def __getattr__(name):
    if name == "WanTrainingModule":
        from .wan_training_module import WanTrainingModule

        return WanTrainingModule
    raise AttributeError(name)
