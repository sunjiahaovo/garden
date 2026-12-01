"""Read the training metadata packaged with the original GARDEN GV checkpoint."""
import pickle


class _UnusedScheduler:
    """Only referenced by the training configuration, which inference discards."""


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("pl_bolts.optimizers.lr_scheduler", "LinearWarmupCosineAnnealingLR"):
            return _UnusedScheduler
        return super().find_class(module, name)


# torch.load also uses the module-level loader for legacy serialization.
def load(file, **kwargs):
    return Unpickler(file, **kwargs).load()
