"""Read LIBERO-PRO's official NumPy initialization states."""

from importlib import import_module
from io import BytesIO
from pathlib import Path
import pickle
from zipfile import ZipFile

import numpy as np


class _StateUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("numpy.core.multiarray", "_reconstruct"):
            return import_module(module)._reconstruct
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise pickle.UnpicklingError(f"Unexpected initial-state type: {module}.{name}")


def load_initial_states(root, task):
    path = Path(root) / task.problem_folder / task.init_states_file
    with ZipFile(path) as archive:
        payloads = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(payloads) != 1:
            raise ValueError(f"Unexpected initial-state archive layout: {path}")
        states = _StateUnpickler(BytesIO(archive.read(payloads[0]))).load()
    if (type(states) is not np.ndarray or states.ndim != 2 or states.dtype != np.float64
            or not states.size or not np.isfinite(states).all()):
        raise ValueError(f"Invalid initial-state array: {path}")
    return states
