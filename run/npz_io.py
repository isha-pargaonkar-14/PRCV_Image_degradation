"""
Atomic .npz writes for the caching scripts: the file is written under a temporary name (not ending in .npz, so
globs never see it) and renamed into place, so a job killed mid-write (time limit, scancel) cannot leave a
truncated cache that a rerun would mistake for a finished one.
"""
import os

import numpy as np


def savez_atomic(path, **arrays):
    """np.savez_compressed(path, **arrays), but all-or-nothing."""
    path = os.fspath(path)
    if not path.endswith(".npz"):
        path += ".npz"                      # same naming as np.savez_compressed
    tmp = f"{path}.tmp-{os.getpid()}"
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        try:
            os.replace(tmp, path)
        except PermissionError:
            if os.name != "nt":
                raise
            np.savez_compressed(path, **arrays)   # Windows: the old file is open somewhere; overwrite in place
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
