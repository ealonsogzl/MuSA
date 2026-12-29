"""FSM2 in Python with an in-memory API.

Example
-------
.. code-block:: python

    from fsm2 import fsm2, Forzamiento, CondicionesIniciales, Configuracion
    simulacion, condiciones_finales = fsm2(
        forzamiento, condiciones_iniciales, configuracion
    )

The Numba functions are compiled without fastmath, like FSM2 in Fortran
(-O3): with fastmath the results changed in the round-off depending on what
the process had compiled or loaded from the Numba cache before (the same run
gave different results the first time and with the cache, or with different
parallelizations).
"""

import glob
import hashlib
import os


def _remove_stale_cache(folder):
    """
    Remove the functions compiled by Numba (cache=True) if some file of the
    folder changed since then, e.g. after updating MuSA. Numba only looks at
    the file of each function, so a change in a function or constant that it
    takes from another file would leave the old code in use.
    """
    digest = hashlib.md5()
    for name in sorted(glob.glob(os.path.join(folder, "*.py"))):
        with open(name, "rb") as f:
            digest.update(f.read())
    digest = digest.hexdigest()
    cache = os.path.join(folder, "__pycache__")
    stamp = os.path.join(cache, "numba_sources.txt")
    try:
        if os.path.exists(stamp):
            with open(stamp) as f:
                if f.read() == digest:
                    return
        for name in glob.glob(os.path.join(cache, "*.nb[ic]")):
            os.remove(name)
        os.makedirs(cache, exist_ok=True)
        with open(stamp, "w") as f:
            f.write(digest)
    except OSError:  # read-only folder, or another process does the same
        pass


_remove_stale_cache(os.path.dirname(os.path.abspath(__file__)))

from .api import (  # noqa: E402
    Condiciones,
    CondicionesFinales,
    CondicionesIniciales,
    Configuracion,
    Forzamiento,
    Simulacion,
    compilar_numba,
    fsm2,
)

__all__ = [
    "fsm2",
    "compilar_numba",
    "Forzamiento",
    "Condiciones",
    "CondicionesIniciales",
    "CondicionesFinales",
    "Configuracion",
    "Simulacion",
]

__version__ = "2.1.2"
