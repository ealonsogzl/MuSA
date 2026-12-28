"""
Helpers of the MuSA tests: the configuration (config.py) is a module, so the
unit tests change its attributes temporarily, and the runs use a copy of the
repository with its own config.py.
"""

import contextlib
import glob
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# MuSA reads ./DATA and imports config and modules from the repository
os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import config as cfg  # noqa: E402


@contextlib.contextmanager
def config(**values):
    """Change attributes of config.py inside a with block."""
    old = {name: getattr(cfg, name) for name in values}
    for name, value in values.items():
        setattr(cfg, name, value)
    try:
        yield cfg
    finally:
        for name, value in old.items():
            setattr(cfg, name, value)


def make_case(**values):
    """
    Copy of the repository in a temporary folder, with the given config.py
    values (Python literals, e.g. da_algorithm='"PBS"'). numerical_model is
    also accepted. Returns the folder.
    """
    case = tempfile.mkdtemp(prefix="musa_test_")
    outputs = {
        os.path.join(REPO, "DATA", name)
        for name in ("RESULTS", "ENSEMBLES", "SPATIAL_PROP", "INTERMEDIATE")
    }

    def ignore(folder, names):
        skip = {".git", "__pycache__", "tests"} & set(names)
        if os.path.abspath(folder) in outputs:  # outputs of previous runs
            skip |= {n for n in names if n != ".gitignore"}
        return skip

    shutil.copytree(REPO, case, dirs_exist_ok=True, ignore=ignore)
    path = os.path.join(case, "config.py")
    with open(path) as f:
        text = f.read()
    for name, value in values.items():
        if name == "numerical_model":
            text, n = re.subn(
                r'^(numerical_model = \(\n    )"\w+"',
                r'\1"{}"'.format(value),
                text,
                flags=re.M,
            )
        else:
            text, n = re.subn(
                r"^{} = .*$".format(name),
                "{} = {}".format(name, value),
                text,
                flags=re.M,
            )
        if n != 1:
            raise ValueError("{} not found in config.py".format(name))
    with open(path, "w") as f:
        f.write(text)
    return case


def run_case(case, timeout=1800):
    """pre_main_spatial.py (if needed) and main.py; returns (rc, log)."""
    log = ""
    with open(os.path.join(case, "config.py")) as f:
        cfg_text = f.read()
    steps = [[sys.executable, "main.py"]]
    if re.search(r'^implementation = "Spatial_propagation"', cfg_text, re.M):
        steps.insert(0, [sys.executable, "pre_main_spatial.py"])
    for cmd in steps:
        p = subprocess.run(
            cmd, cwd=case, capture_output=True, text=True, timeout=timeout
        )
        log += p.stdout + p.stderr
        if p.returncode != 0:
            return p.returncode, log
    return 0, log


# Functions of cells for the pool tests (importable by the workers)
def cell_product(lat_idx, lon_idx):
    return lat_idx * lon_idx


def cell_dies(lat_idx, lon_idx):
    if lat_idx == 1:
        os._exit(1)  # the worker dies abruptly, as when out of memory
    return lat_idx


def cell_writes_pid(folder, number):
    import time

    with open(os.path.join(folder, str(os.getpid())), "w"):
        pass
    time.sleep(60)


def cell_sleeps(lat_idx, lon_idx):
    import time

    time.sleep(lat_idx)
    return lat_idx


def cell_fails(lat_idx, lon_idx):
    if lat_idx == 2:
        raise ValueError("bad cell")
    return lat_idx


def load_results(case):
    """Results of every cell with assimilation: {file name: dict of tables}."""
    import blosc

    out = {}
    for f in sorted(glob.glob(os.path.join(case, "DATA", "RESULTS", "*.blp"))):
        with open(f, "rb") as fid:
            res = pickle.loads(blosc.decompress(fid.read()))
        if isinstance(res, dict):  # cells without observations: open loop
            out[os.path.basename(f)] = res
    return out
