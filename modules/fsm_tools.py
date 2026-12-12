#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Some functions to interact with FSM.

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import os
import sys
import glob
import shutil
import subprocess
import tempfile
import pandas as pd
import config as cfg
import constants as cnt
import modules.met_tools as met
import secrets
import time
import pdcast as pdc
import warnings
import numpy as np
import modules.internal_fns as ifn

if cfg.run_smrt:
    import modules.FSM2SMRT as smrt
# TODO: homogenize documentation format

model_columns = [
    "snd",
    "SWE",
    "Tsrf",
    "fSCA",
    "alb",
    "H",
    "LE",
]

# Columns of out_stat.dat (FSM2_OUTPUT.F90), see model_read_output
STAT_COLUMNS = list(model_columns)
if cfg.run_smrt:
    STAT_COLUMNS.extend(smrt.layer_columns())  # per layer, for SMRT
    model_columns = list(STAT_COLUMNS) + smrt.return_col_names()

if cfg.DAsord:
    model_columns.extend(cfg.DAord_names)

model_columns = tuple(model_columns)


def model_copy(y_id, x_id):
    """
    Copy FSM code to a new location

    Parameters:
    ----------
    X : int
        x coordinate
    Y : int
        y coordinate
    from_directory : str
        FSM source code directory
    to_directory : str
        Destination. If None, FSM copied to a temporary filesystem

    Returns:
    ----------
    final_directory : str
        Final destination of the FSM code
    """
    from_directory = cfg.fsm_src_path
    to_directory = cfg.tmp_path

    if to_directory is None:
        tmp_dir = tempfile.mkdtemp()
        final_directory = os.path.join(
            tmp_dir, (str(y_id) + "_" + str(x_id) + "_FSM")
        )
    else:
        token = secrets.token_urlsafe(16)  # safe path to run multiple sesions
        # absolute: the model is run with cwd = final_directory
        final_directory = os.path.join(
            os.path.abspath(to_directory), token,
            (str(y_id) + "_" + str(x_id) + "_FSM")
        )
    if os.path.exists(final_directory):
        shutil.rmtree(final_directory, ignore_errors=True)

    shutil.copytree(from_directory, final_directory)

    return final_directory


def write_nlst(temp_dest, params, step):

    Dzsnow = cfg.Dzsnow
    Nsmax = len(Dzsnow)

    Dzsnow = [str(element) for element in Dzsnow]
    Dzsnow = ", ".join(Dzsnow)

    # Read in the file
    with open(os.path.join(temp_dest, "nlst_base"), "r") as file:
        filedata = file.read()

    # Replace number of layers and thickness
    filedata = filedata.replace("pyNSMAX", str(Nsmax))
    filedata = filedata.replace("pyDZSNOW", Dzsnow)
    filedata = filedata.replace("pyTIMESTEP", str(cfg.dt))

    # The driving data is written in binary by model_forcing_wrt
    filedata = filedata.replace("met_file = 'input.txt'", "met_file = 'input.bin'")

    # Vegetation characteristics
    filedata = filedata.replace("pyvegh", str(params["vegh"]))
    filedata = filedata.replace("pyVAI", str(params["VAI"]))

    # FSM2 internal parameters
    filedata = filedata.replace("pyalb0", str(params["alb0"]))
    filedata = filedata.replace("pyasmn", str(params["asmn"]))
    filedata = filedata.replace("pyasmx", str(params["asmx"]))
    filedata = filedata.replace("pyeta0", str(params["eta0"]))
    filedata = filedata.replace("pyhfsn", str(params["hfsn"]))
    filedata = filedata.replace("pykfix", str(params["kfix"]))
    filedata = filedata.replace("pyrcld", str(params["rcld"]))
    filedata = filedata.replace("pyrfix", str(params["rfix"]))
    filedata = filedata.replace("pyrgr0", str(params["rgr0"]))
    filedata = filedata.replace("pyrhof", str(params["rhof"]))
    # filedata = filedata.replace('pyrhow', str(params['rhow']))
    filedata = filedata.replace("pyrmlt", str(params["rmlt"]))
    filedata = filedata.replace("pySalb", str(params["Salb"]))
    filedata = filedata.replace("pysnda", str(params["snda"]))
    filedata = filedata.replace("pyTalb", str(params["Talb"]))
    filedata = filedata.replace("pytcld", str(params["tcld"]))
    filedata = filedata.replace("pytmlt", str(params["tmlt"]))
    filedata = filedata.replace("pytrho", str(params["trho"]))
    filedata = filedata.replace("pyWirr", str(params["Wirr"]))
    filedata = filedata.replace("pyz0sn", str(params["z0sn"]))

    # FSM2 soil parameters
    filedata = filedata.replace("pyfcly", str(params["fcly"]))
    filedata = filedata.replace("pyfsnd", str(params["fsnd"]))
    filedata = filedata.replace("pygsat", str(params["gsat"]))
    filedata = filedata.replace("pyz0sf", str(params["z0sf"]))

    # Vegetation parameters
    filedata = filedata.replace("pyacn0", str(params["acn0"]))
    filedata = filedata.replace("pyacns", str(params["acns"]))
    filedata = filedata.replace("pyavg0", str(params["avg0"]))
    filedata = filedata.replace("pyavgs", str(params["avgs"]))
    filedata = filedata.replace("pycvai", str(params["cvai"]))
    filedata = filedata.replace("pygsnf", str(params["gsnf"]))
    filedata = filedata.replace("pyhbas", str(params["hbas"]))
    filedata = filedata.replace("pykext", str(params["kext"]))
    filedata = filedata.replace("pyleaf", str(params["leaf"]))
    filedata = filedata.replace("pysvai", str(params["svai"]))
    filedata = filedata.replace("pytunl", str(params["tunl"]))
    filedata = filedata.replace("pywcan", str(params["wcan"]))

    if step == 0:
        filedata = filedata.replace("pyINIT", "\n")
    else:
        filedata = filedata.replace("pyINIT", "start_file = 'out_dump'")

    # Write the file out again
    with open(os.path.join(temp_dest, "nlst"), "w") as file:
        file.write(filedata)


def _fsm_binary_name():
    """Name of the FSM2 executable on this platform."""
    return "FSM2.exe" if os.name == "nt" else "FSM2"


def model_binary_path():
    """Return the path of the compiled FSM2 executable."""
    return os.path.join(cfg.fsm_src_path, _fsm_binary_name())


def _fortran_runtime_env():
    """Return an environment able to load the gfortran runtime on Windows.

    When Python is called from a conda environment that has not been
    activated, ``Library\\bin`` is not part of PATH. The FSM2 executable then
    fails to load libgfortran/libgcc DLLs. Prepending the environment
    directories makes MuSA work without requiring ``conda activate`` first.
    """
    env = os.environ.copy()

    if os.name != "nt":
        return env

    candidates = [
        os.path.join(sys.prefix, "Library", "bin"),
        os.path.join(sys.prefix, "Library", "mingw-w64", "bin"),
        os.path.join(sys.prefix, "Scripts"),
        os.path.join(sys.prefix, "bin"),
        os.path.dirname(sys.executable),
    ]
    extra = [path for path in candidates if os.path.isdir(path)]
    current = env.get("PATH", "")
    env["PATH"] = os.pathsep.join(extra + ([current] if current else []))
    return env


def _find_fortran_compiler():
    """Locate gfortran, preferring the compiler of the active environment."""
    candidates = []

    env_fc = os.environ.get("FC")
    if env_fc:
        candidates.append(env_fc)

    # Prefer the compiler shipped with the active environment (conda). This
    # avoids picking an unrelated system compiler from PATH.
    for base in (sys.prefix, os.path.dirname(sys.executable)):
        candidates.append(os.path.join(base, "Library", "bin", "gfortran.exe"))
        candidates.append(os.path.join(base, "bin", "gfortran"))
        candidates.append(os.path.join(base, "Scripts", "gfortran.exe"))

    candidates.append("gfortran")

    for candidate in candidates:
        if os.path.isabs(candidate):
            found = candidate if os.path.isfile(candidate) else None
        else:
            found = shutil.which(candidate)

        if found:
            return found

    raise RuntimeError(
        "gfortran was not found. Install it (for example with "
        "'conda install -c conda-forge gfortran') or activate the MuSA "
        "environment before running MuSA."
    )


def _opts_h_contents(fsm_path):
    """Build OPTS.h from the template embedded in compil_base.sh.

    Reusing the shell script as a template keeps the compilation options of
    the Linux and Windows workflows in sync.
    """
    compil_path = os.path.join(fsm_path, "compil_base.sh")

    with open(compil_path, "r", encoding="utf-8") as file:
        lines = file.read().splitlines()

    try:
        start = next(
            i
            for i, line in enumerate(lines)
            if line.strip().startswith("cat > OPTS.h")
        )
        end = next(
            i
            for i in range(start + 1, len(lines))
            if lines[i].strip() == "EOF"
        )
    except StopIteration:
        raise RuntimeError(
            "Could not find the OPTS.h template in " + compil_path
        )

    opts = "\n".join(lines[start + 1:end]) + "\n"

    replacements = {
        "pyALBEDO": cfg.ALBEDO,
        "pyCANINT": cfg.CANINT,
        "pyCANMOD": cfg.CANMOD,
        "pyCANRAD": cfg.CANRAD,
        "pyCANUNL": cfg.CANUNL,
        "pyCONDCT": cfg.CONDCT,
        "pyDENSTY": cfg.DENSTY,
        "pyEXCHNG": cfg.EXCHNG,
        "pyHYDROL": cfg.HYDROL,
        "pySGRAIN": cfg.SGRAIN,
        "pySNFRAC": cfg.SNFRAC,
        "pySMRT": 1 if cfg.run_smrt else 0,
    }

    for key, value in replacements.items():
        opts = opts.replace(key, str(value))

    return opts


# Source files compiled by compil_base.sh. Keep both lists in sync.
_FSM_SOURCES = [
    "FSM2_MODULES.F90",
    "FSM2_PARAMS.F90",
    "FSM2.F90",
    "FSM2_DRIVE.F90",
    "FSM2_OUTPUT.F90",
    "FSM2_VEG.F90",
    "FSM2_TIMESTEP.F90",
    "CANOPY.F90",
    "INTERCEPT.F90",
    "LUDCMP.F90",
    "PSIMH.F90",
    "QSAT.F90",
    "SNOW.F90",
    "SOIL.F90",
    "SOLARPOS.F90",
    "SRFEBAL.F90",
    "SWRAD.F90",
    "THERMAL.F90",
    "TRIDIAG.F90",
    "TWOSTREAM.F90",
]


def _compile_fsm_windows(fsm_path, bin_name):
    """Compile FSM2 natively on Windows, without requiring bash.

    The POSIX workflow relies on compil_base.sh, but Git Bash/WSL is not
    guaranteed to be available. gfortran is called directly instead.
    """
    src_path = os.path.join(fsm_path, "src")
    opts_path = os.path.join(src_path, "OPTS.h")
    bin_name = os.path.abspath(bin_name)

    # Remove module files from previous builds so a failed compilation
    # cannot silently reuse stale interfaces.
    for mod_file in glob.glob(os.path.join(src_path, "*.mod")):
        try:
            os.remove(mod_file)
        except OSError:
            pass

    with open(opts_path, "w", encoding="utf-8", newline="\n") as file:
        file.write(_opts_h_contents(fsm_path))

    compiler = _find_fortran_compiler()
    command = (
        [compiler, "-cpp"]
        + cfg.OPTIMIZATION.split()
        + ["-o", bin_name]
        + _FSM_SOURCES
    )

    completed = subprocess.run(
        command,
        cwd=src_path,
        env=_fortran_runtime_env(),
        capture_output=True,
        text=True,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "FSM2 compilation failed (gfortran exit code {code}).\n"
            "stdout:\n{out}\nstderr:\n{err}".format(
                code=completed.returncode,
                out=completed.stdout,
                err=completed.stderr,
            )
        )

    # Remove module files, as compil_base.sh does
    for mod_file in glob.glob(os.path.join(src_path, "*.mod")):
        try:
            os.remove(mod_file)
        except OSError:
            pass


def model_compile():

    fsm_path = cfg.fsm_src_path
    bin_name = model_binary_path()

    # Remove stale binaries (both names, in case the platform changed)
    for stale in {bin_name, os.path.join(fsm_path, "FSM2"),
                  os.path.join(fsm_path, "FSM2.exe")}:
        try:
            os.remove(stale)
        except OSError:
            pass

    if os.name == "nt":
        _compile_fsm_windows(fsm_path, bin_name)
        return

    with open(os.path.join(fsm_path, "compil_base.sh"), "r") as file:
        filedata = file.read()

    # Canopy options, to be updated if canopy module is enabled
    filedata = filedata.replace("pyCANMOD", str(cfg.CANMOD))
    filedata = filedata.replace("pyCANRAD", str(cfg.CANRAD))

    # Fortran optimization
    filedata = filedata.replace("pyOPT", cfg.OPTIMIZATION)

    # Parameterizations
    filedata = filedata.replace("pyALBEDO", str(cfg.ALBEDO))
    filedata = filedata.replace("pyCANINT", str(cfg.CANINT))
    filedata = filedata.replace("pyCANMOD", str(cfg.CANMOD))
    filedata = filedata.replace("pyCANRAD", str(cfg.CANRAD))
    filedata = filedata.replace("pyCANUNL", str(cfg.CANUNL))
    filedata = filedata.replace("pyCONDCT", str(cfg.CONDCT))
    filedata = filedata.replace("pyDENSTY", str(cfg.DENSTY))
    filedata = filedata.replace("pyEXCHNG", str(cfg.EXCHNG))
    filedata = filedata.replace("pyHYDROL", str(cfg.HYDROL))
    filedata = filedata.replace("pySGRAIN", str(cfg.SGRAIN))
    filedata = filedata.replace("pySNFRAC", str(cfg.SNFRAC))
    # SMRToutput
    if cfg.run_smrt:
        filedata = filedata.replace("pySMRT", "1")
    else:
        filedata = filedata.replace("pySMRT", "0")

    compile_path = os.path.join(fsm_path, "compil.sh")

    # Ensure the compile.sh file is not there
    if os.path.exists(compile_path):
        os.remove(compile_path)

    # Write the file out again
    with open(compile_path, "x") as file:
        file.write(filedata)

    # Forze executable permision
    os.chmod(compile_path, 509)

    # Without a shell: fsm_src_path may have spaces
    subprocess.call(["./compil.sh"], cwd=fsm_path)

    # Otherwise MuSA goes on and fails later when running FSM2
    if not os.path.isfile(bin_name):
        raise Exception(
            "FSM2 compilation failed, see the messages above (is gfortran "
            "installed?)"
        )


def model_compile_HPC(HPC_task_id):
    # Compile FSM in the first HPC task
    file_name = model_binary_path()

    # if binary exist, pass to avoid breaking HPC job arrays
    if os.path.isfile(file_name):
        return None

    if HPC_task_id == 0:
        model_compile()
    else:
        # If task 0 fails (e.g. FSM2 does not compile), it leaves a mark
        # (main.py) and this task stops instead of waiting forever
        import modules.spatialMuSA as spM

        while not os.path.isfile(file_name):
            spM.check_failed_tasks()
            time.sleep(5)
        time.sleep(5)


def model_run(fsm_path):
    """
    Just run FSM in a directory

    Parameters:

    fsm_path : str
        Location of FSM binary

    Returns:

    [None]

    """
    fsm_exe_dir = os.path.join(fsm_path, _fsm_binary_name())

    run_kwargs = {}
    if os.name == "nt":
        # Avoid flashing console windows when running from pythonw/GUI
        run_kwargs["creationflags"] = getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )

    with open(os.path.join(fsm_path, "nlst"), "r") as nlst_file:
        fsm_run_command = subprocess.call(
            [fsm_exe_dir],
            cwd=fsm_path,
            stdin=nlst_file,
            env=_fortran_runtime_env(),
            **run_kwargs,
        )

    if fsm_run_command != 0:
        if os.name == "nt" and (
            fsm_run_command < 0 or fsm_run_command >= 0xC0000000
        ):
            raise Exception(
                "FSM failed with exit code "
                + hex(fsm_run_command & 0xFFFFFFFF)
                + ". This usually means that the gfortran runtime DLLs "
                "cannot be found. Activate the MuSA environment or install "
                "gfortran in it."
            )
        raise Exception("FSM failed with exit code " + str(fsm_run_command))


def model_read_output(fsm_path, step, read_dump=True):
    """
    Read FSM outputs and return it in a dataframe

    Parameters:

    fsm_path : str
        Location of FSM outputs

    """
    state_dir = os.path.join(fsm_path, "out_stat.dat")

    # one float32 per column and timestep (FSM2_OUTPUT.F90)
    dt = np.dtype([(name, "float32") for name in STAT_COLUMNS])

    data = np.fromfile(state_dir, dtype=dt)
    state = pd.DataFrame(data)
    # add optional variables (time of each row from the driving file)
    if cfg.DAsord:
        met = np.fromfile(os.path.join(fsm_path, "input.bin"), _MET_DTYPE)
        state = ifn.second_order(
            state, met["year"], met["month"], met["day"], met["hour"]
        )

    if state.isnull().values.any():
        error_dir = shutil.copytree(
            fsm_path,
            "./DATA/ERRORS/{cords}".format(cords=os.path.basename(fsm_path)),
            dirs_exist_ok=True,
        )

        raise Exception(
            "NaN found in FSM2 output.\n"
            "Error dir can be found in :{error_dir}\n"
            "Checklist:\n"
            "\u2022 Check main forcing, its units and internal "
            "unit conversion in constants.py\n"
            "\u2022 Wrong perturbation_strategy?\n"
            "\u2022 Check sd_errors/mean_errors in constants.py,"
            " be carefull with the creation of glaciers\n"
            " If this is all right try some of this:\n"
            "\u2022 Change da_algorithm\n"
            "\u2022 Change FORTRAN compiler\n".format(error_dir=error_dir)
        )

    if read_dump:
        dump_dir = os.path.join(fsm_path, "out_dump")
        # one column per layer: 4 soil layers and len(Dzsnow) snow layers
        dump = pd.read_csv(
            dump_dir,
            header=None,
            sep="\\s+",
            names=list(range(max(4, len(cfg.Dzsnow)))),
        )
        # rows in the order of FSM2.F90 (write(udmp,*) at the end of the run)
        dump.index = [
            "albs",
            "Dsnw",
            "Nsnow",
            "Qcan",
            "Rgrn",
            "Sice",
            "Sliq",
            "Sveg",
            "Tcan",
            "Tsnow",
            "Tsoil",
            "Tsrf",
            "Tveg",
            "Vsmc",
        ]

    if read_dump:
        return state, dump
    else:
        return state


def model_remove(fsm_path):
    """
    Remove the temporal FSM directory
    Parameters
    ----------
    fsm_path : string
        FSM temporal location.

    Returns
    -------
    None.

    """
    if os.path.exists(fsm_path):
        if cfg.tmp_path is not None:  # Remove the random path
            fsm_path = os.path.split(fsm_path)[0]

        shutil.rmtree(fsm_path, ignore_errors=True)


def stable_forcing(forcing_df):

    temp_forz_def = forcing_df.copy()

    # Negative SW to 0
    temp_forz_def.loc[temp_forz_def["SW"] < 0, "SW"] = 0

    # Negative LW to 0
    temp_forz_def.loc[temp_forz_def["LW"] < 0, "LW"] = 0

    # Negative Prec to 0
    temp_forz_def.loc[temp_forz_def["Prec"] < 0, "Prec"] = 0

    # Negative wind to 0
    temp_forz_def.loc[temp_forz_def["Ua"] < 0, "Ua"] = 0

    # RH limits
    temp_forz_def.loc[temp_forz_def["RH"] > 100, "RH"] = 100
    temp_forz_def.loc[temp_forz_def["RH"] < 0, "RH"] = 1

    # Remove small vegetation
    mask = temp_forz_def["vegh"] < (temp_forz_def["hbas"] + 1)
    temp_forz_def.loc[mask, "vegh"] = 0.0
    temp_forz_def.loc[mask, "VAI"] = 0.0

    # Remove drizzle (very small precipitation)
    temp_forz_def.loc[temp_forz_def["Prec"] < 0.01 / 3600, "Prec"] = 0

    return temp_forz_def


# Record of the binary driving file (native byte order, as FSM2 reads it)
_MET_DTYPE = np.dtype(
    [("year", "i4"), ("month", "i4"), ("day", "i4")]
    + [(name, "f4") for name in
       ("hour", "SW", "LW", "Sf", "Rf", "Ta", "RH", "Ua", "Ps")]
)


def model_forcing_wrt(forcing_df, temp_dest, step=0):

    temp_forz_def = forcing_df.copy()
    temp_forz_def = stable_forcing(temp_forz_def)

    if cfg.precipitation_phase == "Harder":

        Rf, Sf = met.pp_psychrometric(
            temp_forz_def["Ta"].values,
            temp_forz_def["RH"].values,
            temp_forz_def["Prec"].values,
        )

    elif cfg.precipitation_phase == "temp_thld":

        Rf, Sf = met.pp_temp_thld_log(
            temp_forz_def["Ta"].values, temp_forz_def["Prec"].values
        )

    elif cfg.precipitation_phase == "Liston":

        Rf, Sf = met.linear_liston(
            temp_forz_def["Ta"].values, temp_forz_def["Prec"].values
        )

    else:

        raise Exception("Precipitation phase partitioning not implemented")

    first = temp_forz_def.iloc[0]
    params = {
        name: first[name]
        for name in (
            "VAI", "vegh", "asmn", "asmx", "eta0", "hfsn", "kfix", "rcld",
            "rfix", "rgr0", "rhof", "rhow", "rmlt", "Salb", "snda", "Talb",
            "tcld", "tmlt", "trho", "Wirr", "z0sn", "alb0", "fcly", "fsnd",
            "gsat", "z0sf", "acn0", "acns", "avg0", "avgs", "cvai", "gsnf",
            "hbas", "kext", "leaf", "svai", "tunl", "wcan",
        )
    }

    write_nlst(temp_dest, params, step)

    # Binary driving file, read by FSM2_DRIVE with stream access: for every
    # time step year, month, day (int32) and hour, SW, LW, Sf, Rf, Ta, RH,
    # Ua, Ps (float32, the default Fortran real)
    drive = np.empty(len(temp_forz_def), dtype=_MET_DTYPE)
    drive["year"] = temp_forz_def["year"].to_numpy()
    drive["month"] = temp_forz_def["month"].to_numpy()
    drive["day"] = temp_forz_def["day"].to_numpy()
    drive["hour"] = temp_forz_def["hours"].to_numpy()
    for name in ("SW", "LW", "Ta", "RH", "Ua", "Ps"):
        drive[name] = temp_forz_def[name].to_numpy()
    drive["Sf"] = Sf
    drive["Rf"] = Rf
    drive.tofile(os.path.join(temp_dest, "input.bin"))


def write_dump(dump, fsm_path):
    """
    Parameters
    ----------
    dump : TYPE
        DESCRIPTION.
    fsm_path : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """

    dump_copy = dump.copy()
    dump_copy = dump_copy.astype(object)
    dump_copy.iloc[2, 0] = str(int(dump_copy.iloc[2, 0]))

    file_name = os.path.join(fsm_path, "out_dump")
    dump_copy.to_csv(
        file_name, header=None, index=None, sep=" ", mode="w", na_rep="NaN"
    )


# Columns of the forcing table read with forcing_var_names
FORCING_VARIABLES = {
    "SW": "SW_var_name",
    "LW": "LW_var_name",
    "Prec": "Precip_var_name",
    "Ta": "Temp_var_name",
    "RH": "RH_var_name",
    "Ua": "Wind_var_name",
    "Ps": "Press_var_name",
}

# Parameters (columns of the forcing table after the variables): from the
# forcing files with param_var_names, or the values of constants.py
FSM2_PARAMETERS = (
    "VAI", "vegh", "asmn", "asmx", "eta0", "hfsn", "kfix", "rcld", "rfix",
    "rgr0", "rhof", "rhow", "rmlt", "Salb", "snda", "Talb", "tcld", "tmlt",
    "trho", "Wirr", "z0sn", "alb0", "fcly", "fsnd", "gsat", "z0sf", "acn0",
    "acns", "avg0", "avgs", "cvai", "gsnf", "hbas", "kext", "leaf", "svai",
    "tunl", "wcan",
)


def forcing_table(lat_idx, lon_idx, step=0):

    # Path to intermediate file
    final_directory = os.path.join(
        cfg.intermediate_path, (str(lat_idx) + "_" + str(lon_idx) + ".pkl")
    )

    # forcing already read (restart_forcing, or a previous window of this
    # Spatial_propagation run)
    forcing_df = ifn.read_intermediate_forcing(final_directory, step)
    if forcing_df is None:

        parameters = {name: getattr(cnt, name) for name in FSM2_PARAMETERS}
        if cfg.run_smrt:
            parameters["k"] = cnt.k

        forcing_df = ifn.read_forcing(
            lat_idx, lon_idx, FORCING_VARIABLES, parameters
        )
        forcing_df = unit_conversion(forcing_df)

        # write intermediate file to avoid re-reading the nc files
        ifn.write_intermediate_forcing(final_directory, forcing_df)

    return forcing_df


def unit_conversion(forcing_df):

    forcing_offset = cnt.forcing_offset
    forcing_multiplier = cnt.forcing_multiplier

    forcing_df.SW = forcing_df.SW * forcing_multiplier["SW"]
    forcing_df.LW = forcing_df.LW * forcing_multiplier["LW"]
    forcing_df.Prec = forcing_df.Prec * forcing_multiplier["Prec"]
    forcing_df.Ta = forcing_df.Ta * forcing_multiplier["Ta"]
    forcing_df.RH = forcing_df.RH * forcing_multiplier["RH"]
    forcing_df.Ua = forcing_df.Ua * forcing_multiplier["Ua"]
    forcing_df.Ps = forcing_df.Ps * forcing_multiplier["Ps"]

    forcing_df.SW = forcing_df.SW + forcing_offset["SW"]
    forcing_df.LW = forcing_df.LW + forcing_offset["LW"]
    forcing_df.Prec = forcing_df.Prec + forcing_offset["Prec"]
    forcing_df.Ta = forcing_df.Ta + forcing_offset["Ta"]
    forcing_df.RH = forcing_df.RH + forcing_offset["RH"]
    forcing_df.Ua = forcing_df.Ua + forcing_offset["Ua"]
    forcing_df.Ps = forcing_df.Ps + forcing_offset["Ps"]

    # Save some space
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        forcing_df = pdc.downcast(forcing_df, numpy_dtypes_only=True)

    return forcing_df
