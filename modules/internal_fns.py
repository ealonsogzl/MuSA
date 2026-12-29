#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Internal functions to read and tidy the forcing, as well as launch the real
assimilation functions.

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

from concurrent.futures import ProcessPoolExecutor, TimeoutError
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
import glob
import os
import sys
import shutil
import datetime as dt
import netCDF4 as nc
import numpy as np
import multiprocessing as mp
import pandas as pd
import config as cfg

from modules.models import import_model, import_smrt

model = import_model()
import pickle
import blosc
import warnings
import pdcast as pdc

if cfg.MPI:
    from mpi4py.futures import MPIPoolExecutor
import re
import subprocess
import gc
import threading
import time


def pre_cheks():
    """
    This function is a kind of helper, which tries to find problems in
    the configuration (it will be improved with time).
    """
    options = {
        "implementation": (
            "point_scale",
            "distributed",
            "Spatial_propagation",
        ),
        "parallelization": ("sequential", "multiprocessing", "HPC.array"),
        "da_algorithm": (
            "PF",
            "EnKF",
            "IEnKF",
            "PBS",
            "ES",
            "IES",
            "deterministic_OL",
            "IES-MCMC_AI",
            "IES-MCMC",
            "AdaPBS",
            "ProPBS",
            "PIES",
        ),
        "resampling_algorithm": (
            "bootstrapping",
            "residual_resample",
            "stratified_resample",
            "systematic_resample",
            "no_resampling",
        ),
    }
    for name, values in options.items():
        if getattr(cfg, name) not in values:
            raise Exception(
                "{} must be one of {}, not {!r}".format(
                    name, ", ".join(values), getattr(cfg, name)
                )
            )

    if not glob.glob(os.path.join(cfg.nc_forcing_path, "*.nc")):
        raise Exception("Forcing files not found in " + cfg.nc_forcing_path)

    if (
        cfg.implementation == "Spatial_propagation"
        and cfg.da_algorithm in ("ES", "EnKF")
        and cfg.max_iterations != 1
    ):
        raise Exception(
            "Spatial_propagation runs max_iterations iterations: set "
            "max_iterations = 1 for ES and EnKF (or use IES and IEnKF)"
        )

    if cfg.implementation == "Spatial_propagation" and (
        cfg.parallelization not in ("multiprocessing", "HPC.array")
    ):
        raise Exception(
            "Spatial_propagation runs with parallelization = "
            '"multiprocessing" or "HPC.array" (nprocess = 1 to run in '
            "sequence); it did nothing with " + str(cfg.parallelization)
        )

    if (
        cfg.resampling_algorithm != "no_resampling"
        and cfg.da_algorithm
        not in ("PF", "PBS", "PIES", "ProPBS", "deterministic_OL")
    ):
        print(
            "resampling_algorithm does nothing with {}: all its members have "
            "the same weight (only PF, PBS, PIES and ProPBS give "
            "weights)".format(cfg.da_algorithm)
        )

    # the covariance of the parameters needs more particles than parameters
    particles = cfg.ensemble_members
    if cfg.da_algorithm == "AdaPBS":  # it only uses the best ones
        particles = int(np.round(cfg.Neffthrs * particles))
    if (
        cfg.da_algorithm in ("AdaPBS", "ProPBS", "PIES")
        and particles <= len(cfg.vars_to_perturbate)
    ):
        raise Exception(
            "{} needs more ensemble_members: {} particles (Neffthrs * "
            "ensemble_members with AdaPBS) are not enough for the covariance "
            "of {} vars_to_perturbate".format(
                cfg.da_algorithm, particles, len(cfg.vars_to_perturbate)
            )
        )

    if (
        cfg.da_algorithm == "PF"
        and cfg.resampling_algorithm == "no_resampling"
    ):
        print(
            'PF with resampling_algorithm = "no_resampling": the observations '
            "do not change the states of the next DA windows. To run it as a "
            'filter use another resampling_algorithm, with "prior" or '
            '"posterior" in DAW_parameters (with "keep" they collapse)'
        )

    # The repeated members have the same parameters, and these algorithms
    # need their covariance
    if "keep" in cfg.DAW_parameters and (
        cfg.da_algorithm == "AdaPBS"  # it always resamples
        or (
            cfg.da_algorithm in ("ProPBS", "PIES")
            and cfg.resampling_algorithm != "no_resampling"
        )
    ):
        print(
            '{} with "keep" in DAW_parameters: the resampling can leave all '
            "the members with the same parameters. If the run stops with "
            '"Singular matrix", or never finishes (AdaPBS), use "prior" or '
            '"posterior"'.format(cfg.da_algorithm)
        )

    if cfg.filter_DAW is not None and cfg.da_algorithm not in (
        "PF",
        "EnKF",
        "IEnKF",
        "deterministic_OL",
    ):
        raise Exception(
            "filter_DAW is only for the filters (PF, EnKF and IEnKF), {} "
            "always uses the whole season: set filter_DAW = None".format(
                cfg.da_algorithm
            )
        )

    if cfg.load_prev_run and cfg.implementation == "Spatial_propagation":
        raise Exception(
            "Disable Spatial_propagation if load_prev_run is "
            " enabled, even considering that load_prev_run "
            "supports simulations generated from "
            "Spatial_propagation simulation."
        )
    if cfg.timeout and cfg.MPI:
        warnings.warn("timeout is ignored with MPI")

    member_processes = getattr(cfg, "member_processes", None)
    if member_processes is not None:
        if not isinstance(member_processes, int) or member_processes < 1:
            raise Exception(
                "member_processes must be None or an integer >= 1, not "
                + repr(member_processes)
            )
        if cfg.MPI and member_processes > 1:
            warnings.warn(
                "member_processes is ignored with MPI: the members run in "
                "the process of each cell"
            )

    streams = getattr(cfg, "SMRT_n_max_stream", None)
    if streams is not None and (
        isinstance(streams, bool) or not isinstance(streams, int) or streams < 2
    ):
        raise Exception(
            "SMRT_n_max_stream must be None or an integer >=2, not "
            + repr(streams)
        )

    if cfg.ensemble_members < 2 and cfg.da_algorithm != "deterministic_OL":
        raise Exception(
            "ensemble_members must be at least 2: one member has no "
            "ensemble spread to assimilate the observations"
        )

    if cfg.parallelization == "HPC.array" and cfg.numerical_model == "FSM2":
        fsm_filename = model.model_binary_path()
        if os.path.isfile(fsm_filename):
            warnings.warn("FSM binary exists, reusing compile options")

    if cfg.write_stat_full and cfg.restart_run:
        raise Exception("write_stat_full and restart_run cannot be activated \
                simultaneously. To be implemented.")

    if cfg.write_stat_daily and cfg.restart_run:
        raise Exception("write_stat_daily and restart_run cannot be activated \
                simultaneously. To be implemented.")
    if (
        cfg.da_algorithm not in ["ES", "IES", "EnKF", "IEnKF"]
        and cfg.implementation == "Spatial_propagation"
    ):
        raise Exception("Spatial_propagation needs ES/IES or EnKF/IEnKF")

    if cfg.implementation == "Spatial_propagation":
        empty = len(get_dates_obs()) - len(domain_obs_dates())
        if empty:
            warnings.warn(
                "{} dates of dates_obs without observations in the domain "
                "are ignored (they do not cut the DA windows)".format(empty)
            )

    if cfg.spatial_in_mem and cfg.parallelization == "HPC.array":
        raise Exception("spatial_in_mem not compatible with HPC.array")

    if (
        cfg.spatial_in_mem
        and cfg.restart_run
        and cfg.implementation == "Spatial_propagation"
    ):
        raise Exception(
            "restart_run needs spatial_in_mem = False: the ensembles of the "
            "previous windows were only kept in memory"
        )

    if len(cfg.obs_error_var_names) < len(cfg.var_to_assim):
        raise Exception(
            "obs_error_var_names needs one name per var_to_assim (they are "
            "also the DA_Results columns of the errors)"
        )

    if len(cfg.DAW_parameters) != len(cfg.vars_to_perturbate) or not set(
        cfg.DAW_parameters
    ) <= {"keep", "prior", "posterior"}:
        raise Exception(
            'DAW_parameters needs one value ("keep", "prior" or "posterior") '
            "per vars_to_perturbate"
        )

    if cfg.implementation == "Spatial_propagation" and len(cfg.c) not in (
        1,
        len(cfg.vars_to_perturbate),
    ):
        raise Exception(
            "c needs one cut-off distance per vars_to_perturbate (or one "
            "for all of them)"
        )

    # Otherwise every cell fails the update ("Cell not updated") and the run
    # ends with the prior
    if cfg.implementation == "Spatial_propagation" and (
        isinstance(cfg.var_to_prop, str)
        or any(v not in cfg.var_to_assim for v in cfg.var_to_prop)
    ):
        raise Exception(
            "var_to_prop must be a list with variables of var_to_assim "
            "({}), not {!r}".format(cfg.var_to_assim, cfg.var_to_prop)
        )

    if cfg.numerical_model == "SNOWPACK":
        soil_t0 = cfg.SOIL_T0
        if soil_t0 != "MAAT" and (
            isinstance(soil_t0, bool)
            or not isinstance(soil_t0, (int, float))
            or not 200 < soil_t0 < 320
        ):
            raise Exception(
                'SOIL_T0 must be a temperature in K (e.g. 273.15) or "MAAT"'
            )

    missing =[v for v in cfg.var_to_assim if v not in model.model_columns]
    if missing:
        raise Exception(
            "{} not simulated by {}, var_to_assim from {}".format(
                missing, cfg.numerical_model, list(model.model_columns)
            )
        )

    # An observation before date_ini would silently go to the first timestep
    # (and one after date_end gives an IndexError)
    date_ini = dt.datetime.strptime(cfg.date_ini, "%Y-%m-%d %H:%M")
    date_end = dt.datetime.strptime(cfg.date_end, "%Y-%m-%d %H:%M")
    outside = [d for d in get_dates_obs() if not date_ini <= d <= date_end]
    if outside:
        raise Exception(
            "{} dates_obs out of date_ini - date_end (first: {}). Remove "
            "them and their observation files".format(len(outside), outside[0])
        )

    # An observation between two timesteps goes to the next one
    timesteps = set(generate_dates(date_ini, date_end))
    off_grid = [d for d in get_dates_obs() if d not in timesteps]
    if off_grid:
        warnings.warn(
            "{} dates_obs are not timesteps of the simulation (date_ini + "
            "n * dt; first: {}); they are assimilated at the next "
            "timestep".format(len(off_grid), off_grid[0])
        )

    # Two dates in the same timestep: obs_array keeps only the last one
    del_t = generate_dates(date_ini, date_end)
    steps, counts = np.unique(
        np.searchsorted(del_t, get_dates_obs()), return_counts=True
    )
    if (counts > 1).any():
        raise Exception(
            "{} timesteps get more than one date of dates_obs (first: {}): "
            "only the observation file of the last one would be used. Remove "
            "the repeated dates and their files".format(
                (counts > 1).sum(), del_t[steps[counts > 1][0]]
            )
        )

    check_obs_times()
    if cfg.r_cov == "dynamic_error" and cfg.da_algorithm != "deterministic_OL":
        check_obs_errors()

    # dIm and snow17 have no SMRT coupling: run_smrt was silently ignored
    if cfg.run_smrt and import_smrt() is None:
        raise Exception(
            "run_smrt is available with FSM2, FSM2mem and SNOWPACK, not with "
            + cfg.numerical_model
        )

    # k in all the layers, or k_factor with a k per layer
    k_layers = getattr(cfg, "SMRT_k_layers", False)
    if k_layers and cfg.numerical_model != "SNOWPACK":
        raise Exception(
            "SMRT_k_layers is only available with SNOWPACK, not with "
            + cfg.numerical_model
        )
    if k_layers and "k" in cfg.vars_to_perturbate:
        raise Exception(
            "vars_to_perturbate: use k_factor instead of k with "
            "SMRT_k_layers = True"
        )
    if not k_layers and "k_factor" in cfg.vars_to_perturbate:
        raise Exception(
            "vars_to_perturbate: k_factor needs SMRT_k_layers = True (only "
            "with SNOWPACK); use k instead"
        )

    smrt_hour = getattr(cfg, "SMRT_daily_hour", None)
    if smrt_hour is not None:
        if cfg.da_algorithm != "deterministic_OL":
            raise Exception(
                "SMRT_daily_hour is only available with deterministic_OL"
            )
        if isinstance(smrt_hour, bool) or smrt_hour not in range(24):
            raise Exception(
                "SMRT_daily_hour must be an hour of the day, 0 to 23, or None"
            )
        if not cfg.run_smrt:
            warnings.warn("SMRT_daily_hour is ignored with run_smrt=False")

    # Perturbations that do not fit constants.py (nonsense forcing)
    import modules.met_tools as met

    for message in met.check_perturbation_strategies():
        warnings.warn(message)


def last_line(filename):
    with open(filename, "r") as file:
        lines = file.readlines()
        if lines:
            return lines[-1]
        else:
            return None


def return_step_j(logfile):
    try:
        # last line of the log
        last = last_line(logfile)

        # step and j of the last line, if any
        if last:
            match = re.search(r"step:\s*(\d+)\s*-\s*j:\s*(\d+)", last)
            if match:
                step = int(match.group(1))
                j = int(match.group(2))
        else:
            # log file empty or innexsitent
            step = 0
            j = 0

        return step, j
    except Exception:
        step = 0
        j = 0
        print(
            "Not possible to restart, check spatiallogfile.txt for errors.",
            "Starting simulation from the beginning",
        )
        return step, j


def change_chunk_size_nccopy(input_file):
    # nccopy is distributed with the netCDF C utilities. It is not always
    # available (especially on Windows), so this is a best-effort helper.
    nccopy = shutil.which("nccopy")
    if nccopy is None and os.name == "nt":
        # The conda environment is not necessarily activated: look for the
        # executable shipped with it explicitly.
        for candidate in (
            os.path.join(sys.prefix, "Library", "bin", "nccopy.exe"),
            os.path.join(sys.prefix, "Scripts", "nccopy.exe"),
        ):
            if os.path.isfile(candidate):
                nccopy = candidate
                break
    if nccopy is None:
        warnings.warn(
            "nccopy was not found in PATH. Skipping chunk optimization for "
            + input_file
        )
        return

    # Open the input NetCDF file to get dimension sizes
    with nc.Dataset(input_file, "r") as dataset:
        # Determine chunk sizes based on dimensions
        chunk_sizes = {
            dim: min(50, len(dataset.dimensions[dim]))
            for dim in dataset.dimensions
        }

    # Build the nccopy command to copy to a temporary file
    temp_file = input_file + ".temp"
    command = [
        nccopy,
        "-c",
        ",".join(f"{dim}/{size}" for dim, size in chunk_sizes.items()),
        input_file,
        temp_file,
    ]

    # Execute the command
    try:
        subprocess.run(command, check=True)

        # Replace the original file with the temporary file
        os.replace(temp_file, input_file)
        print("Chunking successful.")

    except (subprocess.CalledProcessError, OSError) as e:
        print(f"Error: {e}")
        print(
            f"Not possible to chunk file: {input_file}."
            "Manual chunking is recommended"
        )
        try:
            os.remove(temp_file)
        except OSError:
            pass


def io_write(filename_or_obj, obj=None, codec="lz4", clevel=3, in_mem=False):
    """
    Serialize and compress an object with pickle + blosc.
    in_mem=True: returns the bytes.
    in_mem=False: writes the file filename_or_obj.
    """
    pickled = pickle.dumps(
        filename_or_obj if in_mem else obj, protocol=pickle.HIGHEST_PROTOCOL
    )

    compressed = blosc.compress(pickled, cname=codec, clevel=clevel)

    if in_mem:
        return compressed
    else:
        # Written under another name and renamed when complete: the HPC.array
        # tasks that count the files, and restart_run, never see half a file
        tmp_name = "{}.{}.tmp".format(filename_or_obj, os.getpid())
        with open(tmp_name, "wb") as f:
            f.write(compressed)
        os.replace(tmp_name, filename_or_obj)


def io_read(source, in_mem=False):
    """
    Read an object written by io_write.
    in_mem=True: source are the bytes.
    in_mem=False: source is the file name.
    """
    if in_mem:
        compressed = source
    else:
        with open(source, "rb") as f:
            compressed = f.read()

    decompressed = blosc.decompress(compressed)
    return pickle.loads(decompressed)


def reduce_size_state(df_state, observations):

    var_to_assim = cfg.var_to_assim
    df_state = df_state.copy()

    for count, col in enumerate(df_state.columns):

        if col in var_to_assim:
            pos = var_to_assim.index(col)
            mask = np.ones(len(df_state.index), bool)

            if observations.ndim > 1:

                mask[~np.isnan(observations[:, pos])] = 0
            else:
                mask[~np.isnan(observations)] = 0

            df_state.loc[mask, col] = np.nan

        else:

            df_state[col] = np.nan

    return df_state


def downcast_output(output):
    # Save some space
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for n in output.keys():

            value = output[n]
            if isinstance(value, dict):
                output[n] = {
                    key: pdc.downcast(item, numpy_dtypes_only=True)
                    for key, item in value.items()
                }
            else:
                output[n] = pdc.downcast(value, numpy_dtypes_only=True)
    return output


def downcast_forcing(forcing_df):
    """
    Save some space in a table of forcing. The variables and the parameters
    stay at least as float32: numba does not support float16 (e.g. all the
    temperatures multiple of 0.5 K), and a column of zeros as uint8 overflows
    when it is multiplied by dt. The date columns can be small integers.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forcing_df = pdc.downcast(forcing_df, numpy_dtypes_only=True)

    for name in forcing_df.columns.difference(["year", "month", "day",
                                               "hours"]):
        if forcing_df[name].dtype not in (np.float32, np.float64):
            forcing_df[name] = forcing_df[name].astype(np.float32)
    return forcing_df


def second_order(state, year, month, day, hour):
    """
    DAsord: add the variables cfg.DAord_names to a model output with
    snd_ord (modules/user_optional_fns.py), which can compute anything from
    the output of the model. The outputs do not keep the time, so snd_ord also
    gets the year, month, day and hour of each row as columns (int64: the
    forcing may keep them as small integers, e.g. int16); they are removed
    afterwards, as any other column that is not in DAord_names.
    """
    from modules.user_optional_fns import snd_ord

    df = state.copy()
    for name, values in zip(
        ("year", "month", "day", "hour"), (year, month, day, hour)
    ):
        df[name] = np.asarray(values).astype("int64")

    df = snd_ord(df)

    missing = [name for name in cfg.DAord_names if name not in df.columns]
    if missing:
        raise Exception(
            "DAsord: snd_ord (modules/user_optional_fns.py) did not add "
            + ", ".join(missing)
            + " (DAord_names)"
        )

    return df[list(state.columns) + list(cfg.DAord_names)]


def chunker(seq, size):
    """Split a list into chunks of size `size`."""
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def pool_wrap(func, inputs, nprocess, timeout=None, tasks_per_process=4):
    """
    Run func in parallel with starmap.
    inputs: list of tuples (the arguments of each call).
    Returns the list of results of func.
    """
    # Cells per task as the default of starmap (4 tasks per process).
    # With multiprocessing each process gets them consecutive (the order
    # of expand_grid), so it reads their forcing in one pass. HPC.array
    # tasks get every n-th cell: one cell per pass, as before. Arguments
    # shared by all the cells (e.g. the ensembles with spatial_in_mem) are
    # sent once per task, not once per cell.
    chunksize = max(1, -(-len(inputs) // (tasks_per_process * nprocess)))
    block = chunksize if cfg.parallelization == "multiprocessing" else 1
    initargs = (block, os.environ.get("MUSA_RUN_ID"))

    if cfg.MPI:
        with MPIPoolExecutor(
            initializer=set_forcing_block, initargs=initargs
        ) as pool:
            # list: get the results here, so that an error in a worker stops
            # MuSA as with multiprocessing (nobody reads a lazy iterator
            # when in_mem = False, and its errors were lost). No timeout:
            # it is ignored with MPI (see pre_cheks), the pool cannot kill
            # its workers
            return list(pool.starmap(func, inputs, chunksize=chunksize))

    # ProcessPoolExecutor instead of multiprocessing.Pool: if a worker dies
    # (e.g. killed when out of memory, or a crash in compiled code) the Pool
    # waits forever, the executor raises BrokenProcessPool
    executor = ProcessPoolExecutor(
        # Windows supports at most 61 workers
        max_workers=min(nprocess, 61) if os.name == "nt" else nprocess,
        mp_context=mp.get_context(),  # spawn, see main.py
        initializer=_cell_process_init,
        initargs=initargs,
    )
    try:
        # timeout: for the whole chunk, from now
        results = list(
            executor.map(
                func, *zip(*inputs), timeout=timeout, chunksize=chunksize
            )
        )
    except BrokenProcessPool as error:
        _stop_executor(executor)
        raise Exception(
            "A worker process of the pool died (e.g. out of memory or a "
            "crash of the model); see the messages above"
        ) from error
    except BaseException:  # errors in func, timeout, Ctrl+C
        _stop_executor(executor)
        raise
    executor.shutdown(wait=True)
    return results


def exit_with_parent():
    """
    Pool initializer: exit when the process that owns the pool ends, also if
    it is killed. Nothing else would stop this one, and it keeps its memory.
    """
    parent = mp.parent_process()
    threading.Thread(
        target=lambda: (parent.join(), os._exit(1)), daemon=True
    ).start()


def _cell_process_init(*args):
    exit_with_parent()
    set_forcing_block(*args)


class CellTask:
    """
    func of a cell (its first two arguments are lat_idx, lon_idx). An error
    in a worker gets a note with the cell, shown in the traceback: with
    thousands of cells there was no way to know which one failed.
    """

    def __init__(self, func):
        self.func = func

    def __call__(self, *args):
        try:
            return self.func(*args)
        except Exception as error:
            if hasattr(error, "add_note"):  # Python >= 3.11
                error.add_note(
                    "MuSA cell: lat_idx = {}, lon_idx = {}".format(
                        args[0], args[1]
                    )
                )
            raise


def _stop_executor(executor):
    """Stop a ProcessPoolExecutor without waiting for its running tasks."""
    if hasattr(executor, "terminate_workers"):  # Python >= 3.14
        executor.terminate_workers()
    else:
        for process in list(executor._processes.values()):
            process.terminate()
        executor.shutdown(wait=True, cancel_futures=True)
    gc.collect()


def safe_pool(func, inputs, nprocess, in_mem=False):
    """
    Run func in parallel, in chunks of cells_per_process * nprocess cells.
    in_mem=True: returns a dict with the results of all the chunks.
    in_mem=False: returns None (the results are files).

    inputs is a list of lists, one per argument of func:
        inputs = [arg1_list, arg2_list, ...]
    """
    # lists, not iterators (they are sliced below)
    inputs = [list(arg) for arg in inputs]

    # the first two arguments are the cell (lat_idx, lon_idx): say which
    # one failed
    func = CellTask(func)

    cells_per_process = cfg.cells_per_process or 1
    timeout = cfg.timeout

    ncellsmax = cells_per_process * nprocess

    # chunks of every argument
    inputs_chunks = [chunker(arg, ncellsmax) for arg in inputs]
    nchunks = len(inputs_chunks[0])

    results_dict = {} if in_mem else None

    # In memory, every task gets the ensembles of all the cells (one of the
    # arguments): one task per process sends them nprocess times per chunk
    # instead of 4 * nprocess. The results do not depend on the tasks.
    tasks_per_process = 1 if in_mem else 4

    for chunk_id in range(nchunks):

        # tuples of arguments for starmap
        chunk_args = [arg_chunks[chunk_id] for arg_chunks in inputs_chunks]
        chunk_input = list(zip(*chunk_args))

        # Retry if the pool freezes.
        # timeout is for the whole chunk, not per cell: a chunk that times
        # out again and again is not frozen, it needs more time. Give up
        # then instead of restarting it forever
        max_attempts = 3
        attempt = 0
        while True:
            try:
                results = pool_wrap(
                    func,
                    chunk_input,
                    nprocess,
                    timeout=timeout,
                    tasks_per_process=tasks_per_process,
                )

                if in_mem:
                    for r in results:
                        if isinstance(r, dict):
                            results_dict.update(r)
                        else:
                            # not a dict: key by position
                            results_dict[len(results_dict)] = r

                break  # chunk done, next one

            except TimeoutError:
                attempt = attempt + 1
                if attempt >= max_attempts:
                    raise Exception(
                        "Chunk {} ({} cells) did not finish in timeout = {} "
                        "s, {} times in a row. timeout is the maximum time "
                        "of a whole chunk of cells_per_process * nprocess "
                        "cells: increase it or set timeout = None".format(
                            chunk_id, len(chunk_input), timeout, max_attempts
                        )
                    )
                print("Pool frozen. Restarting chunk", chunk_id)
                time.sleep(2)
                continue

    return results_dict


def get_dates_obs():

    dates_obs = cfg.dates_obs

    if type(dates_obs) is list:

        dates_obs.sort()
        dates_obs = np.asarray(
            [
                dt.datetime.strptime(date, "%Y-%m-%d %H:%M")
                for date in dates_obs
            ]
        )
    elif type(dates_obs) is str:

        dates_obs = pd.read_csv(dates_obs, header=None)
        dates_obs = sorted(dates_obs.iloc[:, 0].tolist())
        dates_obs = np.asarray(
            [
                dt.datetime.strptime(date, "%Y-%m-%d %H:%M")
                for date in dates_obs
            ]
        )

    else:
        raise Exception("Bad obs date format")

    return dates_obs


def check_obs_times():
    """
    The observation files go to dates_obs in alphabetical order. If they have
    a time variable, warn when one of them is nearer another date of dates_obs
    than its own (e.g. a renamed file shifts the observations).
    """
    files = sorted(glob.glob(os.path.join(cfg.nc_obs_path, "*.nc")))
    times, names = [], []
    for ncfile in files:
        with nc.Dataset(ncfile) as ds:
            time_var = ds.variables.get("time")
            if time_var is None or not hasattr(time_var, "units"):
                return  # files without time: nothing to compare
            times.extend(
                nc.num2date(
                    time_var[:],
                    time_var.units,
                    getattr(time_var, "calendar", "standard"),
                    only_use_cftime_datetimes=False,
                    only_use_python_datetimes=True,
                )
            )
            names.extend([os.path.basename(ncfile)] * len(time_var))

    dates = get_dates_obs()
    if not times or len(times) != len(dates):
        return  # obs_array stops with another number of observations

    times = np.array(times, dtype="datetime64[s]")
    dates = np.array(dates, dtype="datetime64[s]")
    gap = np.abs(times - dates)
    # dates_obs are sorted: a nearer date is the previous or the next one
    wrong = np.zeros(len(dates), dtype=bool)
    wrong[1:] |= np.abs(times[1:] - dates[:-1]) < gap[1:]
    wrong[:-1] |= np.abs(times[:-1] - dates[1:]) < gap[:-1]
    if wrong.any():
        k = np.flatnonzero(wrong)[0]
        warnings.warn(
            "The observation files go to dates_obs in alphabetical order, "
            "and {} of them have a time nearer another date of dates_obs "
            "(first: {} has {} and goes to {}). Check the names of the "
            "files and dates_obs (or the time of the files, if it is not "
            "the time of the observations)".format(
                wrong.sum(), names[k], times[k], dates[k]
            )
        )


def active_cells():
    """Cells to run (lat, lon): where the mask is 1, or all without mask."""
    shape = get_dims()
    if not cfg.nc_maks_path:
        return np.ones(shape, dtype=bool)
    with nc.Dataset(cfg.nc_maks_path) as ds:
        mask = np.ma.filled(ds.variables["mask"][:].astype(float), np.nan)
    return (mask == 1).reshape(shape)


def check_obs_errors():
    """dynamic_error: stop if an observation to assimilate has no error."""
    if cfg.implementation == "point_scale":
        cells, active = (slice(None), *nc_idx()), True
    else:
        cells, active = slice(None), active_cells()

    for ncfile in sorted(glob.glob(os.path.join(cfg.nc_obs_path, "*.nc"))):
        with nc.Dataset(ncfile) as ds:
            for var, err_var in zip(cfg.obs_var_names, cfg.obs_error_var_names):
                if var not in ds.variables or err_var not in ds.variables:
                    continue  # obs_array explains the problem
                observed = ~np.isnan(fill_nan(ds.variables[var][cells]))
                no_error = np.isnan(fill_nan(ds.variables[err_var][cells]))
                wrong = np.sum(observed & no_error & active)
                if wrong:
                    raise Exception(
                        "{}: {} observations of {} without error ({} is NaN). "
                        "With r_cov = 'dynamic_error' every observation needs "
                        "its error: add it, or remove the observation".format(
                            ncfile, wrong, var, err_var
                        )
                    )


@lru_cache(maxsize=None)
def _n_obs_dates(ncfile, name):
    """Number of dates of an observation file."""
    with nc.Dataset(ncfile) as ds:
        return len(ds.variables[name]) if name in ds.variables else 0


def obs_array(dates_obs, lat_idx, lon_idx, window=None):
    """
    Observations of a cell and their errors in every timestep. With window
    (first and last date) only the files with dates in it are read, and the
    other dates are NaN.
    """
    nc_obs_path = cfg.nc_obs_path
    obs_var_names = cfg.obs_var_names
    date_ini = cfg.date_ini
    date_end = cfg.date_end
    r_cov = cfg.r_cov

    date_ini = dt.datetime.strptime(date_ini, "%Y-%m-%d %H:%M")
    date_end = dt.datetime.strptime(date_end, "%Y-%m-%d %H:%M")

    del_t = generate_dates(date_ini, date_end)
    obs_idx = np.searchsorted(del_t, dates_obs)

    files = sorted(glob.glob(os.path.join(nc_obs_path, "*.nc")))

    if not files:
        raise Exception("Observation files not found")

    n_times = len(del_t)
    n_vars = len(obs_var_names)

    # final matrices
    obs_matrix = np.full((n_times, n_vars), np.nan)
    error_matrix = np.full((n_times, n_vars), np.nan)

    # values of every file
    obs_storage = {var: [] for var in obs_var_names}

    if r_cov == "dynamic_error":
        error_storage = {err_var: [] for err_var in cfg.obs_error_var_names}

    # every file is read once
    n_read = 0
    for ncfile in files:

        if window is not None:
            n = _n_obs_dates(ncfile, obs_var_names[0])
            dates = dates_obs[n_read:n_read + n]
            n_read += n
            if n and not any(window[0] <= d <= window[1] for d in dates):
                for var in obs_var_names:
                    obs_storage[var].append(np.full(n, np.nan))
                if r_cov == "dynamic_error":
                    for err_var in cfg.obs_error_var_names:
                        error_storage[err_var].append(np.full(n, np.nan))
                continue

        with nc.Dataset(ncfile) as ds:

            # Clear message instead of a KeyError if a variable is missing
            names = list(obs_var_names)
            if r_cov == "dynamic_error":
                names = names + list(cfg.obs_error_var_names)
            missing = [name for name in names if name not in ds.variables]
            if missing:
                raise Exception(
                    "{} not found in {} (obs_var_names, and "
                    "obs_error_var_names with r_cov = 'dynamic_error')".format(
                        missing, ncfile
                    )
                )

            # observations
            for var in obs_var_names:

                values = ds.variables[var][:, lat_idx, lon_idx]
                obs_storage[var].append(fill_nan(values))

            # dynamic errors
            if r_cov == "dynamic_error":

                for err_var in cfg.obs_error_var_names:

                    values = ds.variables[err_var][:, lat_idx, lon_idx]
                    error_storage[err_var].append(fill_nan(values))

    # final matrices
    for cont, obs_var in enumerate(obs_var_names):

        obs_values = np.concatenate(obs_storage[obs_var])
        if len(obs_values) != len(obs_idx):
            raise Exception(
                "{} dates in dates_obs and {} in the observation files".format(
                    len(obs_idx), len(obs_values)
                )
            )

        obs_vector = np.full(n_times, np.nan)
        obs_vector[obs_idx] = obs_values

        obs_matrix[:, cont] = obs_vector

        if r_cov == "dynamic_error":

            err_var = cfg.obs_error_var_names[cont]

            err_values = np.concatenate(error_storage[err_var])

            err_vector = np.full(n_times, np.nan)
            err_vector[obs_idx] = err_values

        else:

            err_vector = np.full(n_times, np.nan)
            err_vector[obs_idx] = r_cov[cont]

        error_matrix[:, cont] = err_vector

    # 1-D if there is one observed variable
    obs_matrix = np.squeeze(obs_matrix)
    error_matrix = np.squeeze(error_matrix)

    # numerical problems when R = 0
    error_matrix = error_matrix + np.finfo(error_matrix.dtype).eps

    return obs_matrix, error_matrix


_DOMAIN_OBS = {}


def domain_obs_dates():
    """
    Dates of dates_obs with some observation (any of obs_var_names) in an
    active cell of the mask. Spatial_propagation cuts the DA windows, shared
    by all the cells, only at these dates. The files are read once per
    process.
    """
    key = (cfg.nc_obs_path, cfg.nc_maks_path, tuple(cfg.obs_var_names))

    if key not in _DOMAIN_OBS:

        active = active_cells()
        has_data = []
        files = sorted(glob.glob(os.path.join(cfg.nc_obs_path, "*.nc")))
        try:
            for ncfile in files:
                with nc.Dataset(ncfile) as ds:
                    file_data = None
                    for var in cfg.obs_var_names:
                        values = np.ma.filled(
                            ds.variables[var][:].astype(float), np.nan
                        )  # (time, lat, lon)
                        finite = np.isfinite(values) & active
                        finite = finite.reshape(len(finite), -1).any(axis=1)
                        file_data = (
                            finite if file_data is None else file_data | finite
                        )
                    has_data.extend(file_data)
        except (KeyError, ValueError):
            has_data = []

        dates_obs = get_dates_obs()
        if len(has_data) == len(dates_obs):
            _DOMAIN_OBS[key] = {d for d, h in zip(dates_obs, has_data) if h}
        else:  # obs_array explains the problem
            _DOMAIN_OBS[key] = set(dates_obs)

    return _DOMAIN_OBS[key]


def generate_dates(date_ini, date_end, timestep=None):
    """
    Generate a list of dates starting from date_ini to date_end with a given
    timestep in seconds.

    Args:
        date_ini (datetime): Start date and time.
        date_end (datetime): End date and time.
        timestep (int): Timestep in seconds (cfg.dt if None).

    Returns:
        numpy.ndarray: Array of datetime objects.

    Raises:
        Exception: If the final date in the array does not match date_end.
    """
    if timestep is None:  # read at call time, not when importing
        timestep = cfg.dt
    if not isinstance(timestep, (int, float)) or timestep <= 0:
        raise ValueError("timestep must be a positive number in seconds.")

    del_t = [date_ini]
    date_time = date_ini
    time_delta = dt.timedelta(seconds=timestep)

    while date_time < date_end:
        date_time += time_delta
        if date_time <= date_end:
            del_t.append(date_time)

    if date_end != del_t[-1]:
        raise Exception("Wrong date_ini or date_end (or both), \
                        not compatible with the given timestep.")

    return np.asarray(del_t)


def _forcing_cache_key(nc_forcing_path, lat_idx, lon_idx, date_ini, date_end):
    return (
        nc_forcing_path,
        int(lat_idx),
        int(lon_idx),
        str(date_ini),
        str(date_end),
    )


# Single-cell cache filled by cache_forcing_arrays(). Only the most recently
# primed cell is kept so long sequential runs do not accumulate memory.
_FORCING_CACHE = {}

# cache_forcing_arrays() reads, in each pass over the files, the forcing of
# the next _FORCING_BLOCK_CELLS cells in the order of expand_grid (latitude
# first, then longitude): opening the files costs much more than reading them.
# safe_pool sets it to the number of consecutive cells that each process gets;
# 1 (the default) reads one cell per pass. Only the last block is kept.
_FORCING_BLOCK = {}
_FORCING_BLOCK_CELLS = 1


def set_forcing_block(ncells, run_id=None):
    """
    Pool initializer: cells read per pass over the forcing files, and the
    id of the run (MPI workers do not inherit it from the environment).
    """
    global _FORCING_BLOCK_CELLS
    _FORCING_BLOCK_CELLS = max(1, int(ncells))
    if run_id:
        os.environ["MUSA_RUN_ID"] = run_id


def check_hpc_task(task_number, task_id):
    """HPC.array tasks are numbered from 1 (task_id is that number - 1)."""
    if not 0 <= task_id < task_number:
        raise Exception(
            "HPC.array: task {} of {}. The tasks are numbered from 1 to the "
            "number of tasks (e.g. #SBATCH --array=1-{}): with other numbers "
            "the cells of some tasks are not run".format(
                task_id + 1, task_number, task_number
            )
        )


# Spatial_propagation reads the forcing of every cell in every DA window.
# The first window keeps a copy of it for the others in a folder of this run
# (MUSA_RUN_ID, set by main.py), removed at the end. Intermediate files of
# other runs are only read with restart_forcing.
def _run_forcing_file(final_directory):
    run_id = os.environ.get("MUSA_RUN_ID")
    if not run_id:
        return None
    folder, name = os.path.split(final_directory)
    return os.path.join(folder, "run_" + run_id, name)


# Increase it when the content of the intermediate forcing changes, so
# restart_forcing does not reuse the files of an older MuSA
_FORCING_CACHE_VERSION = 2


def _forcing_source():
    """What the intermediate forcing was read from (restart_forcing)."""
    import constants as cnt

    # Parameters of the models, forcing_offset and forcing_multiplier (not the
    # perturbations). As text: pandas copies the attributes of a table in
    # every operation
    constants = {
        name: value for name, value in vars(cnt).items()
        if isinstance(value, (int, float)) or name.startswith("forcing_")
    }
    return (
        _FORCING_CACHE_VERSION,
        cfg.nc_forcing_path, cfg.date_ini, cfg.date_end, cfg.dt,
        cfg.numerical_model,
        cfg.SOIL_T0,  # Tsoil0 of SNOWPACK
        cfg.run_smrt,  # k of SNOWPACK
        getattr(cfg, "SMRT_k_layers", False),  # k_factor instead of k
        repr((cfg.forcing_var_names, cfg.param_var_names, constants)),
    )


def read_intermediate_forcing(final_directory, step):
    """Forcing of the cell already read, or None (see above)."""
    if cfg.restart_forcing and os.path.exists(final_directory):
        forcing_df = io_read(final_directory)
        # a file of a run with another period, forcing or model is not used
        if forcing_df.attrs.get("musa_source") == _forcing_source():
            return forcing_df
        warnings.warn(
            "restart_forcing: intermediate forcing of another forcing, "
            "period, model, SOIL_T0, run_smrt, SMRT_k_layers or constants.py "
            "(or an older MuSA); reading the forcing files"
        )
    run_file = _run_forcing_file(final_directory)
    if (
        cfg.implementation == "Spatial_propagation"
        and step != 0
        and run_file
        and os.path.exists(run_file)
    ):
        return io_read(run_file)
    return None


def write_intermediate_forcing(final_directory, forcing_df):
    """save_int_forcing, and the copy of this run (Spatial_propagation)."""
    forcing_df.attrs["musa_source"] = _forcing_source()
    if cfg.save_int_forcing:
        io_write(final_directory, forcing_df)
    run_file = _run_forcing_file(final_directory)
    if cfg.implementation == "Spatial_propagation" and run_file:
        os.makedirs(os.path.dirname(run_file), exist_ok=True)
        io_write(run_file, forcing_df)


def remove_run_forcing():
    """Remove the forcing copies of this run (end of the run)."""
    run_id = os.environ.get("MUSA_RUN_ID")
    if run_id:
        shutil.rmtree(
            os.path.join(cfg.intermediate_path, "run_" + run_id),
            ignore_errors=True,
        )


def _forcing_block_window(lat_idx, lon_idx, n_lat, n_lon, ncells):
    """
    Rectangle (lat0, lat1, lon0, lon1) with the next ncells cells from
    (lat_idx, lon_idx) in the order of expand_grid. Short columns
    (n_lat < ncells) take whole columns of the next longitudes; otherwise
    only the rest of the column, so the block never exceeds 3 * ncells cells.
    """
    if n_lat >= ncells:
        return lat_idx, min(lat_idx + ncells, n_lat), lon_idx, lon_idx + 1
    rest = max(0, ncells - (n_lat - lat_idx))
    lon1 = min(lon_idx + 1 + -(-rest // n_lat), n_lon)
    lat0 = lat_idx if lon1 == lon_idx + 1 else 0
    return lat0, n_lat, lon_idx, lon1


def cache_forcing_arrays(
    nc_forcing_path, lat_idx, lon_idx, nc_var_names, date_ini, date_end
):
    """
    Read several forcing variables for one cell in a single pass over the
    files and cache them for nc_array_forcing().

    The forcing is stored as one NetCDF file per time chunk and each variable
    has its own HDF5 chunk. Reading variables one at a time re-opens and
    re-parses every file once per variable. Opening each file only once and
    extracting all the requested variables before closing it removes that
    repeated metadata cost, which dominates for small grids. The gain matters
    in the normal MuSA workflow, where every cell runs in its own process and
    otherwise repeats the same set of opens for its own (lat, lon).

    Parameters
    ----------
    nc_forcing_path : string
        Path of the netcdf files.
    lat_idx : int
        Netcdf latitude idx.
    lon_idx : int
        Netcdf longitude idx.
    nc_var_names : iterable of string
        Variables to read. Names absent from the files are ignored.
    date_ini : string
        First date of the forcing.
    date_end : string
        Last of the end of the forcing.

    Returns
    -------
    arrays : dict
        Mapping variable name -> np array. Missing variables are omitted.
    """
    date_ini_parsed = dt.datetime.strptime(date_ini, "%Y-%m-%d %H:%M")
    date_end_parsed = dt.datetime.strptime(date_end, "%Y-%m-%d %H:%M")
    del_t = generate_dates(date_ini_parsed, date_end_parsed)

    files = glob.glob(os.path.join(nc_forcing_path, "*.nc"))
    files.sort()

    # Preserve request order and drop duplicates.
    var_names = list(dict.fromkeys(nc_var_names))

    arrays = {}
    missing = set(var_names)
    if not files or not var_names:
        _FORCING_CACHE.clear()
        _FORCING_CACHE[
            _forcing_cache_key(nc_forcing_path, lat_idx, lon_idx, date_ini, date_end)
        ] = (arrays, missing)
        return arrays

    block_key = (
        nc_forcing_path, str(date_ini), str(date_end), tuple(var_names),
    )
    block = _FORCING_BLOCK.get(block_key)
    if block is None or not (
        block[0] <= lat_idx < block[1] and block[2] <= lon_idx < block[3]
    ):
        # The files share the same schema; use the first one to discard the
        # variables that this dataset does not provide.
        with nc.Dataset(files[0]) as first:
            available = [n for n in var_names if n in first.variables]
            shape = first.variables[available[0]].shape if available else ()
        if available:
            lat0, lat1, lon0, lon1 = _forcing_block_window(
                lat_idx, lon_idx, shape[1], shape[2], _FORCING_BLOCK_CELLS
            )
        else:
            lat0, lat1, lon0, lon1 = lat_idx, lat_idx + 1, lon_idx, lon_idx + 1

        data = {name: [] for name in available}

        for ncfile in files:
            with nc.Dataset(ncfile) as data_temp:
                # _FillValue (missing data) as NaN, which forcing_check finds
                for name in available:
                    data[name].append(
                        fill_nan(
                            data_temp.variables[name][:, lat0:lat1, lon0:lon1]
                        )
                    )

        data = {name: np.concatenate(data[name]) for name in available}
        block = (lat0, lat1, lon0, lon1, data)
        _FORCING_BLOCK.clear()
        _FORCING_BLOCK[block_key] = block

    missing.difference_update(block[4])
    for name, data_block in block[4].items():
        array_nc = data_block[:, lat_idx - block[0], lon_idx - block[2]].copy()

        check_forcing_period(len(array_nc), del_t)

        arrays[name] = array_nc

    _FORCING_CACHE.clear()
    _FORCING_CACHE[
        _forcing_cache_key(nc_forcing_path, lat_idx, lon_idx, date_ini, date_end)
    ] = (arrays, missing)

    return arrays


def nc_array_forcing(
    nc_forcing_path, lat_idx, lon_idx, nc_var_name, date_ini, date_end
):
    """
    Extract an array of forcing timesteps from an nc
    Parameters
    ----------
    nc_forcing_path : string
        Path of the netcdf.
    lat_idx : int
        Netcdf latitude idx.
    lon_idx : int
        Netcdf longitude idx.
    nc_var_name : string
        Netcdf variable name.
    date_ini : string
        First date of the forcing.
    date_end : string
        Last of the end of the forcing

    Returns
    -------
    array_nc : np array
        Array of forcing timesteps.
    """
    cached = _FORCING_CACHE.get(
        _forcing_cache_key(nc_forcing_path, lat_idx, lon_idx, date_ini, date_end)
    )
    if cached is not None:
        cached_arrays, cached_missing = cached
        if nc_var_name in cached_arrays:
            return cached_arrays[nc_var_name]
        # A variable known to be absent is reported without touching the
        # files again; callers rely on this KeyError to use defaults.
        if nc_var_name in cached_missing:
            raise KeyError(nc_var_name)
        # Otherwise this variable was not primed: fall back to reading it.

    date_ini = dt.datetime.strptime(date_ini, "%Y-%m-%d %H:%M")
    date_end = dt.datetime.strptime(date_end, "%Y-%m-%d %H:%M")
    del_t = generate_dates(date_ini, date_end)

    files = glob.glob(os.path.join(nc_forcing_path, "*.nc"))
    files.sort()

    array_nc = []

    for ncfile in files:
        data_temp = nc.Dataset(ncfile)
        array_temp = data_temp.variables[nc_var_name][:, lat_idx, lon_idx]
        array_temp = fill_nan(array_temp)  # _FillValue as NaN
        array_nc.extend(array_temp)
        data_temp.close()

    array_nc = np.array(array_nc)

    check_forcing_period(len(array_nc), del_t)

    return array_nc


def read_forcing(lat_idx, lon_idx, variables, parameters):
    """
    Forcing table of a cell (before the unit conversion of each model):
    year, month, day and hours of the simulation, then the variables and the
    parameters, in the given order.

    variables: column -> key of forcing_var_names. Press_var_name can be
        "from_DEM" (constant pressure from the DEM; after the Ta column).
    parameters: column -> default value, used when <column>_var_name is not
        in param_var_names or the variable is not in the forcing files.
    """

    def read(nc_var_name):
        return nc_array_forcing(
            cfg.nc_forcing_path, lat_idx, lon_idx, nc_var_name,
            cfg.date_ini, cfg.date_end,
        )

    names = {
        column: cfg.forcing_var_names[key] for column, key in variables.items()
    }
    param_names = [cfg.param_var_names.get(c + "_var_name") for c in parameters]

    # Open each forcing file once and extract every variable needed
    cache_forcing_arrays(
        cfg.nc_forcing_path,
        lat_idx,
        lon_idx,
        [
            name for name in list(names.values()) + param_names
            if isinstance(name, str) and name != "from_DEM"
        ],
        cfg.date_ini,
        cfg.date_end,
    )

    del_t = generate_dates(
        dt.datetime.strptime(cfg.date_ini, "%Y-%m-%d %H:%M"),
        dt.datetime.strptime(cfg.date_end, "%Y-%m-%d %H:%M"),
    )
    columns = {"year": del_t, "month": del_t, "day": del_t, "hours": del_t}

    for column, name in names.items():
        if name == "from_DEM":
            import modules.met_tools as met  # here: circular import

            with nc.Dataset(cfg.dem_path) as dem:
                topo = dem.variables[cfg.nc_dem_varname][lat_idx, lon_idx]
            columns[column] = np.full_like(
                columns["Ta"], met.pres_from_dem(topo)
            )
        else:
            columns[column] = read(name)

    for column, default in parameters.items():
        try:
            columns[column] = read(cfg.param_var_names[column + "_var_name"])
        except KeyError:  # not in param_var_names or not in the files
            columns[column] = np.repeat(default, len(del_t))

    forcing_df = pd.DataFrame(columns)
    forcing_df["year"] = forcing_df["year"].dt.year
    forcing_df["month"] = forcing_df["month"].dt.month
    forcing_df["day"] = forcing_df["day"].dt.day
    # with dt < 1 h the hour has decimals (e.g. 13.5)
    hours = forcing_df["hours"].dt
    forcing_df["hours"] = hours.hour + hours.minute / 60

    check_forcing_period(len(forcing_df.index), del_t)

    return forcing_df


def nc_idx():

    lon = cfg.aws_lon
    lat = cfg.aws_lat
    nc_forcing_path = cfg.nc_forcing_path
    forcing_dim_names = cfg.forcing_dim_names

    files = glob.glob(os.path.join(nc_forcing_path, "*.nc"))
    files.sort()

    data = nc.Dataset(files[0])

    lat_name_var = forcing_dim_names["lat_forz_var_name"]
    lon_name_var = forcing_dim_names["lon_forz_var_name"]
    lats = data.variables[lat_name_var][:]
    lons = data.variables[lon_name_var][:]

    lat_idx = (np.abs(lats - lat)).argmin()
    lon_idx = (np.abs(lons - lon)).argmin()

    # A point far from the grid (e.g. wrong coordinates or projection) would
    # silently get the nearest border cell. A station just outside the edge
    # (coordinate precision) is accepted: up to one cell beyond the outer
    # cell centres, as in the example of the repository (half a cell was
    # too strict for it)
    for name, value, axis in (("aws_lat", lat, lats), ("aws_lon", lon, lons)):
        if len(axis) < 2:  # a single cell, nothing to compare with
            continue
        cell = np.abs(np.diff(axis)).max()
        if not axis.min() - cell <= value <= axis.max() + cell:
            raise Exception(
                "{} = {} is out of the forcing grid ({} to {})".format(
                    name, value, axis.min(), axis.max()
                )
            )

    return lat_idx, lon_idx


def get_dims(return_ncdim=False):

    nc_forcing_path = cfg.nc_forcing_path
    forcing_dim_names = cfg.forcing_dim_names

    example_file = glob.glob(os.path.join(nc_forcing_path, "*.nc"))[0]
    example_file = nc.Dataset(example_file)

    lat_name_var = forcing_dim_names["lat_forz_var_name"]
    lon_name_var = forcing_dim_names["lon_forz_var_name"]
    if return_ncdim:
        lon = example_file.variables[lon_name_var]
        lat = example_file.variables[lat_name_var]
        return lat, lon
    n_lats = len(example_file.variables[lat_name_var][:])
    n_lons = len(example_file.variables[lon_name_var][:])
    return n_lats, n_lons


def fill_nan(values):
    """Missing values (_FillValue) as NaN, also for integer variables."""
    # float32 stays float32; an integer variable becomes float (NaN)
    dtype = np.result_type(values.dtype, np.float32)
    return np.ma.filled(values.astype(dtype, copy=False), np.nan)


def forcing_check(forcing_df):
    """True if the forcing has missing (NaN) or infinite values."""
    if forcing_df.isnull().values.any():
        return True
    return bool(np.isinf(forcing_df.select_dtypes("number")).values.any())


def expand_grid():
    """(lat_idx, lon_idx) of the cells to run, longitude by longitude."""
    lons, lats = np.nonzero(active_cells().T)
    return np.column_stack((lats, lons))


def season_window_starts(del_t):
    """
    First timestep of each smoother DA window: date_ini and every season
    start (season_ini_month/season_ini_day at 00:00). Also the windows of
    Spatial_propagation (spatialMuSA.domain_steps).
    """
    times = pd.DatetimeIndex(del_t)
    season_ini_cuts = np.flatnonzero(
        (times.day == cfg.season_ini_day)
        & (times.month == cfg.season_ini_month)
        & (times.hour == 0)
        & (times.minute == 0)  # dt < 1 h
    )
    return np.unique(np.append(0, season_ini_cuts))


def check_forcing_period(n_forcing, del_t):
    """The forcing files must cover exactly date_ini to date_end."""
    if n_forcing != len(del_t):
        raise Exception(
            "The forcing files must cover exactly date_ini to date_end ({} "
            "timesteps in the files, {} from date_ini to date_end)".format(
                n_forcing, len(del_t)
            )
        )


def simulation_steps(observations, dates_obs):

    date_ini = cfg.date_ini
    date_end = cfg.date_end
    da_algorithm = cfg.da_algorithm

    date_ini = dt.datetime.strptime(date_ini, "%Y-%m-%d %H:%M")
    date_end = dt.datetime.strptime(date_end, "%Y-%m-%d %H:%M")

    del_t = generate_dates(date_ini, date_end)

    obs_idx = np.searchsorted(del_t, dates_obs)

    # Remove observation NaNs from simulations steps
    if observations.ndim == 1:
        obs_values = observations[obs_idx]
        check = ~np.isnan(obs_values)
        obs_idx = obs_idx[check]
    else:
        obs_values = observations[obs_idx, :]
        check = ~np.all(np.isnan(obs_values), axis=1)
        obs_idx = obs_idx[check]

    # Spatial_propagation: all the cells share the windows (domain_steps), so
    # they come from the dates of dates_obs with data in some cell of the
    # domain, not only from the observations of this cell
    if cfg.implementation == "Spatial_propagation":
        with_data = domain_obs_dates()
        window_obs_idx = np.searchsorted(
            del_t, [d for d in dates_obs if d in with_data]
        ).astype(int)
    else:
        window_obs_idx = obs_idx

    if cfg.load_prev_run:
        assimilation_steps = 0

    elif cfg.filter_DAW is not None:
        assimilation_steps = np.arange(
            cfg.filter_DAW - 1,
            len(del_t),
            cfg.filter_DAW,
        )[:-1]

        # Keep only the ends of windows with observations: a window without
        # them joins the next one (window = [previous end, end))
        has_observations = np.array(
            [
                np.any(
                    (window_obs_idx >= step - cfg.filter_DAW)
                    & (window_obs_idx < step)
                )
                for step in assimilation_steps
            ],
            dtype=bool,  # also if empty (filter_DAW > half of the period)
        )

        assimilation_steps = assimilation_steps[has_observations]
    else:

        if da_algorithm in [
            "PBS",
            "ES",
            "IES",
            "IES-MCMC",
            "IES-MCMC_AI",
            "PIES",
            "ProPBS",
            "AdaPBS",
        ]:
            assimilation_steps = season_window_starts(del_t)
        elif da_algorithm in ["PF", "EnKF", "IEnKF"]:
            # one window per observation, ending at it (+1: the subset of the
            # forcing includes the observation)
            assimilation_steps = window_obs_idx + 1
        elif da_algorithm == "deterministic_OL":
            assimilation_steps = 0
        else:
            raise Exception("Choose between smoothing or filtering")

    lng_del_t = np.asarray(len(del_t))
    assimilation_steps = np.append(0, assimilation_steps)
    assimilation_steps = np.append(assimilation_steps, lng_del_t)
    assimilation_steps = np.unique(assimilation_steps)

    return {
        "del_t": del_t,
        "obs_idx": obs_idx,
        "Assimilation_steps": assimilation_steps,
    }

def smrt_daily_rows(del_t):
    """
    Rows of del_t at which SMRT runs in a deterministic_OL run:
    every day at cfg.SMRT_daily_hour, none otherwise
    """
    hour = getattr(cfg, "SMRT_daily_hour", None)
    if hour is None or cfg.da_algorithm != "deterministic_OL":
        return []
    return[
        i for i, d in enumerate(del_t) if d.hour == hour and d.minute == 0
    ]


def run_model_openloop(lat_idx, lon_idx, main_forcing, filename):

    if cfg.da_algorithm != "deterministic_OL":
        print("No observations in: " + str(lat_idx) + "," + str(lon_idx))
    # create temporal simulation
    temp_dest = model.model_copy(lat_idx, lon_idx)
    real_forcing = main_forcing.copy()
    model.model_forcing_wrt(real_forcing, temp_dest, step=0)
    if cfg.numerical_model == "FSM2":
        model.model_run(temp_dest)
        state = model.model_read_output(temp_dest, 0, read_dump=False)
    elif cfg.numerical_model in ["FSM2mem", "dIm", "snow17"]:
        state = model.model_run(real_forcing)[0]
    elif cfg.numerical_model == "SNOWPACK":
        model.model_run(temp_dest)
        state = model.model_read_output(temp_dest, 0, read_dump=False)
    else:
        raise Exception("Numerical model not implemented")

    del_t = generate_dates(
        dt.datetime.strptime(cfg.date_ini, "%Y-%m-%d %H:%M"),
        dt.datetime.strptime(cfg.date_end, "%Y-%m-%d %H:%M"),
    )
    if len(del_t) != len(state.index):
        raise Exception(
            "Open-loop model output length does not match the forcing period"
        )
    if cfg.run_smrt:
        smrt = import_smrt()
        state = smrt.run_SMRT(smrt_daily_rows(del_t), state, real_forcing)
    state.columns = list(model.model_columns)
    state.insert(0, "Date", [x.strftime("%d/%m/%Y-%H:%M") for x in del_t])

    io_write(filename, state)
    # Clean tmp directory
    try:
        shutil.rmtree(os.path.split(temp_dest)[0], ignore_errors=True)
    except TypeError:
        pass


def weighted_quantile(data, weights, probs):
    """
    Weighted quantiles of every column of data (members x columns), the
    same as DescrStatsW(data, weights=weights).quantile(probs).values
    (SAS definition, same arithmetic: weights of tied values summed with
    Kahan summation as pandas groupby, NaN values ignored), but vectorized
    over the columns instead of a pandas groupby per column.
    """
    x = np.asarray(data, dtype=float)
    w = np.asarray(weights, dtype=float)[:, np.newaxis]
    w = np.broadcast_to(w, x.shape)
    order = np.argsort(x, axis=0, kind="stable")  # NaN last, ties in order
    xs = np.take_along_axis(x, order, axis=0)
    ws = np.take_along_axis(w, order, axis=0)
    n, m = x.shape
    col = np.arange(m)

    # distinct values and cumulative sum of their summed weights
    values = np.full((n, m), np.nan)
    cweights = np.full((n, m), np.nan)
    ngroups = np.zeros(m, dtype=int)
    gsum = np.zeros(m)  # Kahan sum of the current group
    comp = np.zeros(m)
    csum = np.zeros(m)
    for k in range(n):
        valid = ~np.isnan(xs[k])
        new = valid & ((xs[k] != xs[k - 1]) if k > 0 else True)
        close = new & (ngroups > 0)  # close the previous group
        csum = np.where(close, csum + gsum, csum)
        cweights[ngroups[close] - 1, col[close]] = csum[close]
        values[ngroups[new], col[new]] = xs[k, new]
        ngroups = ngroups + new
        gsum = np.where(new, 0.0, gsum)
        comp = np.where(new, 0.0, comp)
        y = ws[k] - comp
        t = gsum + y
        comp = np.where(valid, (t - gsum) - y, comp)
        gsum = np.where(valid, t, gsum)
    csum = csum + gsum  # close the last group
    cweights[ngroups - 1, col] = csum

    out = np.empty((len(probs), m))
    for i, p in enumerate(probs):
        target = p * csum
        ii = np.sum(cweights < target, axis=0)  # np.searchsorted, left
        res = values[ii, col]
        nxt = np.minimum(ii + 1, n - 1)
        exact = np.abs(target - cweights[ii, col]) < 1e-10
        exact &= ii < ngroups - 1
        out[i] = np.where(exact, (res + values[nxt, col]) / 2, res)
    return out
