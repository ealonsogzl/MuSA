#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import modules.internal_fns as ifn
import modules.spatialMuSA as spM
import config as cfg

from modules.models import import_model

model = import_model()
import numpy as np
import os
import sys
import uuid

if cfg.parallelization == "multiprocessing":
    import multiprocessing as mp
elif cfg.parallelization == "HPC.array":
    import multiprocessing as mp
else:
    pass
from modules.cell_assim import cell_assimilation
if cfg.MPI:
    from mpi4py import MPI
import logging


def available_cpus():
    """CPUs this process can use (in a cluster, those given to the job)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS and Windows
        return os.cpu_count()


def print_parallelization(nprocess=None, task=None, ntasks=None):
    """
    Say how the cells and the members of their ensembles run. nprocess:
    processes of the pool of the cells (None: the cells run in this one).
    """
    scheme = cfg.implementation
    if cfg.implementation != "point_scale":
        scheme += ", " + cfg.parallelization
        if cfg.MPI:
            scheme += " with MPI"
        if task is not None:
            scheme += " (task {} of {})".format(task, ntasks)
    print("Running MuSA: " + scheme)

    # member_processes is ignored with MPI (pre_cheks)
    members = 1 if cfg.MPI else (getattr(cfg, "member_processes", None) or 1)
    if nprocess is None:
        if members > 1:
            print(
                "Launching {} processes for the members of the ensemble in "
                "{} CPUs".format(members, available_cpus())
            )
    elif cfg.MPI:
        nprocess = MPI.COMM_WORLD.Get_size() - 1
        print("Launching {} MPI processes for the cells".format(nprocess))
    elif members > 1:
        print(
            "Launching {} processes for the cells x {} for the members of "
            "each cell ({} running the model) in {} CPUs".format(
                nprocess, members, nprocess * members, available_cpus()
            )
        )
    else:
        print(
            "Launching {} processes for the cells in {} CPUs".format(
                nprocess, available_cpus()
            )
        )


def MuSA():
    """
    This is the main function. Here the parallelization scheme and the
    implementation is selected. This function is just a wrapper of the real
    assimilation process, which is encapsulated in the cell_assimilation
    function.

    Raises
    ------
    'Choose an available implementation'
        An available implementation should be choosen.

    'Choose an available parallelization scheme'
        An available parallelization scheme should be choosen.

    Returns
    -------
    None.

    """

    if cfg.parallelization == "HPC.array":
        pass
    else:
        model.model_compile()

    if cfg.implementation in [
        "distributed",
        "Spatial_propagation",
    ]:
        grid = ifn.expand_grid()

    if cfg.implementation == "point_scale":

        print_parallelization()

        lat_idx, lon_idx = ifn.nc_idx()

        cell_assimilation(lat_idx, lon_idx)

    elif cfg.implementation == "distributed":

        if cfg.parallelization == "sequential":

            print_parallelization()

            # the cells come in the order of expand_grid: read their forcing
            # in blocks, as each process of the pools does
            ifn.set_forcing_block(cfg.cells_per_process or 1)

            for row in range(grid.shape[0]):

                lat_idx = grid[row, 0]
                lon_idx = grid[row, 1]

                cell_assimilation(lat_idx, lon_idx)

        elif cfg.parallelization == "multiprocessing":

            if cfg.MPI:
                comm = MPI.COMM_WORLD
                nprocess = comm.Get_size() - 1
            else:
                if isinstance(cfg.nprocess, int):
                    nprocess = cfg.nprocess
                else:
                    nprocess = mp.cpu_count() - 1

            print_parallelization(nprocess)

            inputs = [grid[:, 0], grid[:, 1]]
            ifn.safe_pool(cell_assimilation, inputs, nprocess)

        elif cfg.parallelization == "HPC.array":

            HPC_task_number = int(sys.argv[1])
            nprocess = int(sys.argv[2])
            HPC_task_id = int(sys.argv[3]) - 1
            ifn.check_hpc_task(HPC_task_number, HPC_task_id)

            ids = np.arange(0, grid.shape[0])
            ids = ids % HPC_task_number == HPC_task_id

            print_parallelization(nprocess, HPC_task_id + 1, HPC_task_number)

            # compile FSM
            model.model_compile_HPC(HPC_task_id)

            inputs = [grid[ids, 0], grid[ids, 1]]
            ifn.safe_pool(cell_assimilation, inputs, nprocess)

        else:

            raise Exception("Choose an available paralelization scheme")

    elif cfg.implementation == "Spatial_propagation":

        ids = np.arange(0, grid.shape[0])

        if cfg.parallelization == "HPC.array":

            # Restart run
            if cfg.restart_run:
                prev_step, prev_j = ifn.return_step_j("spatiallogfile.txt")
            else:
                prev_step, prev_j = 0, 0

            # Log file for restart
            logging.basicConfig(
                filename="spatiallogfile.txt",
                level=logging.INFO,
                format="%(asctime)s - %(message)s",
            )

            HPC_task_number = int(sys.argv[1])
            nprocess = int(sys.argv[2])
            HPC_task_id = int(sys.argv[3]) - 1
            ifn.check_hpc_task(HPC_task_number, HPC_task_id)

            ids = ids % HPC_task_number == HPC_task_id

            print_parallelization(nprocess, HPC_task_id + 1, HPC_task_number)

            # compile FSM
            model.model_compile_HPC(HPC_task_id)

            # get timestep of GSC maps
            ini_DA_window = spM.domain_steps()

            # step = len(ini_DA_window): only collect_results was left
            if cfg.restart_run and prev_step > len(ini_DA_window):
                print("The simulation already finished, nothing to restart")
                return None

            # DA_loop
            # create a pool inside each task
            # this enumerate is unnecesary
            for gsc_count, step in enumerate(range(len(ini_DA_window))):

                if cfg.restart_run and step < prev_step:
                    continue
                # A restart from here creates the prior ensembles again
                logging.info(f"step: {step} - j: 0")

                # create prior Ensembles
                inputs = [
                    list(grid[ids, 0]),
                    list(grid[ids, 1]),
                    [ini_DA_window] * len(ids),
                    [step] * len(ids),
                    [gsc_count] * len(ids),
                ]

                ifn.safe_pool(spM.create_ensemble_cell, inputs, nprocess)

                # Wait untill all ensembles are created
                spM.wait_for_ensembles(step, HPC_task_id)

                for j in range(cfg.max_iterations):  # Run spatial assim

                    # only the iterations of the step that was interrupted
                    if cfg.restart_run and step == prev_step and j < prev_j:
                        continue
                    # add info to log
                    logging.info(f"step: {step} - j: {j}")

                    inputs = [
                        list(grid[ids, 0]),
                        list(grid[ids, 1]),
                        [step] * len(ids),
                        [j] * len(ids),
                    ]

                    ifn.safe_pool(spM.spatial_assim, inputs, nprocess)

                    # Wait untill all ensembles are updated and remove prior.
                    # After the last iteration of the last window only task 0
                    # has work left (collect_results), so the others finish.
                    if not (
                        HPC_task_id != 0
                        and step == len(ini_DA_window) - 1
                        and j == cfg.max_iterations - 1
                    ):
                        spM.wait_for_ensembles(step, HPC_task_id, j)

            # collect results from HPC_task_id = 0
            if HPC_task_id != 0:
                return None
            else:
                # all the windows done: a restart_run only collects
                logging.info(f"step: {len(ini_DA_window)} - j: 0")
                inputs = [grid[:, 0], grid[:, 1]]
                ifn.safe_pool(spM.collect_results, inputs, nprocess)
                # Finished: a restart_run has nothing left to do
                logging.info(f"step: {len(ini_DA_window) + 1} - j: 0")

        elif cfg.parallelization == "multiprocessing":

            # Restart run
            if cfg.restart_run:
                prev_step, prev_j = ifn.return_step_j("spatiallogfile.txt")
            else:
                prev_step, prev_j = 0, 0

            # Log file for restart
            logging.basicConfig(
                filename="spatiallogfile.txt",
                level=logging.INFO,
                format="%(asctime)s - %(message)s",
            )

            if cfg.MPI:
                comm = MPI.COMM_WORLD
                nprocess = comm.Get_size() - 1
            else:
                if isinstance(cfg.nprocess, int):
                    nprocess = cfg.nprocess
                else:
                    nprocess = mp.cpu_count() - 1

            print_parallelization(nprocess)

            # get timestep of GSC maps
            ini_DA_window = spM.domain_steps()

            # step = len(ini_DA_window): only collect_results was left
            if cfg.restart_run and prev_step > len(ini_DA_window):
                print("The simulation already finished, nothing to restart")
                return None

            # DA loop
            iteration_sims = list()
            count = 0
            for gsc_count, step in enumerate(range(len(ini_DA_window))):

                if cfg.restart_run and step < prev_step:
                    continue
                # A restart from here creates the prior ensembles again
                logging.info(f"step: {step} - j: 0")

                # create prior Ensembles
                inputs = [
                    list(grid[ids, 0]),
                    list(grid[ids, 1]),
                    [ini_DA_window] * len(ids),
                    [step] * len(ids),
                    [gsc_count] * len(ids),
                    [iteration_sims[-1] if iteration_sims else None]
                    * len(ids),
                ]

                iteration_sims.append(
                    ifn.safe_pool(
                        spM.create_ensemble_cell,
                        inputs,
                        nprocess,
                        in_mem=cfg.spatial_in_mem,
                    )
                )

                # Wait untill all ensembles are created
                if not cfg.spatial_in_mem:
                    spM.wait_for_ensembles(step, 0)

                for j in range(cfg.max_iterations):  # Run spatial assim

                    # only the iterations of the step that was interrupted
                    if cfg.restart_run and step == prev_step and j < prev_j:
                        continue
                    # add info to log
                    logging.info(f"step: {step} - j: {j}")

                    inputs = [
                        list(grid[:, 0]),
                        list(grid[:, 1]),
                        [step] * grid.shape[0],
                        [j] * grid.shape[0],
                        [iteration_sims[-1] if iteration_sims else None]
                        * len(ids),
                    ]

                    iteration_sims.append(
                        ifn.safe_pool(
                            spM.spatial_assim,
                            inputs,
                            nprocess,
                            in_mem=cfg.spatial_in_mem,
                        )
                    )

                    # Wait untill all ensembles are updated and remove prior
                    if cfg.spatial_in_mem:
                        if j != cfg.max_iterations:
                            iteration_sims[count] = None
                    else:
                        spM.wait_for_ensembles(step, 0, j)

                    count = count + 1

                count = count + 1  # Not a bug, is to skip the last iter

            iteration_sims = [x for x in iteration_sims if x is not None]

            inputs = [grid[:, 0], grid[:, 1], [iteration_sims] * len(ids)]

            # all the windows done: a restart_run only collects
            logging.info(f"step: {len(ini_DA_window)} - j: 0")
            ifn.safe_pool(spM.collect_results, inputs, nprocess)
            # Finished: a restart_run has nothing left to do
            logging.info(f"step: {len(ini_DA_window) + 1} - j: 0")

    else:
        raise Exception("Choose an available implementation")


def check_platform():

    if sys.platform not in ("linux", "darwin", "win32"):
        raise Exception(
            sys.platform
            + " is not supported by MuSA. Supported platforms are Linux, "
            "macOS and Windows"
        )


if __name__ == "__main__":

    # Windows and macOS only implement the spawn start method. It is also
    # the safest choice everywhere (fork is deprecated on macOS and can
    # deadlock with some scientific libraries), so force it on all platforms.
    if cfg.parallelization in ["multiprocessing", "HPC.array"]:
        mp.set_start_method("spawn", force=True)
        mp.freeze_support()

    check_platform()
    ifn.pre_cheks()

    # Id of this run (process), for the forcing copies of Spatial_propagation
    # (internal_fns.read_intermediate_forcing)
    os.environ["MUSA_RUN_ID"] = uuid.uuid4().hex[:12]

    try:
        MuSA()
    except Exception:
        # The other tasks may be waiting for this one (spatial ensembles or,
        # in task 0, the FSM2 binary)
        if cfg.parallelization == "HPC.array":
            spM.mark_failed_task(sys.argv[3])
        raise
    finally:
        ifn.remove_run_forcing()
