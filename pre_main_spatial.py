#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This script generates the correlated parameter maps needed for
spatial propagation. It can be considered a necessary pre-processor
in case of enabling spatial propagation.

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import modules.spatialMuSA as spM
import modules.internal_fns as ifn
import sys
import config as cfg
import numpy as np
import os


def main():

    if cfg.implementation != 'Spatial_propagation':
        print("implementation != 'Spatial_propagation',"
              " this script is not necesary")
        return None

    # get DA steps
    ini_DA_window = spM.domain_steps()

    if cfg.parallelization == "multiprocessing":
        # Sample prior parameters (in this process, also with MPI = True)
        spM.generate_prior_maps_onenode(ini_DA_window)

    elif cfg.parallelization == "HPC.array":

        HPC_task_number = int(sys.argv[1])
        HPC_task_id = int(sys.argv[2])-1
        ifn.check_hpc_task(HPC_task_number, HPC_task_id)

        # one prior map per DA window, or only one without DAW_rejuvenation
        n_maps = spM.n_prior_maps(ini_DA_window)
        if HPC_task_number > n_maps:
            print('There are {n} prior maps and {tasks} tasks were requested,'
                  ' It is recommended to reduce the number of jobs'
                  ' in the array'.format(n=str(n_maps),
                                         tasks=str(HPC_task_number)
                                         ))

        ids = np.arange(0, n_maps)
        ids = ids % HPC_task_number == HPC_task_id

        for id_win in np.flatnonzero(ids):
            spM.create_corelated_nc(id_win)

        if ids[0]:  # only the task that wrote dist_0.nc
            dist_name = os.path.join(cfg.spatial_propagation_storage_path,
                                     'dist_0.nc')
            ifn.change_chunk_size_nccopy(dist_name)


if __name__ == "__main__":
    print('Running MuSA pre-processor')

    main()
