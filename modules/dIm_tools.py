#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Some functions to interact with a simple degree index snowpack model.

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import os
import constants as cnt
import numpy as np
import numba as nb
import pandas as pd
import modules.met_tools as met
import config as cfg
import pdcast as pdc
import warnings
import modules.internal_fns as ifn

model_columns = ["SWE", "snd", "fSCA"]

if cfg.DAsord:
    model_columns.extend(cfg.DAord_names)

model_columns = tuple(model_columns)


def prepare_forz(forcing_sbst):

    Temp = forcing_sbst["Ta"].values

    _, Sf = met.linear_liston(
        forcing_sbst["Ta"].values, forcing_sbst["Prec"].values
    )

    # DMF is per hour (constants.py: 3.0 / 24), the melt per time step
    DMF = forcing_sbst["DMF"].values * (cfg.dt / 3600)
    return Temp - cnt.KELVING_CONVER, Sf * cfg.dt, DMF


@nb.njit(fastmath=True, cache=True)
def dIm(Temp, Sf, DMF, cSWE, fix_density):
    # Initialize arrays with zeros
    n = len(Temp)
    SWE = np.zeros(n, dtype=np.float32)

    melt = np.where(Temp > 0, DMF * Temp, 0)

    for timestep in range(n):

        # update SWE
        cSWE += Sf[timestep] - melt[timestep]
        cSWE = np.maximum(cSWE, 0)

        SWE[timestep] = cSWE

    snd = SWE / fix_density / 1000
    fsca = snd / (snd + 0.1)

    snd = snd.astype("float32")
    fsca = fsca.astype("float32")
    return SWE, snd, fsca


def model_run(forcing_sbst, init=None):

    Temp, Sf, DMF = prepare_forz(forcing_sbst)

    if init is None:
        cSWE = 0.0
    else:
        cSWE = init

    # constants as arguments: numba cache=True freezes global values
    SWE, HS, fSCA = dIm(Temp, Sf, DMF, cSWE, cnt.FIX_density)
    init = SWE[-1]

    Results = pd.DataFrame({"SWE": SWE, "snd": HS, "fSCA": fSCA})

    # add optional variables
    if cfg.DAsord:
        Results = ifn.second_order(
            Results,
            forcing_sbst["year"],
            forcing_sbst["month"],
            forcing_sbst["day"],
            forcing_sbst["hours"],
        )

    return Results, init


def model_copy(y_id, x_id):
    return None


def write_nlst(temp_dest, step):
    return None


def model_compile():
    return None


def model_compile_HPC(HPC_task_id):
    return None


def model_read_output(fsm_path, step, read_dump=True):
    return None


def model_remove(fsm_path):
    return None


def write_input(fsm_path, fsm_input_data):
    return None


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

    return temp_forz_def


def model_forcing_wrt(forcing_df, temp_dest, step):

    return None


def write_dump(dump, fsm_path):
    return None


# Columns of the forcing table read with forcing_var_names
FORCING_VARIABLES = {"Prec": "Precip_var_name", "Ta": "Temp_var_name"}


def forcing_table(lat_idx, lon_idx, step=0):

    # Path to intermediate file
    final_directory = os.path.join(
        cfg.intermediate_path, (str(lat_idx) + "_" + str(lon_idx) + ".pkl")
    )

    # forcing already read (restart_forcing, or a previous window of this
    # Spatial_propagation run)
    forcing_df = ifn.read_intermediate_forcing(final_directory, step)
    if forcing_df is None:

        # DMF from the forcing files with param_var_names, or constants.py
        forcing_df = ifn.read_forcing(
            lat_idx, lon_idx, FORCING_VARIABLES, {"DMF": cnt.DMF}
        )
        forcing_df = unit_conversion(forcing_df)

        # write intermediate file to avoid re-reading the nc files
        ifn.write_intermediate_forcing(final_directory, forcing_df)

    return forcing_df


def unit_conversion(forcing_df):

    forcing_offset = cnt.forcing_offset
    forcing_multiplier = cnt.forcing_multiplier

    forcing_df.Prec = forcing_df.Prec * forcing_multiplier["Prec"]
    forcing_df.Ta = forcing_df.Ta * forcing_multiplier["Ta"]

    forcing_df.Prec = forcing_df.Prec + forcing_offset["Prec"]
    forcing_df.Ta = forcing_df.Ta + forcing_offset["Ta"]

    # Save some space
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        forcing_df = pdc.downcast(forcing_df, numpy_dtypes_only=True)

    # HACK: Do not allow float16 in DMF, otherwise numba crash. This is a
    # temporalhack while numba developers implement half precission floats
    # in CPU
    forcing_df["DMF"] = forcing_df["DMF"].astype("float32")

    return forcing_df
