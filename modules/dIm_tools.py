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
import datetime as dt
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


def forcing_table(lat_idx, lon_idx, step=0):

    nc_forcing_path = cfg.nc_forcing_path
    forcing_var_names = cfg.forcing_var_names
    param_var_names = cfg.param_var_names
    date_ini = cfg.date_ini
    date_end = cfg.date_end
    intermediate_path = cfg.intermediate_path

    # Path to intermediate file
    final_directory = os.path.join(
        intermediate_path, (str(lat_idx) + "_" + str(lon_idx) + ".pkl")
    )

    # try to read the forcing from a dumped file
    if os.path.exists(final_directory) and (
        cfg.restart_forcing
        or (cfg.implementation == "Spatial_propagation" and step != 0)
    ):

        forcing_df = ifn.io_read(final_directory)

    else:

        # Open each forcing file once and extract every variable needed by
        # this model, instead of one full pass over the files per variable.
        _forcing_names = [
            forcing_var_names["Precip_var_name"],
            forcing_var_names["Temp_var_name"],
        ]
        _forcing_names.extend(
            name
            for name in param_var_names.values()
            if isinstance(name, str)
        )
        ifn.cache_forcing_arrays(
            nc_forcing_path,
            lat_idx,
            lon_idx,
            _forcing_names,
            date_ini,
            date_end,
        )

        prec = ifn.nc_array_forcing(
            nc_forcing_path,
            lat_idx,
            lon_idx,
            forcing_var_names["Precip_var_name"],
            date_ini,
            date_end,
        )

        temp = ifn.nc_array_forcing(
            nc_forcing_path,
            lat_idx,
            lon_idx,
            forcing_var_names["Temp_var_name"],
            date_ini,
            date_end,
        )

        try:
            DMF = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["DMF_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            DMF = np.repeat(cnt.DMF, len(prec))

        date_ini = dt.datetime.strptime(date_ini, "%Y-%m-%d %H:%M")
        date_end = dt.datetime.strptime(date_end, "%Y-%m-%d %H:%M")
        del_t = ifn.generate_dates(date_ini, date_end)

        forcing_df = pd.DataFrame(
            {
                "year": del_t,
                "month": del_t,
                "day": del_t,
                "hours": del_t,
                "Prec": prec,
                "Ta": temp,
                "DMF": DMF,
            }
        )

        forcing_df["year"] = forcing_df["year"].dt.year
        forcing_df["month"] = forcing_df["month"].dt.month
        forcing_df["day"] = forcing_df["day"].dt.day
        forcing_df["hours"] = forcing_df["hours"].dt.hour

        forcing_df = unit_conversion(forcing_df)

        if len(del_t) != len(forcing_df.index):
            raise Exception(
                "The forcing files must cover exactly date_ini to date_end"
            )

        # write intermediate file to avoid re-reading the nc files
        if cfg.save_int_forcing:
            ifn.io_write(final_directory, forcing_df)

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
