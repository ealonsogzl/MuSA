#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Some functions to interact with Snow17.

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import os
import constants as cnt
import numpy as np
import pandas as pd
import config as cfg
import pdcast as pdc
import warnings
import modules.internal_fns as ifn
from modules.snow17 import snow17
from datetime import datetime, timedelta

model_columns = ["SWE", "snd", "outflow"]

if cfg.DAsord:
    model_columns.extend(cfg.DAord_names)

model_columns = tuple(model_columns)


def prepare_forz(forcing_sbst):  # time, prec, tair, p_atm, lat

    year = forcing_sbst["year"].values
    month = forcing_sbst["month"].values
    day = forcing_sbst["day"].values
    hours = forcing_sbst["hours"].values

    step = timedelta(seconds=cfg.dt)  # also with dt != 3600
    time = np.arange(
        datetime(year[0], month[0], day[0], hours[0]),
        datetime(year[-1], month[-1], day[-1], hours[-1]) + step,
        step,
    ).astype(datetime)

    # day of the year, vectorized (same as timetuple().tm_yday)
    time_jday = pd.DatetimeIndex(time).dayofyear.to_numpy().astype(np.int64)

    Temp = forcing_sbst["Ta"].values
    prec = forcing_sbst["Prec"].values
    p_atm = forcing_sbst["press"].values
    lat = forcing_sbst["XLAT"].values
    uadj = forcing_sbst["uadj"].values
    mbase = forcing_sbst["mbase"].values
    mfmax = forcing_sbst["mfmax"].values
    mfmin = forcing_sbst["mfmin"].values
    tipm = forcing_sbst["tipm"].values
    nmf = forcing_sbst["nmf"].values
    plwhc = forcing_sbst["plwhc"].values
    pxtemp = forcing_sbst["pxtemp"].values
    pxtemp1 = forcing_sbst["pxtemp1"].values
    pxtemp2 = forcing_sbst["pxtemp2"].values
    rcld = forcing_sbst["rcld"].values
    rmlt = forcing_sbst["rmlt"].values
    rhof = forcing_sbst["rhof"].values
    trho = forcing_sbst["trho"].values

    return (
        time_jday,
        prec * cfg.dt,
        Temp - cnt.KELVING_CONVER,
        p_atm * 0.01,
        lat,
        uadj,
        mbase,
        mfmax,
        mfmin,
        tipm,
        nmf,
        plwhc,
        pxtemp,
        pxtemp1,
        pxtemp2,
        rcld,
        rmlt,
        rhof,
        trho,
    )


def model_run(forcing_sbst, init=None):

    (
        time_jday,
        prec,
        tair,
        p_atm,
        lat,
        uadj,
        mbase,
        mfmax,
        mfmin,
        tipm,
        nmf,
        plwhc,
        pxtemp,
        pxtemp1,
        pxtemp2,
        rcld,
        rmlt,
        rhof,
        trho,
    ) = prepare_forz(forcing_sbst)

    if init is None:
        init = np.zeros(7)

    SWE, snd, outflow, init = snow17(
        time_jday,
        prec,
        tair,
        p_atm,
        lat,
        init,
        uadj,
        mbase,
        mfmax,
        mfmin,
        tipm,
        nmf,
        plwhc,
        pxtemp,
        pxtemp1,
        pxtemp2,
        rcld,
        rmlt,
        rhof,
        trho,
        cfg.dt,
    )

    Results = pd.DataFrame({"SWE": SWE, "snd": snd, "outflow": outflow})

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

    return None


def model_forcing_wrt(forcing_df, temp_dest, step):

    return None


def write_dump(dump, fsm_path):
    return None


# Columns of the forcing table read with forcing_var_names
FORCING_VARIABLES = {
    "Prec": "Precip_var_name",
    "Ta": "Temp_var_name",
    "press": "Press_var_name",
}

# Parameters (columns of the forcing table after the variables): from the
# forcing files with param_var_names, or the values of constants.py
SNOW17_PARAMETERS = (
    "uadj", "mbase", "mfmax", "mfmin", "tipm", "nmf", "plwhc", "pxtemp",
    "pxtemp1", "pxtemp2", "rcld", "rmlt", "rhof", "trho",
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

        parameters = {"XLAT": cnt.aprox_lat}
        parameters.update(
            (name, getattr(cnt, name)) for name in SNOW17_PARAMETERS
        )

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

    forcing_df.Prec = forcing_df.Prec * forcing_multiplier["Prec"]
    forcing_df.Ta = forcing_df.Ta * forcing_multiplier["Ta"]

    forcing_df.Prec = forcing_df.Prec + forcing_offset["Prec"]
    forcing_df.Ta = forcing_df.Ta + forcing_offset["Ta"]

    # Save some space
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        forcing_df = pdc.downcast(forcing_df, numpy_dtypes_only=True)

    return forcing_df
