#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Some functions to interact with Snow17.

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import os
import constants as cnt
import numpy as np
import datetime as dt
import pandas as pd
import config as cfg
import pdcast as pdc
import warnings
import modules.internal_fns as ifn
import modules.met_tools as met
import netCDF4 as nc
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
        if forcing_var_names["Press_var_name"] != "from_DEM":
            _forcing_names.append(forcing_var_names["Press_var_name"])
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

        if forcing_var_names["Press_var_name"] == "from_DEM":  # as FSM2
            with nc.Dataset(cfg.dem_path) as dem:
                topo = dem.variables[cfg.nc_dem_varname][lat_idx, lon_idx]
            press = np.full_like(temp, met.pres_from_dem(topo))
        else:
            press = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                forcing_var_names["Press_var_name"],
                date_ini,
                date_end,
            )
        try:
            XLAT = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["XLAT_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            XLAT = np.repeat(cnt.aprox_lat, len(prec))

        try:
            uadj = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["uadj_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            uadj = np.repeat(cnt.uadj, len(prec))

        try:
            mbase = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["mbase_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            mbase = np.repeat(cnt.mbase, len(prec))

        try:
            mfmax = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["mfmax_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            mfmax = np.repeat(cnt.mfmax, len(prec))

        try:
            mfmin = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["mfmin_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            mfmin = np.repeat(cnt.mfmin, len(prec))

        try:
            tipm = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["tipm_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            tipm = np.repeat(cnt.tipm, len(prec))

        try:
            nmf = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["nmf_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            nmf = np.repeat(cnt.nmf, len(prec))

        try:
            plwhc = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["plwhc_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            plwhc = np.repeat(cnt.plwhc, len(prec))

        try:
            pxtemp = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["pxtemp_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            pxtemp = np.repeat(cnt.pxtemp, len(prec))

        try:
            pxtemp1 = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["pxtemp1_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            pxtemp1 = np.repeat(cnt.pxtemp1, len(prec))

        try:
            pxtemp2 = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["pxtemp2_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            pxtemp2 = np.repeat(cnt.pxtemp2, len(prec))

        try:
            rcld = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["rcld_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            rcld = np.repeat(cnt.rcld, len(prec))

        try:
            rmlt = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["rmlt_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            rmlt = np.repeat(cnt.rmlt, len(prec))

        try:
            rhof = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["rhof_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            rhof = np.repeat(cnt.rhof, len(prec))

        try:
            trho = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                param_var_names["trho_var_name"],
                date_ini,
                date_end,
            )
        except KeyError:
            trho = np.repeat(cnt.trho, len(prec))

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
                "press": press,
                "XLAT": XLAT,
                "uadj": uadj,
                "mbase": mbase,
                "mfmax": mfmax,
                "mfmin": mfmin,
                "tipm": tipm,
                "nmf": nmf,
                "plwhc": plwhc,
                "pxtemp": pxtemp,
                "pxtemp1": pxtemp1,
                "pxtemp2": pxtemp2,
                "rcld": rcld,
                "rmlt": rmlt,
                "rhof": rhof,
                "trho": trho,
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

    return forcing_df
