#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

# import warnings
import pandas as pd
import numpy as np
from scipy.special import expit
import config as cfg
import constants as cnt
from modules.threading_utils import threadpool_limits_safe
from smrt import make_snowpack
import modules.smrt_utils as su


def k_profile(gsz, sph, factor=1.0):
    """
    Polydispersity of each layer: k_convex, rising to k_hoar in depth hoar
    (large and angular grains), times a factor common to all the layers.
    gsz: classic grain size (mm), not the optical one; sph: sphericity (0-1)
    """
    hoar = expit((gsz - cnt.d_hoar) / cnt.d_hoar_width) * expit(
        (cnt.sp_hoar - sph) / cnt.sp_hoar_width
    )
    return factor * (cnt.k_convex + (cnt.k_hoar - cnt.k_convex) * hoar)


def limit_grains(radius, sph):
    """
    Optical radius (m) with the SSA of the angular grains not below
    cnt.ssa_min_hoar (m2 kg-1). Rounded grains and melt forms do not change
    """
    if cnt.ssa_min_hoar is None:
        return radius
    angular = expit((cnt.sp_hoar - sph) / cnt.sp_hoar_width)
    limited = np.minimum(radius, 3 / (917.0 * cnt.ssa_min_hoar))
    return (1 - angular) * radius + angular * limited


def run_SMRT(rows, statedataframe, forcing):

    # k: the same in all the layers, or the factor of k_profile
    k_layers = getattr(cfg, "SMRT_k_layers", False)
    k = forcing["k_factor" if k_layers else "k"].values[0]
    results_list = []
    sensor = su.get_sensor()
    names = su.column_names(sensor)  # also without observation rows

    for row in rows:

        # Snowpack
        cols = statedataframe.filter(like="Rgrnm_layer").columns
        Rgrn = statedataframe[cols].values[row]  # now layer grain radius

        cols = statedataframe.filter(like="Dsnw_layer").columns
        Dsnw = statedataframe[cols].values[row]  # snow thikness

        cols = statedataframe.filter(like="lWE_layer").columns
        lWE = statedataframe[cols].values[row]  # liq water

        cols = statedataframe.filter(like="rhosnw_layer").columns
        rhosnw = statedataframe[cols].values[row]  # density

        cols = statedataframe.filter(like="Tsnow_layer").columns
        tsnow = statedataframe[cols].values[row]  # snow temperature

        cols = statedataframe.filter(like="gsz_layer").columns
        gsz = statedataframe[cols].values[row]  # classic grain size (mm)

        cols = statedataframe.filter(like="sph_layer").columns
        sph = statedataframe[cols].values[row]  # sphericity

        # Remove empty layers y any
        gsz = gsz[~np.isnan(rhosnw)]
        sph = sph[~np.isnan(rhosnw)]
        Rgrnm = Rgrn[~np.isnan(rhosnw)]
        Dsnw = Dsnw[~np.isnan(rhosnw)]
        lWE = lWE[~np.isnan(rhosnw)]
        tsnow = tsnow[~np.isnan(rhosnw)]
        rhosnw = rhosnw[~np.isnan(rhosnw)]

        # prepare inputs
        # SNOWPACK gives the height of the top of each element above the
        # ground (bottom to top); SMRT wants thicknesses from top to bottom
        thickness = np.diff(Dsnw, prepend=0.0)[::-1]
        rhosnw, Rgrnm, lWE = rhosnw[::-1], Rgrnm[::-1], lWE[::-1]
        tsnow, gsz, sph = tsnow[::-1], gsz[::-1], sph[::-1]
        Rgrnm = limit_grains(Rgrnm, sph)
        k_snow = k_profile(gsz, sph, factor=k) if k_layers else k
        corr_length = k_snow * (4 / 3) * (1 - rhosnw / 917.0) * Rgrnm
        temperature = tsnow
        density = rhosnw
        # Soil, with the temperature and the total water of the top soil
        # element of SNOWPACK
        substrate = su.make_substrate(
            sensor,
            temperature=statedataframe["Tsoil1"].values[row],
            water=statedataframe["Wsoil1"].values[row],
            sand=cnt.fsnd,
            clay=cnt.fcly,
        )

        temperature[lWE > 0.0] = 273.15
        temperature[temperature > 273.15] = 273.15
        # create the snowpack
        snowpack = make_snowpack(
            thickness=thickness,
            microstructure_model="exponential",
            density=density,
            temperature=temperature,
            volumetric_liquid_water=lWE,  # fraction (/100 in snowpack_tools)
            corr_length=corr_length,
            substrate=substrate,
        )

        # create the model
        m = su.make_em_model(snowpack)
        # run the model
        with threadpool_limits_safe(limits=cfg.numpy_threads, user_api="blas"):
            result = m.run(sensor, snowpack, parallel_computation="none")

        # outputs, in the order of column names
        results_list.append(su.result_values(result, sensor))

    # store results
    # same index as the state (it starts at 1 after the first window)
    results_df = pd.DataFrame(
        np.nan, index=statedataframe.index, columns=names
    )
    for i, row in enumerate(rows):
        results_df.iloc[row] = results_list[i]

    statedataframe = statedataframe.join(results_df)

    # profile and soil columns (not in the state of SNOWPACK)
    cols = statedataframe.filter(regex=r"layer|^[TW]soil1$").columns
    statedataframe = statedataframe.drop(columns=cols)

    return statedataframe


def return_col_names():

    return su.column_names(su.get_sensor())
