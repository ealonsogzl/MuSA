#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import warnings
import pandas as pd
import numpy as np
import config as cfg
from modules.threading_utils import threadpool_limits_safe
from smrt import make_snowpack
import modules.smrt_utils as su


# FSM2 soil layers: MuSA does not set Dzsoil, so FSM2 uses its default 4
N_SOIL = 4


def _columns(name, n):
    return ["{}{}".format(name, i) for i in range(1, n + 1)]


def layer_columns():
    """
    Per-layer outputs of FSM2 and FSM2mem for SMRT, in the order of
    FSM2_OUTPUT.F90: len(Dzsnow) snow layers and N_SOIL soil layers.
    """
    nsnow = len(cfg.Dzsnow)
    return (
        _columns("Rgrn", nsnow)
        + _columns("Tsoil", N_SOIL)
        + _columns("Tsnow", nsnow)
        + _columns("Vsmc", N_SOIL)
        + _columns("Dsnw", nsnow)
        + _columns("Sice", nsnow)
        + _columns("Sliq", nsnow)
    )


def liquid_soil_water(Tsoil, Vsmc, fcly, fsnd):
    """
    Liquid water (m3 m-3) of a soil layer at Tsoil (K). FSM2 freezes part of
    the total water (Vsmc, constant), but does not write how much: same
    equations as in THERMAL.F90 and FSM2.F90.
    """
    Tm = 273.15
    if Tsoil >= Tm:
        return Vsmc

    b = 3.1 + 15.7 * fcly - 0.3 * fsnd
    sathh = 10 ** (0.17 - 0.63 * fcly - 1.58 * fsnd)
    Vsat = 0.505 - 0.037 * fcly - 0.142 * fsnd
    dPsidT = -917 * 0.334e6 / (1000 * 9.81 * Tm)
    return min(Vsmc, Vsat * (dPsidT * (Tsoil - Tm) / sathh) ** (-1 / b))


def run_SMRT(rows, statedataframe, forcing):

    # parameters of the cell (constants.py or the forcing files)
    k = forcing["k"].values[0]
    fcly = float(forcing["fcly"].values[0])
    fsnd = float(forcing["fsnd"].values[0])
    results_list = []
    sensor = su.get_sensor()
    names = su.column_names(sensor)  # also without observation rows
    nsnow = len(cfg.Dzsnow)

    for row in rows:

        # Snowpack
        # layer grain radius
        Rgrn = statedataframe[_columns("Rgrn", nsnow)].values[row]
        # snow thickness
        Dsnw = statedataframe[_columns("Dsnw", nsnow)].values[row]
        # liquid water
        lWE = statedataframe[_columns("Sliq", nsnow)].values[row]
        # ice
        sWE = statedataframe[_columns("Sice", nsnow)].values[row]
        SWE = lWE + sWE

        with warnings.catch_warnings():  # This warning is necesary
            warnings.simplefilter("ignore")
            rhosnw = SWE / Dsnw  # density
        # snow temperature
        tsnow = statedataframe[_columns("Tsnow", nsnow)].values[row]

        # Remove empty layers y any
        Rgrn = Rgrn[~np.isnan(rhosnw)]
        Dsnw = Dsnw[~np.isnan(rhosnw)]
        lWE = lWE[~np.isnan(rhosnw)]
        sWE = sWE[~np.isnan(rhosnw)]
        SWE = SWE[~np.isnan(rhosnw)]
        tsnow = tsnow[~np.isnan(rhosnw)]
        rhosnw = rhosnw[~np.isnan(rhosnw)]

        # Temperature and total water of the top soil layer
        Tsoil = float(statedataframe["Tsoil1"].values[row])
        Vsmc = float(statedataframe["Vsmc1"].values[row])

        # prepare inputs
        thickness = list(Dsnw)
        corr_length = k * (4 / 3) * (1 - rhosnw / 917.0) * Rgrn
        temperature = tsnow
        density = rhosnw

        substrate = su.make_substrate(
            sensor,
            temperature=Tsoil,
            moisture=liquid_soil_water(Tsoil, Vsmc, fcly, fsnd),
            sand=fsnd,
            clay=fcly,
        )

        # SMRT requires the temperature of snow layer to be 273.15
        # or higher if there is liquid water in the snowpack. Since we are in
        # float 32 (FORTRAN) and python is float64 by default, this may cause
        # issues because of the tolerance of >

        temperature = temperature.astype("float64")
        temperature[lWE > 0.0] = 273.15
        temperature[temperature > 273.15] = 273.15
        # create the snowpack
        snowpack = make_snowpack(
            thickness=thickness,
            microstructure_model="exponential",
            density=density,
            temperature=temperature,
            # fraction: Sliq (kg/m^2) / 1000 is metres of water, per layer m
            volumetric_liquid_water=lWE / 1000.0 / Dsnw,
            corr_length=corr_length,
            substrate=substrate,
        )

        # create the model
        m = su.make_em_model(snowpack)
        # run the model
        with threadpool_limits_safe(limits=cfg.numpy_threads, user_api="blas"):
            result = m.run(sensor, snowpack, parallel_computation="none")
        
        # outputs, in the order of the column names        
        results_list.append(su.result_values(result, sensor))

    # store results
    results_df = pd.DataFrame(
        np.nan, index=range(len(statedataframe)), columns=names
    )
    for i, row in enumerate(rows):
        results_df.iloc[row] = results_list[i]

    # remove some columns from the state?
    statedataframe = statedataframe.join(results_df)

    return statedataframe


def return_col_names():

    return su.column_names(su.get_sensor())