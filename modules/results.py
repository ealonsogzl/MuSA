#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Results tables of a cell: DA_Results (observations, errors and perturbation
parameters), OL_Sim (open loop) and the ensemble statistics. They are the
same for every model; only their columns (model.model_columns) change.
"""

import copy

import numpy as np
import pandas as pd
from statsmodels.stats.weightstats import DescrStatsW

import config as cfg
import modules.internal_fns as ifn
from modules.models import import_model

model = import_model()


def get_var_state_position(var):
    """Column of var in the model output."""
    return model.model_columns.index(var)


def init_result(del_t, DA=False, OL=False):
    """
    Empty results for the dates del_t: DA_Results (DA=True), the open loop
    (OL=True) or a dict with one table per ensemble statistic.
    """
    if DA:
        Results = pd.DataFrame(np.nan, index=range(len(del_t)), columns=["Date"])
        Results["Date"] = [x.strftime("%d/%m/%Y-%H:%M") for x in del_t]
        return Results

    Results = pd.DataFrame(
        np.nan, index=range(len(del_t)), columns=model.model_columns
    )
    Results["Date"] = [x.strftime("%d/%m/%Y-%H:%M") for x in del_t]
    # Date first
    cols = ["Date"] + [col for col in Results if col != "Date"]
    Results = Results[cols]

    if cfg.write_stat_full:
        stat_name_list = ["min", "max", "Q1", "Q3", "median", "mean", "std"]
    else:
        stat_name_list = ["mean", "std"]

    sim_stat = {key: Results.copy() for key in stat_name_list}

    if OL:
        return sim_stat["mean"]

    return sim_stat


def storeDA(
    Result_df, step_results, observations_sbst, error_sbst, time_dict, step
):
    """Observations, errors and perturbation parameters of a DA window."""
    vars_to_perturbate = cfg.vars_to_perturbate
    var_to_assim = cfg.var_to_assim
    error_names = cfg.obs_error_var_names

    rowIndex = Result_df.index[
        time_dict["Assimilation_steps"][step] : time_dict[
            "Assimilation_steps"
        ][step + 1]
    ]

    if len(var_to_assim) > 1:
        for i, var in enumerate(var_to_assim):
            Result_df.loc[rowIndex, var] = observations_sbst[:, i]
            Result_df.loc[rowIndex, error_names[i]] = error_sbst[:, i]
    else:
        var = var_to_assim[0]
        Result_df.loc[rowIndex, var] = observations_sbst
        Result_df.loc[rowIndex, error_names[0]] = error_sbst

    # Add perturbation parameters to Results
    for var_p in vars_to_perturbate:
        Result_df.loc[rowIndex, var_p + "_noise_mean"] = step_results[
            var_p + "_noise_mean"
        ]
        Result_df.loc[rowIndex, var_p + "_noise_sd"] = step_results[
            var_p + "_noise_sd"
        ]


def storeOL(OL_FSM, Ensemble, observations_sbst, time_dict, step):
    """Open loop of the ensemble."""
    ol_data = Ensemble.origin_state.copy()

    for n, name_col in enumerate(ol_data.columns):
        OL_FSM[name_col] = ol_data.iloc[:, [n]].to_numpy()


def store_sim(
    sim_stat, Ensemble, time_dict, step, MCMC=False, save_prior=False
):
    """Weighted statistics of the ensemble in a DA window."""
    if MCMC:
        list_state = copy.deepcopy(Ensemble.state_members_mcmc)
    else:
        list_state = copy.deepcopy(Ensemble.state_membres)

    rowIndex = sim_stat["mean"].index[
        time_dict["Assimilation_steps"][step] : time_dict[
            "Assimilation_steps"
        ][step + 1]
    ]

    if save_prior:
        weights = np.ones_like(Ensemble.wgth)
    else:
        weights = Ensemble.wgth

    for n, name_col in enumerate(list(list_state[0].columns)):

        # create matrix of colums
        col_arr = [
            list_state[x].iloc[:, n].to_numpy() for x in range(len(list_state))
        ]
        col_arr = np.vstack(col_arr)

        d1 = DescrStatsW(col_arr, weights=weights)

        if len(sim_stat.keys()) == 2:  # Mean, Std
            sim_stat["mean"].loc[rowIndex, name_col] = d1.mean
            sim_stat["std"].loc[rowIndex, name_col] = d1.std
        else:
            perc = ifn.weighted_quantile(
                col_arr, weights, [0, 0.25, 0.5, 0.75, 1]
            )
            sim_stat["min"].loc[rowIndex, name_col] = perc[0, :]
            sim_stat["Q1"].loc[rowIndex, name_col] = perc[1, :]
            sim_stat["median"].loc[rowIndex, name_col] = perc[2, :]
            sim_stat["Q3"].loc[rowIndex, name_col] = perc[3, :]
            sim_stat["max"].loc[rowIndex, name_col] = perc[4, :]
            sim_stat["mean"].loc[rowIndex, name_col] = d1.mean
            sim_stat["std"].loc[rowIndex, name_col] = d1.std
    return sim_stat
