#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A simple example of how to display the results of a cell. Run it from the
MuSA folder: python helpers/plot_example.py

@author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

# MuSA folder, also when run as python helpers/plot_example.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import modules.internal_fns as ifn  # noqa: E402

# name of the file to be visualized
name = "./DATA/RESULTS/cell_0_2.pkl.blp"


def dates(table):
    """Dates of a results table (daily dates with write_stat_daily)."""
    if pd.api.types.is_datetime64_any_dtype(table["Date"]):
        return table["Date"]
    return pd.to_datetime(table["Date"], format="%d/%m/%Y-%H:%M")


def band(mean, sd, fill, edge, line, label):
    """Mean snow depth and mean +- sd (truncated at 0)."""
    x = dates(mean)
    lower = (mean["snd"] - sd["snd"]).clip(lower=0)
    upper = mean["snd"] + sd["snd"]
    plt.fill_between(x, lower, upper, color=fill)
    plt.plot(x, lower, color=edge, lw=0.5, linestyle="dashed")
    plt.plot(x, upper, color=edge, lw=0.5, linestyle="dashed")
    plt.plot(x, mean["snd"], color=line, lw=1, label=label)


def main(name):
    output = ifn.io_read(name)

    plt.figure(figsize=(7, 2), dpi=600)
    plt.ylabel("Snow depth [m]")

    # Cells run in open loop (no observations or deterministic_OL) only
    # have the model output
    if isinstance(output, pd.DataFrame):
        plt.plot(dates(output), output["snd"], color="black", lw=0.8,
                 label="Reference run")
        plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        return

    # load_prev_run: the simulation rebuilt from the previous posterior
    if "Ensemble_mean" in output:
        band(output["Ensemble_mean"], output["Ensemble_sd"],
             "mediumaquamarine", "seagreen", "darkgreen", "Rebuilt")
        plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        return

    # not in Spatial_propagation
    if output.get("mean_Prior") is not None:
        band(output["mean_Prior"], output["std_Prior"],
             "lightsalmon", "tomato", "red", "Open-loop")

    band(output["mean_Post"], output["std_Post"],
         "mediumaquamarine", "seagreen", "darkgreen", "Updated")

    # IES-MCMC and IES-MCMC_AI
    mcmc = output.get("mcmc_stat")
    if mcmc is not None:
        band(mcmc["mean"], mcmc["std"],
             "lightskyblue", "dodgerblue", "dodgerblue", "Updated-MCMC")

    ol = output["OL_Sim"]
    plt.plot(dates(ol), ol["snd"], color="black", lw=0.8,
             label="Reference run")

    obs = output["DA_Results"]
    seen = obs["snd"].notna()
    plt.scatter(
        dates(obs)[seen],
        obs["snd"][seen],
        color="cornflowerblue",
        edgecolors="black",
        s=9,
        label="Observations",
    )

    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))


if __name__ == "__main__":
    main(name)
    # saved next to the results (shown too in Spyder/Jupyter)
    figure = os.path.splitext(os.path.splitext(name)[0])[0] + ".png"
    plt.savefig(figure, bbox_inches="tight")
    print("Figure saved in " + figure)
