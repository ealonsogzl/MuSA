#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module of the numerical model (and of its SMRT coupling) selected in
config.py, in one place for all the modules that need it.

importlib.import_module returns the module from sys.modules when it is still
being imported, as "import modules.fsm_tools as model" did, so the circular
imports between the model modules and internal_fns keep working.
"""

import importlib

import config as cfg

MODEL_MODULES = {
    "FSM2": "modules.fsm_tools",
    "FSM2mem": "modules.fsm2_mem_tools",
    "dIm": "modules.dIm_tools",
    "snow17": "modules.snow17_tools",
    "SNOWPACK": "modules.snowpack_tools",
}

SMRT_MODULES = {
    "FSM2": "modules.FSM2SMRT",
    "FSM2mem": "modules.FSM2SMRT",
    "SNOWPACK": "modules.SNOWPACK2SMRT",
}


def import_model():
    """Module of cfg.numerical_model."""
    try:
        name = MODEL_MODULES[cfg.numerical_model]
    except KeyError:
        raise Exception(
            "Model not implemented: {} (choose from {})".format(
                cfg.numerical_model, list(MODEL_MODULES)
            )
        )
    return importlib.import_module(name)


def import_smrt():
    """SMRT coupling of cfg.numerical_model (None if it has none)."""
    name = SMRT_MODULES.get(cfg.numerical_model)
    return importlib.import_module(name) if name else None
