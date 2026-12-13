"""
Complete MuSA runs with the example of the repository (several minutes),
compared with tests/reference_results.json:

    MUSA_FULL_TESTS=1 python -m unittest discover -s tests -v

After a change that is meant to change the results, update the reference
values (and check the change first):

    MUSA_FULL_TESTS=1 MUSA_UPDATE_REFERENCE=1 \
        python -m unittest tests.test_runs
"""

import json
import os
import shutil
import unittest

import numpy as np

from tests.helpers import REPO, load_results, make_case, run_case

FULL = os.environ.get("MUSA_FULL_TESTS") == "1"
UPDATE = os.environ.get("MUSA_UPDATE_REFERENCE") == "1"
REFERENCE = os.path.join(REPO, "tests", "reference_results.json")

POINT = {"seed": "1", "ensemble_members": "10", "nprocess": "2"}
CASES = {
    "point_dIm_PBS": dict(POINT, numerical_model="dIm"),
    "point_snow17_IES": dict(
        POINT, numerical_model="snow17", da_algorithm='"IES"'
    ),
    "point_FSM2mem_EnKF": dict(
        POINT, numerical_model="FSM2mem", da_algorithm='"EnKF"'
    ),
    "point_FSM2_PBS": dict(POINT, numerical_model="FSM2"),
    "distributed_dIm_PBS": dict(
        POINT, numerical_model="dIm", implementation='"distributed"'
    ),
    # the same results as without member_processes (same reference)
    "point_FSM2_PBS_member_processes": dict(
        POINT, numerical_model="FSM2", member_processes="2"
    ),
    "distributed_dIm_PBS_member_processes": dict(
        POINT,
        numerical_model="dIm",
        implementation='"distributed"',
        member_processes="2",
    ),
    "spatial_FSM2mem_IES": dict(
        POINT,
        numerical_model="FSM2mem",
        implementation='"Spatial_propagation"',
        da_algorithm='"IES"',
        max_iterations="2",
        ensemble_members="5",
    ),
}


def summary(results):
    """Mean snd of the observations, the open loop and the posterior."""
    obs, ol, post = [], [], []
    for tables in results.values():
        o = tables["DA_Results"]["snd"].to_numpy(float)
        ok = ~np.isnan(o)
        obs.append(o[ok])
        ol.append(tables["OL_Sim"]["snd"].to_numpy(float)[ok])
        post.append(tables["mean_Post"]["snd"].to_numpy(float)[ok])
    obs, ol, post = map(np.concatenate, (obs, ol, post))
    return {
        "cells": len(results),
        "observations": int(obs.size),
        "error_open_loop": float(np.mean(np.abs(obs - ol))),
        "error_posterior": float(np.mean(np.abs(obs - post))),
        "posterior_nan": float(np.isnan(post).mean()),
        "mean_posterior": float(np.nanmean(post)),
    }


@unittest.skipUnless(FULL, "complete runs: set MUSA_FULL_TESTS=1")
class TestRuns(unittest.TestCase):
    reference = {}

    @classmethod
    def setUpClass(cls):
        if os.path.isfile(REFERENCE):
            with open(REFERENCE) as f:
                cls.reference = json.load(f)

    @classmethod
    def tearDownClass(cls):
        if UPDATE:
            with open(REFERENCE, "w") as f:
                json.dump(cls.reference, f, indent=2, sort_keys=True)

    def check(self, name, reference=None):
        values = CASES[name]
        reference = reference or name
        fortran = shutil.which("gfortran")
        if values["numerical_model"] == "FSM2" and not fortran:
            self.skipTest("FSM2 needs gfortran")
        case = make_case(**values)
        try:
            rc, log = run_case(case)
            self.assertEqual(rc, 0, log[-3000:])
            s = summary(load_results(case))
        finally:
            shutil.rmtree(case, ignore_errors=True)

        self.assertGreater(s["observations"], 0)
        self.assertEqual(s["posterior_nan"], 0)
        self.assertLess(s["error_posterior"], s["error_open_loop"])
        if UPDATE:
            if reference == name:
                self.reference[name] = s
            return
        self.assertIn(reference, self.reference, "no reference values")
        for key, value in self.reference[reference].items():
            self.assertAlmostEqual(
                s[key], value, delta=1e-6 * max(1, abs(value)), msg=key
            )

    def test_point_dIm_PBS(self):
        self.check("point_dIm_PBS")

    def test_point_snow17_IES(self):
        self.check("point_snow17_IES")

    def test_point_FSM2mem_EnKF(self):
        self.check("point_FSM2mem_EnKF")

    def test_point_FSM2_PBS(self):
        self.check("point_FSM2_PBS")

    def test_distributed_dIm_PBS(self):
        self.check("distributed_dIm_PBS")

    def test_point_FSM2_PBS_member_processes(self):
        self.check("point_FSM2_PBS_member_processes", "point_FSM2_PBS")

    def test_distributed_dIm_PBS_member_processes(self):
        # member processes inside the processes of the cells
        self.check(
            "distributed_dIm_PBS_member_processes", "distributed_dIm_PBS"
        )

    def test_spatial_FSM2mem_IES(self):
        self.check("spatial_FSM2mem_IES")


if __name__ == "__main__":
    unittest.main()
