#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ensemble class.

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import config as cfg
import numpy as np
import pandas as pd
import os
import shutil

from modules.models import import_model, import_smrt

model = import_model()
if cfg.run_smrt:
    smrt = import_smrt()
import modules.met_tools as met
import modules.internal_fns as fns
import modules.filters as flt


def _smrt_rows(observations):
    """
    observations is a (time x observed variables) array, so a plain
    'np.where(...)' repeats a date once per variable, and SMRT would
    run several times for the same profile. Fixing this
    """
    return np.unique(np.where(~np.isnan(observations))[0])


def _last_values(noise):
    """Last value of each perturbation parameter of a member."""
    return np.vstack(list(noise.values()))[:, -1]


class SnowEnsemble:
    """
    Main class containing the ensemble of simulations
    (rows are timesteps)
    """

    def __init__(self, lat_idx, lon_idx, real_time_restart=False):

        self.members = cfg.ensemble_members
        self.temp_dest = None
        self.lat_idx = lat_idx
        self.lon_idx = lon_idx
        self.forcing = []
        self.Neff = None

        self.real_time_restart = real_time_restart

        # Inicialice open loop storage lists
        self.origin_state = pd.DataFrame()
        self.origin_dump = []

        # Inicialice lists of members
        self.state_membres = [0 for i in range(self.members)]
        self.out_members = [0 for i in range(self.members)]
        self.noise = [0 for i in range(self.members)]

        if cfg.da_algorithm in [
            "EnKF",
            "IEnKF",
            "ES",
            "IES",
            "IES-MCMC_AI",
            "IES-MCMC",
            "PIES",
            "ProPBS",
            "AdaPBS",
        ]:
            self.noise_iter = [0 for i in range(self.members)]
            self.out_members_iter = [0 for i in range(self.members)]
            self.out_members_iter_temporal = [0 for i in range(self.members)]

        # Inicialice prior weights = 1
        self.wgth = np.ones(self.members) / self.members
        self.lowNeff = False

        # Inicialice step value
        self.step = -1

        # redraw_prior: posterior shape of the parameters (filters)
        self.func_shape_arr = None

        # Inicialice obs and forz
        self.observations = []

        # MCMC storage
        if cfg.da_algorithm in ["IES-MCMC_AI", "IES-MCMC"]:
            self.state_members_mcmc = [0 for i in range(self.members)]
            self.noise_mcmc = [0 for i in range(self.members)]
            self.out_members_mcmc = [0 for i in range(self.members)]
            self.train_parameters = [0 for i in range(cfg.max_iterations + 1)]
            self.train_pred = [0 for i in range(cfg.max_iterations + 1)]

    def store_train_data(self, parameters, predictions, kalman_iter):

        self.train_parameters[kalman_iter] = parameters.copy()

        self.train_pred[kalman_iter] = predictions.copy()

    def _run_model(self, forcing, dump):
        """
        Run the model over the window with this forcing, from dump (the
        state at the end of the previous window; None: from the beginning).
        Returns the output (with SMRT if run_smrt) and the dump at the end
        of the window. The model directory is self.temp_dest.
        """
        # FSM2 and SNOWPACK read the restart (dump) only if step != 0: with
        # real_time_restart the run starts from it at step 0 too
        step = 1 if self.real_time_restart else self.step
        model.model_forcing_wrt(forcing, self.temp_dest, step)

        if cfg.numerical_model in ["FSM2", "SNOWPACK"]:
            if dump is not None:
                model.write_dump(dump, self.temp_dest)
            model.model_run(self.temp_dest)
            # same step as written (SNOWPACK drops the overlap row)
            state, dump = model.model_read_output(self.temp_dest, step)

        elif cfg.numerical_model in ["FSM2mem", "dIm", "snow17"]:
            if dump is not None:
                state, dump = model.model_run(forcing, dump)
            else:
                state, dump = model.model_run(forcing)

        else:
            raise Exception("Numerical model not implemented")

        if cfg.run_smrt:  # FSM2, FSM2mem or SNOWPACK (pre_cheks)
            k = forcing["k"].values[0]
            state = smrt.run_SMRT(_smrt_rows(self.observations), state, k)

        return state, dump

    def _remove_model_copy(self):
        """Remove the temporal model directory."""
        try:
            shutil.rmtree(os.path.split(self.temp_dest)[0], ignore_errors=True)
        except TypeError:
            pass

    def create(
        self,
        forcing_sbst,
        observations_sbst,
        error_sbst,
        step,
        readGSC=False,
        GSC_filename=None,
    ):

        self.step = step
        self.wgth = np.ones(self.members) / self.members  # prior weights
        self.observations = observations_sbst.copy()
        self.errors = error_sbst.copy()
        self.forcing = forcing_sbst.copy()

        # The window goes on from the end of the previous one (or from the
        # restart file with real_time_restart)
        from_dump = step != 0 or self.real_time_restart

        if cfg.load_prev_run:  # Use posteriors as priors
            filename = (
                "cell_"
                + str(self.lat_idx)
                + "_"
                + str(self.lon_idx)
                + ".pkl.blp"
            )
            filename = os.path.join(cfg.output_path, filename)
            posteriors = fns.io_read(filename)["DA_Results"]

        if readGSC:
            GSC_path = os.path.join(
                cfg.spatial_propagation_storage_path, GSC_filename
            )

        # create temporal FSM2
        self.temp_dest = model.model_copy(self.lat_idx, self.lon_idx)

        # open loop simulation (last open-loop dump, also after a
        # real_time_restart, when origin_dump keeps the dumps of the
        # previous run)
        origin_state_tmp, origin_dump_tmp = self._run_model(
            forcing_sbst, self.origin_dump[-1] if from_dump else None
        )

        # Store model outputs
        self.origin_state = pd.concat(
            [self.origin_state, origin_state_tmp.copy()]
        )
        self.origin_dump.append(origin_dump_tmp.copy())

        # Ensemble generator
        # TODO: Parallelize this loop
        for mbr in range(self.members):

            if readGSC:
                member_forcing, noise_tmp = met.perturb_parameters(
                    forcing_sbst,
                    lat_idx=self.lat_idx,
                    lon_idx=self.lon_idx,
                    member=mbr,
                    readGSC=True,
                    GSC_filename=GSC_path,
                )
            elif cfg.load_prev_run:
                member_forcing, noise_tmp = met.perturb_parameters(
                    forcing_sbst,
                    lat_idx=self.lat_idx,
                    lon_idx=self.lon_idx,
                    posteriors=posteriors,
                )
            elif not from_dump:
                member_forcing, noise_tmp = met.perturb_parameters(
                    forcing_sbst
                )
            else:
                if cfg.da_algorithm in ["PF", "PBS"]:
                    if cfg.redraw_prior:
                        # new parameters from the posterior shape
                        noise_tmp = flt.redraw(self.func_shape_arr)
                    else:
                        # posterior parameters of the previous window
                        noise_tmp = _last_values(self.noise[mbr])
                else:
                    # if kalman is used, use the posterior noise of the
                    # previous run
                    noise_tmp = _last_values(self.noise_iter[mbr])
                member_forcing, noise_tmp = met.perturb_parameters(
                    forcing_sbst, noise=noise_tmp, update=True
                )

            if not from_dump:
                dump = None
            elif cfg.da_algorithm in ["PBS", "PF"]:
                dump = self.out_members[mbr]
            else:  # if kalman, updated dump
                dump = self.out_members_iter[mbr]

            state_tmp, dump_tmp = self._run_model(member_forcing, dump)

            # store model outputs and perturbation parameters
            self.state_membres[mbr] = state_tmp.copy()

            self.out_members[mbr] = dump_tmp.copy()

            self.noise[mbr] = noise_tmp.copy()

        self._remove_model_copy()

    def iter_update(
        self, step=None, updated_pars=None, create=None, iteration=None
    ):

        if create:  # If there is observational data update the ensemble

            # create temporal model dir
            self.temp_dest = model.model_copy(self.lat_idx, self.lon_idx)

            # Ensemble generator
            for mbr in range(self.members):

                noise_tmp = updated_pars[:, mbr]
                member_forcing, noise_k_tmp = met.perturb_parameters(
                    self.forcing, noise=noise_tmp, update=True
                )

                state_tmp, dump_tmp = self._run_model(
                    member_forcing,
                    (
                        self.out_members_iter[mbr]
                        if step != 0 or self.real_time_restart
                        else None
                    ),
                )

                self.state_membres[mbr] = state_tmp.copy()

                self.noise_iter[mbr] = noise_k_tmp.copy()

                self.out_members_iter_temporal[mbr] = dump_tmp.copy()

            self._remove_model_copy()

        else:  # if there is not obs data just write the kalman noise
            self.noise_iter = self.noise.copy()
            self.out_members_iter = self.out_members.copy()

    def update_iter_restarts(self):
        self.out_members_iter = self.out_members_iter_temporal.copy()

    def resample(self, resampled_particles, do_res=True):

        # Particles
        new_out = [self.out_members[x].copy() for x in resampled_particles]
        self.out_members = new_out.copy()

        # Noise
        new_out = [self.noise[x].copy() for x in resampled_particles]
        self.noise = new_out.copy()

        if cfg.da_algorithm in ["PIES", "AdaPBS"] and do_res:
            new_out = [self.noise_iter[x].copy() for x in resampled_particles]
            self.noise_iter = new_out.copy()

            new_out = [
                self.out_members_iter[x].copy() for x in resampled_particles
            ]
            self.out_members_iter = new_out.copy()

    def season_rejuvenation(self):
        for mbr in range(self.members):
            _, noise_tmp = met.perturb_parameters(self.forcing)
            for cont, condition in enumerate(cfg.season_rejuvenation):
                if condition:

                    self.noise[mbr][cfg.vars_to_perturbate[cont]] = noise_tmp[
                        cfg.vars_to_perturbate[cont]
                    ].copy()

                    try:
                        self.noise_iter[mbr][cfg.vars_to_perturbate[cont]] = (
                            noise_tmp[cfg.vars_to_perturbate[cont]].copy()
                        )
                    except AttributeError:
                        pass

    def create_MCMC(self, mcmc_storage, step):

        # create temporal model dir
        self.temp_dest = model.model_copy(self.lat_idx, self.lon_idx)

        # Ensemble generator
        for mbr in range(self.members):

            noise_tmp = mcmc_storage[:, mbr]
            member_forcing, noise_k_tmp = met.perturb_parameters(
                self.forcing, noise=noise_tmp, update=True
            )

            state_tmp, dump_tmp = self._run_model(
                member_forcing,
                (
                    self.out_members_iter[mbr]
                    if step != 0 or self.real_time_restart
                    else None
                ),
            )

            self.state_members_mcmc[mbr] = state_tmp.copy()
            self.out_members_mcmc[mbr] = dump_tmp.copy()
            self.noise_mcmc[mbr] = noise_k_tmp.copy()

        self._remove_model_copy()

    def save_space(self):

        self.state_membres = [
            fns.reduce_size_state(x, self.observations)
            for x in self.state_membres
        ]

    def reduce_precision(self):
        # float32 halves the memory of float64 with negligible differences in
        # the assimilation (float16 with rounding changed the results)
        self.state_membres = [x.astype(np.float32) for x in self.state_membres]

    def rm_forz(self):
        self.forcing = None
