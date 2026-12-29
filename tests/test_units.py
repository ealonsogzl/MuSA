"""
Fast tests of MuSA functions (seconds), with the example of the repository.
Run from the repository folder:

    python -m unittest discover -s tests -v
"""

import contextlib
import datetime as dt
import glob
import importlib.util
import io
import os
import shutil
import tempfile
import time
import unittest
import warnings
import zipfile
from unittest import mock

import netCDF4 as nc
import numpy as np

import tests.helpers as helpers
from tests.helpers import config

import modules.filters as flt  # noqa: E402
import modules.internal_fns as ifn  # noqa: E402
import modules.met_tools as met  # noqa: E402
import modules.models as models  # noqa: E402
import modules.results as res  # noqa: E402
import modules.spatialMuSA as spM  # noqa: E402
from modules.internal_class import SnowEnsemble  # noqa: E402


def dates(ini, end):
    return ifn.generate_dates(
        dt.datetime.strptime(ini, "%Y-%m-%d %H:%M"),
        dt.datetime.strptime(end, "%Y-%m-%d %H:%M"),
    )


class TestSnow17Density(unittest.TestCase):
    def test_rounding(self):
        """Without snowfall nor melt, the rounding of SWE is not melt."""
        from modules.snow17 import swe_to_thickness

        def snd(swe):
            return swe_to_thickness(
                swe, 100.0, 300.0, 3600.0, 300.0, 500.0, 100.0, 864000.0
            )[0]

        constant = np.full(500, 300.0)
        noise = constant * (1 + 1e-15 * (-1) ** np.arange(500))
        np.testing.assert_allclose(snd(noise), snd(constant))


class TestDates(unittest.TestCase):
    def test_hourly(self):
        del_t = dates("2019-01-01 00:00", "2019-01-02 00:00")
        self.assertEqual(len(del_t), 25)

    def test_dt_read_when_called(self):
        with config(dt=10800):
            self.assertEqual(
                len(dates("2019-01-01 00:00", "2019-01-02 00:00")), 9
            )

    def test_end_not_in_timestep(self):
        with config(dt=10800):
            with self.assertRaises(Exception):
                dates("2019-01-01 00:00", "2019-01-01 23:00")


class TestLMDS(unittest.TestCase):
    def test_distances(self):
        """LMDS of points of a plane keeps their distances."""
        from scipy.spatial import distance

        points = np.random.default_rng(0).random((60, 2)) * 100
        lands = np.arange(0, 60, 6)
        new = spM.landmark_MDS(
            distance.cdist(points[lands], points), lands, 2
        )
        np.testing.assert_allclose(distance.pdist(new), distance.pdist(points))


class TestWindows(unittest.TestCase):
    """Smoother windows: point/distributed and spatial must be the same."""

    def windows(self, **values):
        with config(da_algorithm="IES", filter_DAW=None, load_prev_run=False,
                    **values):
            del_t = dates(values["date_ini"], values["date_end"])
            point = ifn.simulation_steps(
                np.full(len(del_t), np.nan), np.asarray([])
            )["Assimilation_steps"][:-1]
            spatial = spM.domain_steps()
        np.testing.assert_array_equal(point, spatial)
        return list(spatial)

    def test_default(self):
        w = self.windows(date_ini="2018-09-01 00:00",
                         date_end="2020-08-30 23:00")
        self.assertEqual(w, [0, 8760])

    def test_season_start_after_date_ini(self):
        w = self.windows(date_ini="2018-09-01 00:00",
                         date_end="2020-08-30 23:00",
                         season_ini_month=10, season_ini_day=15)
        self.assertEqual(w, [0, 1056, 9816])

    def test_no_season_start(self):
        w = self.windows(date_ini="2018-12-15 00:00",
                         date_end="2019-03-10 23:00")
        self.assertEqual(w, [0])

    def test_daw_without_observations(self):
        """filter_DAW: a window without observations joins the next one."""
        with config(da_algorithm="PF", filter_DAW=720, load_prev_run=False,
                    date_ini="2018-09-01 00:00",
                    date_end="2020-08-30 23:00"):
            del_t = dates("2018-09-01 00:00", "2020-08-30 23:00")
            observations = np.full(len(del_t), np.nan)
            observations[[100, 5000]] = 1.0
            steps = ifn.simulation_steps(
                observations, del_t[[100, 5000]]
            )["Assimilation_steps"]
        self.assertEqual(list(steps), [0, 719, 5039, len(del_t)])

    def test_daw_longer_than_half_the_period(self):
        """One window with the whole period (it was an IndexError)."""
        n = 17520
        for daw, expected in ((n // 2, [0, n // 2 - 1, n]),
                              (n // 2 + 1, [0, n]), (n + 1, [0, n])):
            with config(da_algorithm="PF", filter_DAW=daw, load_prev_run=False,
                        date_ini="2018-09-01 00:00",
                        date_end="2020-08-30 23:00"):
                del_t = dates("2018-09-01 00:00", "2020-08-30 23:00")
                steps = ifn.simulation_steps(np.ones(n), del_t[[100, 5000]])
            self.assertEqual(list(steps["Assimilation_steps"]), expected)

    def test_daw_only_with_filters(self):
        for algorithm in ("PF", "EnKF", "IEnKF", "deterministic_OL"):
            with config(da_algorithm=algorithm, filter_DAW=720):
                ifn.pre_cheks()
        for algorithm in ("PBS", "ProPBS", "AdaPBS", "PIES", "ES", "IES",
                          "IES-MCMC", "IES-MCMC_AI"):
            with config(da_algorithm=algorithm, filter_DAW=720):
                with self.assertRaisesRegex(Exception, "only for the filters"):
                    ifn.pre_cheks()

    def test_three_hours(self):
        w = self.windows(date_ini="2018-09-01 00:00",
                         date_end="2020-08-30 21:00", dt=10800)
        self.assertEqual(w, [0, 2920])

    def test_half_an_hour(self):
        """One window per season, not one per step between 0:00 and 1:00."""
        w = self.windows(date_ini="2018-09-01 00:00",
                         date_end="2020-08-30 23:30", dt=1800)
        self.assertEqual(w, [0, 17520])


class TestSpatialWindows(unittest.TestCase):
    """Spatial_propagation: the DA windows are shared by all the cells."""

    def setUp(self):
        self.del_t = dates("2018-09-01 00:00", "2020-08-30 23:00")
        self.dates_obs = ifn.get_dates_obs()
        self.dry = np.full(len(self.del_t), np.nan)  # cell without data

    def test_filter_windows(self):
        with config(implementation="Spatial_propagation", filter_DAW=None,
                    da_algorithm="EnKF", load_prev_run=False):
            starts = list(spM.domain_steps())
            cell = ifn.simulation_steps(self.dry, self.dates_obs)
            self.assertEqual(list(cell["Assimilation_steps"][:-1]), starts)
            # 1 + one per date with data (2019-05-09 has no data)
            self.assertEqual(len(starts), len(self.dates_obs))
        with config(implementation="distributed", filter_DAW=None,
                    da_algorithm="EnKF", load_prev_run=False):
            # point_scale/distributed: only the observations of the cell
            cell = ifn.simulation_steps(self.dry, self.dates_obs)
            self.assertEqual(
                list(cell["Assimilation_steps"]), [0, len(self.del_t)]
            )

    def test_daw_windows(self):
        with config(implementation="Spatial_propagation", filter_DAW=720,
                    da_algorithm="EnKF", load_prev_run=False):
            starts = list(spM.domain_steps())
        obs = np.searchsorted(self.del_t, self.dates_obs)
        for a, b in zip(starts[:-1], starts[1:]):
            self.assertTrue(np.any((obs >= a) & (obs < b)))
        self.assertLess(len(starts), len(self.del_t) // 720)

    def test_prior_maps(self):
        """One per window unless all the parameters are kept."""
        for algorithm in ("IES", "EnKF"):
            with config(implementation="Spatial_propagation", filter_DAW=None,
                        da_algorithm=algorithm, load_prev_run=False):
                starts = spM.domain_steps()
                for origin, maps in ((["prior", "prior"], len(starts)),
                                     (["keep", "posterior"], len(starts)),
                                     (["keep", "keep"], 1)):
                    with config(DAW_parameters=origin):
                        self.assertEqual(spM.n_prior_maps(starts), maps)

    def test_empty_date(self):
        """
        A date of dates_obs without data in the domain cuts no window (data
        only in cells with mask 0 is not in the domain).
        """
        tmp = tempfile.mkdtemp(prefix="musa_obs_")
        try:
            obs = os.path.join(tmp, "Obs")
            os.makedirs(obs)
            for f in glob.glob(os.path.join(helpers.cfg.nc_obs_path, "*.nc")):
                shutil.copy(f, obs)
            empty = os.path.join(obs, "obs_20190115_1m.nc")
            shutil.copy(os.path.join(obs, "obs_20190221_1m.nc"), empty)
            with nc.Dataset(empty, "a") as ds:
                ds.variables["HS"][:] = np.nan
                ds.variables["HS"][0, 0, 0] = 1.0
            mask = os.path.join(tmp, "mask.nc")
            shutil.copy(helpers.cfg.nc_maks_path, mask)
            with nc.Dataset(mask, "a") as ds:
                ds.variables["mask"][0, 0] = 0  # the masks are 0/1
            dates_obs = sorted(helpers.cfg.dates_obs + ["2019-01-15 12:00"])
            with config(implementation="Spatial_propagation", filter_DAW=None,
                        da_algorithm="EnKF", load_prev_run=False):
                starts = list(spM.domain_steps())
                with_data = ifn.domain_obs_dates()
                with config(nc_obs_path=obs, nc_maks_path=mask,
                            dates_obs=dates_obs):
                    self.assertEqual(ifn.domain_obs_dates(), with_data)
                    self.assertEqual(list(spM.domain_steps()), starts)
        finally:
            shutil.rmtree(tmp)


class TestSpatialAssim(unittest.TestCase):
    """Which errors of the update leave the prior of the cell."""

    def assim(self, ens_klm=None, neig_error=None, j=0, steps=4):
        """spatial_assim of cell (3, 3), iteration j; the ensemble."""
        members = 3
        ensemble = mock.MagicMock()
        ensemble.observations = np.array([0.5, np.nan])
        ensemble.members = members
        ensemble.noise = [
            {var: np.ones(steps) for var in ifn.cfg.vars_to_perturbate}
            for _ in range(members)
        ]
        ensemble.noise_iter = [
            {var: np.full(steps, 2.0) for var in ifn.cfg.vars_to_perturbate}
            for _ in range(members)
        ]
        neig = (np.array([0.4]), np.ones((1, members)), np.array([0.01]),
                np.array([3]), np.array([4]))
        rho = ([np.ones(1)] * len(ifn.cfg.vars_to_perturbate), np.ones((1, 1)))
        updated = np.ones((len(ifn.cfg.vars_to_perturbate), members))
        with contextlib.ExitStack() as stack:
            patch = stack.enter_context
            patch(config(var_to_prop=list(ifn.cfg.var_to_assim)))
            patch(mock.patch.object(spM.glob, "glob", return_value=["ens"]))
            patch(mock.patch.object(spM.ifn, "io_read", return_value=ensemble))
            patch(mock.patch.object(spM.ifn, "io_write"))
            patch(mock.patch.object(
                spM, "get_neig_info", return_value=neig,
                side_effect=neig_error))
            patch(mock.patch.object(
                spM, "generate_local_rho", return_value=rho))
            patch(mock.patch.object(
                spM.flt, "transform_space", side_effect=lambda x, _: x))
            patch(mock.patch.object(
                spM.flt, "ens_klm", side_effect=ens_klm,
                return_value=updated))
            patch(contextlib.redirect_stdout(io.StringIO()))
            spM.spatial_assim(3, 3, 0, j)
        return ensemble

    def test_bug_stops(self):
        """A bug is not hidden as a cell without update."""
        with self.assertRaises(KeyError):
            self.assim(neig_error=KeyError("snd"))
        with self.assertRaises(ValueError):
            self.assim(ens_klm=ValueError("shapes do not match"))

    def test_numerical_failure(self):
        """LinAlgError: try without localisation, then keep the prior."""
        fail = np.linalg.LinAlgError("not positive definite")
        updated = np.ones((len(ifn.cfg.vars_to_perturbate), 3))
        ensemble = self.assim(ens_klm=[fail, updated])
        ensemble.iter_update.assert_called_once()
        self.assertTrue(ensemble.iter_update.call_args.kwargs["create"])
        ensemble = self.assim(ens_klm=[fail, fail])
        ensemble.iter_update.assert_called_once_with(create=False)
        # later iterations: the parameters of the previous one, run again
        ensemble = self.assim(ens_klm=[fail, fail], j=1)
        ensemble.iter_update.assert_called_once()
        _, parameters = ensemble.iter_update.call_args.args
        np.testing.assert_array_equal(parameters, updated * 2)

    def test_one_step_window(self):
        """Filters with observations in consecutive time steps."""
        ensemble = self.assim(steps=1)
        ensemble.iter_update.assert_called_once()
        self.assertTrue(ensemble.iter_update.call_args.kwargs["create"])


class TestSpatialWait(unittest.TestCase):
    def test_prior_without_delay(self):
        """The prior ensembles of a later window are found without waiting."""
        tmp = tempfile.mkdtemp(prefix="musa_ens_")
        try:
            for k in range(len(ifn.expand_grid())):
                name = "1pri_ensbl_{}.pkl.blp".format(k)
                open(os.path.join(tmp, name), "w").close()
            with config(save_ensemble_path=tmp), mock.patch.object(
                spM.time, "sleep"
            ) as sleep:
                spM.wait_for_ensembles(1, 0)
            self.assertNotIn(mock.call(2), sleep.call_args_list)
        finally:
            shutil.rmtree(tmp)

    def test_ensembles_in_output_path(self):
        """save_ensemble_path = output_path: last iteration of a window."""
        tmp = tempfile.mkdtemp(prefix="musa_ens_")
        j = ifn.cfg.max_iterations - 1
        try:
            for k in range(len(ifn.expand_grid())):
                name = "0_{}it_ensbl_{}.pkl.blp".format(j, k)
                open(os.path.join(tmp, name), "w").close()
            with config(save_ensemble_path=tmp, output_path=tmp + "/"), \
                    mock.patch.object(spM.time, "sleep"):
                spM.wait_for_ensembles(0, 0, j)
            self.assertEqual(len(os.listdir(tmp)), len(ifn.expand_grid()))
        finally:
            shutil.rmtree(tmp)

    def test_restart_cells_done(self):
        """restart_run: a cell already updated is not done again."""
        save = tempfile.mkdtemp(prefix="musa_ens_")
        output = tempfile.mkdtemp(prefix="musa_ens_")
        try:
            for folder, name in ((save, "1pri_ensbl_0_1_obsTrue"),
                                 (save, "1_1it_ensbl_0_2_obsFalse"),
                                 (output, "1_1it_ensbl_0_3_obsTrue"),
                                 (output, "0_1it_ensbl_0_4_obsTrue")):
                open(os.path.join(folder, name + ".pkl.blp"), "w").close()
            with config(save_ensemble_path=save, output_path=output,
                        max_iterations=2, restart_run=True):
                self.assertEqual(len(spM.find_ensembles(1)), 3)
                self.assertEqual(len(spM.find_ensembles(1, 0)), 2)
                self.assertEqual(len(spM.find_ensembles(1, 1, "0_3_")), 1)
                self.assertEqual(spM.find_ensembles(1, 0, "0_1_"), [])
                with mock.patch.object(spM.ifn, "io_read") as read, \
                        mock.patch.object(spM, "prepare_forcing") as forcing:
                    for cell in ((0, 2), (0, 3)):
                        spM.create_ensemble_cell(*cell, None, 1, 1)
                        spM.spatial_assim(*cell, 1, 0)
                        spM.spatial_assim(*cell, 1, 1)
                read.assert_not_called()
                forcing.assert_not_called()
            with config(save_ensemble_path=save, output_path=output,
                        max_iterations=2, restart_run=False):
                self.assertEqual(len(spM.find_ensembles(1)), 1)
                self.assertEqual(spM.find_ensembles(1, 0), [])
        finally:
            shutil.rmtree(save)
            shutil.rmtree(output)

    def test_whole_files(self):
        """io_write: a file is under its name only when complete."""
        tmp = tempfile.mkdtemp(prefix="musa_ens_")
        name = os.path.join(tmp, "0pri_ensbl_1_1_obsTrue.pkl.blp")
        try:
            ifn.io_write(name, {"a": 1})
            # killed before the end of the write of a new version
            with mock.patch("os.replace", side_effect=OSError("killed")):
                with self.assertRaises(OSError):
                    ifn.io_write(name, {"a": 2})
            self.assertEqual(ifn.io_read(name), {"a": 1})
            self.assertEqual(glob.glob(os.path.join(tmp, "*.pkl.blp")), [name])
            ifn.io_write(name, {"a": 2})
            self.assertEqual(ifn.io_read(name), {"a": 2})
        finally:
            shutil.rmtree(tmp)


class TestNumbaCache(unittest.TestCase):
    def test_changed_source(self):
        """FSM2mem is compiled again if any of its files changes."""
        from modules.fsm2 import _remove_stale_cache

        folder = tempfile.mkdtemp()
        try:
            compiled = os.path.join(folder, "__pycache__", "_loop.x.nbi")
            source = os.path.join(folder, "_constants.py")
            os.mkdir(os.path.dirname(compiled))
            for text, kept in (("G = 9.81", False), ("G = 9.81", True),
                               ("G = 9.80", False)):
                for name, content in ((source, text), (compiled, "")):
                    with open(name, "w") as f:
                        f.write(content)
                _remove_stale_cache(folder)
                self.assertEqual(os.path.exists(compiled), kept)
        finally:
            shutil.rmtree(folder)


class TestDistances(unittest.TestCase):
    def distances(self, dist_algo, distance_mat_calc, coords):
        """Distances (dist_0.nc) and correlations of get_rho."""
        tmp = tempfile.mkdtemp(prefix="musa_dist_")
        try:
            with config(dist_algo=dist_algo, c=[1.2, 1.2],
                        distance_mat_calc=distance_mat_calc,
                        spatial_propagation_storage_path=tmp), \
                    mock.patch.object(spM, "calculate_coords",
                                      return_value=coords), \
                    contextlib.redirect_stdout(io.StringIO()):
                rho = spM.get_rho(0)[0].toarray()
            with nc.Dataset(os.path.join(tmp, "dist_0.nc")) as ds:
                dist = np.ma.filled(ds["Dist"][:], np.nan)
        finally:
            shutil.rmtree(tmp)
        return dist, rho

    def test_kdtree_as_regular(self):
        """
        KDtree gives the distances and correlations of Regular, also with
        another dist_algo and with two cells at distance 0.
        """
        coords = np.array([[0, 0], [0, 0], [1, 0], [2, 1], [5, 5]], float)
        for dist_algo in ("euclidean", "cityblock"):
            regular = self.distances(dist_algo, "Regular", coords)
            kdtree = self.distances(dist_algo, "KDtree", coords)
            for a, b in zip(kdtree, regular):
                np.testing.assert_allclose(a, b, err_msg=dist_algo)


    def test_local_rho(self):
        """Correlations of the neighbours with several dates per cell."""
        tmp = tempfile.mkdtemp(prefix="musa_dist_")
        grid = np.indices((4, 5)).reshape(2, -1).T * 5.0
        dist = np.linalg.norm(grid[:, None] - grid[None], axis=2)
        lat, lon = np.array([0, 2, 0, 3, 2]), np.array([1, 2, 1, 4, 2])
        cells = lat * 5 + lon
        try:
            with config(spatial_propagation_storage_path=tmp, c=[12, 12],
                        nc_maks_path=None), \
                    mock.patch.object(ifn, "get_dims", return_value=(4, 5)):
                spM.save_distance(dist, 0)
                rho_par, rho_obs = spM.generate_local_rho(
                    2, 1, lat[:, None], lon[:, None]
                )
                n_par = len(helpers.cfg.vars_to_perturbate)
                np.testing.assert_allclose(
                    rho_par, np.tile(spM.GC(dist[11, cells], 12), (n_par, 1))
                )
                np.testing.assert_allclose(
                    rho_obs, spM.GC(dist[np.ix_(cells, cells)], 12)
                )
        finally:
            shutil.rmtree(tmp)


class TestTopography(unittest.TestCase):
    def feature(self, name, dem, **values):
        """
        Topographic feature of a DEM of 5 m, given with the rows from north to
        south: it must be the same with the rows from south to north.
        """
        to_south = self.feature_file(name, dem, [3.0, 2.0, 1.0], **values)
        to_north = self.feature_file(name, dem[::-1], [1.0, 2.0, 3.0],
                                     **values)
        np.testing.assert_allclose(to_north[::-1], to_south, atol=1e-9)
        return to_south

    def feature_file(self, name, dem, lats, **values):
        tmp = tempfile.mkdtemp(prefix="musa_dem_")
        try:
            path = os.path.join(tmp, "dem.nc")
            with nc.Dataset(path, "w") as ds:
                ds.createDimension("y", dem.shape[0])
                ds.createDimension("x", dem.shape[1])
                ds.createVariable("DEM", "f8", ("y", "x"))[:] = dem
            features = {
                k: k == name for k in helpers.cfg.topographic_features
            }
            with config(dem_path=path, nc_dem_varname="DEM", DEM_res=5,
                        topographic_features=features, **values), \
                    mock.patch.object(ifn, "get_dims",
                                      return_value=(np.array(lats), None)):
                return spM.get_topo_arr()[name]
        finally:
            shutil.rmtree(tmp)

    def test_slope(self):
        """Slope of a plane DEM that rises 10 degrees to the east."""
        cols = np.tile(np.arange(10), (10, 1))
        dem = 2000 + np.tan(np.radians(10)) * cols * 5
        np.testing.assert_allclose(self.feature("slope", dem), 10.0, atol=1e-6)

    def test_dah(self):
        """The slopes facing SSW are the warmest."""
        south, east = np.indices((10, 10)) * 5.0
        dah = []
        for azimuth in (22.5, 112.5, 157.5, 202.5, 247.5):
            a = np.radians(azimuth)
            plane = 2000 - 0.5 * (east * np.sin(a) - south * np.cos(a))
            dah.append(self.feature("DAH", plane)[5, 5])
        self.assertEqual(np.argmax(dah), 3)
        self.assertAlmostEqual(dah[0], -dah[3])  # facing NNE
        self.assertAlmostEqual(dah[1], 0)  # facing ESE
        self.assertAlmostEqual(dah[2], dah[4])

    def test_sx(self):
        """Angle to a wall 20 m high (40 m in the first row), 5 m per cell."""
        dem = np.zeros((9, 9))
        dem[:, 3] = 20  # wall from north to south
        dem[0, 3] = 40
        for wind, col, distance in ((270, 5, 10), (90, 2, 5),
                                    (315, 5, 10)):
            sx = self.feature("Sx", dem, Sx_angle=wind, Sx_dmax=15)
            if wind == 315:  # diagonal: 2 columns are 2 * sqrt(2) cells
                self.assertGreater(sx[6, col], 0.8)
            else:
                np.testing.assert_allclose(sx[:, col],
                                           np.arctan(dem[:, 3] / distance))
            # downwind of the wall more than Sx_dmax, or upwind of it
            self.assertAlmostEqual(sx[6, 8 if wind != 90 else 5], 0)


class TestChecks(unittest.TestCase):
    def test_forcing_period(self):
        del_t = dates("2019-01-01 00:00", "2019-01-02 00:00")
        ifn.check_forcing_period(25, del_t)
        with self.assertRaisesRegex(Exception, "24 timesteps in the files"):
            ifn.check_forcing_period(24, del_t)

    def test_point_of_the_example(self):
        self.assertEqual(tuple(ifn.nc_idx()), (0, 2))

    def test_forcing_path_without_slash(self):
        with config(nc_forcing_path=ifn.cfg.nc_forcing_path.rstrip("/")):
            self.assertEqual(tuple(ifn.nc_idx()), (0, 2))

    def test_forcing_fill_value(self):
        """Missing forcing (_FillValue) is NaN, so forcing_check finds it."""
        folder = tempfile.mkdtemp()
        for day in (1, 2):
            name = os.path.join(folder, "forcing_{}.nc".format(day))
            with nc.Dataset(name, "w") as ds:
                ds.createDimension("time", 24)
                ds.createDimension("northing", 2)
                ds.createDimension("easting", 2)
                # a float and an integer variable
                for var_name, dtype in (("TEMP", "f4"), ("RH", "i4")):
                    var = ds.createVariable(
                        var_name, dtype, ("time", "northing", "easting"),
                        fill_value=-9999,
                    )
                    var[:] = 80
                    if day == 2:
                        var[5, 1, 1] = -9999  # 2019-01-02 05:00
        dates = ("2019-01-01 00:00", "2019-01-02 23:00")
        try:
            block = ifn.cache_forcing_arrays(
                folder, 1, 1, ["TEMP", "RH"], *dates
            )
            for var_name in ("TEMP", "RH"):
                ifn._FORCING_CACHE.clear()  # also without the cache
                single = ifn.nc_array_forcing(folder, 1, 1, var_name, *dates)
                for values in (block[var_name], single):
                    self.assertTrue(np.isnan(values[29]))
                    self.assertEqual(np.isnan(values).sum(), 1)
            self.assertEqual(block["TEMP"].dtype, np.float32)  # unchanged
        finally:
            shutil.rmtree(folder)

    def test_forcing_check_inf(self):
        """Infinite forcing is found as missing forcing."""
        import pandas as pd

        forcing = pd.DataFrame({"year": [2019] * 3, "Ta": [270.0, 271, 272]})
        self.assertFalse(ifn.forcing_check(forcing))
        forcing.loc[1, "Ta"] = np.inf
        self.assertTrue(ifn.forcing_check(forcing))

    def test_forcing_parameters(self):
        """Parameters from the forcing files or their default value (k of
        SMRT with k_var_name failed: strptime of a datetime)."""
        import constants as cnt
        import modules.fsm_tools as fsm

        folder = tempfile.mkdtemp()
        values = {"SW": 100, "LW": 300, "PRECC": 0, "TEMP": 270, "RH": 80,
                  "UA": 2, "PRESS": 80000, "k": 0.4}
        for day in (1, 2):
            name = os.path.join(folder, "forcing_{}.nc".format(day))
            with nc.Dataset(name, "w") as ds:
                ds.createDimension("time", 24)
                ds.createDimension("northing", 2)
                ds.createDimension("easting", 2)
                for var_name, value in values.items():
                    ds.createVariable(
                        var_name, "f4", ("time", "northing", "easting")
                    )[:] = value
        try:
            with config(nc_forcing_path=folder, intermediate_path=folder,
                        date_ini="2019-01-01 00:00",
                        date_end="2019-01-02 23:00", run_smrt=True,
                        save_int_forcing=False, restart_forcing=False,
                        param_var_names={"k_var_name": "k",
                                         "vegh_var_name": "vegh"}):
                forcing = fsm.forcing_table(1, 1)
            self.assertEqual(len(forcing), 48)
            self.assertEqual(list(forcing)[:11], [
                "year", "month", "day", "hours", "SW", "LW", "Prec", "Ta",
                "RH", "Ua", "Ps",
            ])
            self.assertEqual(list(forcing)[-1], "k")
            np.testing.assert_allclose(forcing["k"], 0.4)  # from the files
            # not in the files, and not in param_var_names: constants.py
            np.testing.assert_allclose(forcing["vegh"], cnt.vegh)
            np.testing.assert_allclose(forcing["asmn"], cnt.asmn, rtol=1e-3)
        finally:
            shutil.rmtree(folder)

    def test_repeated_dates_obs(self):
        """Two dates in the same timestep: an observation would be lost."""
        dates_obs = list(ifn.cfg.dates_obs)
        # the same date, and one that goes to the next timestep (12:00)
        for extra in ("2019-02-21 12:00", "2019-02-21 11:30"):
            with config(dates_obs=sorted(dates_obs + [extra])):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with self.assertRaisesRegex(Exception, "more than one"):
                        ifn.pre_cheks()

    def test_renamed_observation_file(self):
        """The time of the observation files is compared with dates_obs."""
        folder = tempfile.mkdtemp()
        try:
            for name in glob.glob(os.path.join(ifn.cfg.nc_obs_path, "*.nc")):
                shutil.copy(name, folder)
            with config(nc_obs_path=folder):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    ifn.check_obs_times()
                self.assertFalse(caught)
                first = sorted(glob.glob(os.path.join(folder, "*.nc")))[0]
                os.rename(first, os.path.join(
                    folder, "zz_" + os.path.basename(first)))
                with self.assertWarnsRegex(UserWarning, "alphabetical"):
                    ifn.check_obs_times()
        finally:
            shutil.rmtree(folder)

    def test_integer_observations(self):
        """Integer observations with missing values (_FillValue)."""
        folder = tempfile.mkdtemp()
        try:
            for n, value in enumerate((3, -99)):
                path = os.path.join(folder, "obs_{}.nc".format(n))
                with nc.Dataset(path, "w") as ds:
                    for dim in ("time", "y", "x"):
                        ds.createDimension(dim, 1)
                    ds.createVariable("obs", "i2", ("time", "y", "x"),
                                      fill_value=-99)[:] = value
            with config(nc_obs_path=folder, obs_var_names=["obs"],
                        nc_maks_path=None, r_cov=[0.04]):
                obs, _ = ifn.obs_array(
                    [dt.datetime(2019, 2, 1), dt.datetime(2019, 3, 1)], 0, 0
                )
            self.assertEqual(obs[~np.isnan(obs)].tolist(), [3])
        finally:
            shutil.rmtree(folder)

    def test_observations_of_a_window(self):
        """obs_array with a window: the same, only the files in it."""
        dates_obs = ifn.get_dates_obs()
        obs, errors = ifn.obs_array(dates_obs, 1, 1)
        first, last = dates_obs[2], dates_obs[5]
        times = dates(ifn.cfg.date_ini, ifn.cfg.date_end)
        inside = (times >= first) & (times <= last)
        obs_w, errors_w = ifn.obs_array(dates_obs, 1, 1, (first, last))
        np.testing.assert_array_equal(obs_w, np.where(inside, obs, np.nan))
        np.testing.assert_array_equal(errors_w[inside], errors[inside])
        self.assertTrue(np.isfinite(obs_w).any())

    def test_active_cells(self):
        """Only mask == 1 runs: not 0, NaN or the fill value."""
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "mask.nc")
        try:
            with nc.Dataset(path, "w") as ds:
                ds.createDimension("y", 2)
                ds.createDimension("x", 3)
                ds.createVariable("mask", "f4", ("y", "x"), fill_value=-9)[
                    :] = [[0, 1, 1], [1, np.nan, -9]]
            with config(nc_maks_path=path), \
                    mock.patch.object(ifn, "get_dims", return_value=(2, 3)):
                # longitude by longitude, the forcing is read in this order
                self.assertEqual(ifn.expand_grid().tolist(),
                                 [[1, 0], [0, 1], [0, 2]])
                # row of each cell in the distances
                self.assertEqual([spM.get_idrow_from_cor(0, 1),
                                  spM.get_idrow_from_cor(0, 2),
                                  spM.get_idrow_from_cor(1, 0)], [0, 1, 2])
                with config(nc_maks_path=None):
                    self.assertEqual(len(ifn.expand_grid()), 6)
        finally:
            shutil.rmtree(folder)

    def test_observations_without_error(self):
        """dynamic_error: every observation of the cells to run has error."""
        nan = np.nan
        folder = tempfile.mkdtemp()
        mask = os.path.join(folder, "mask")
        try:
            with nc.Dataset(mask, "w") as ds:
                ds.createDimension("y", 1)
                ds.createDimension("x", 2)
                ds.createVariable("mask", "f8", ("y", "x"))[:] = [[1, 0]]

            def check(obs, error, **values):
                path = os.path.join(folder, "obs.nc")
                with nc.Dataset(path, "w") as ds:
                    for dim, n in (("time", 1), ("y", 1), ("x", 2)):
                        ds.createDimension(dim, n)
                    for name, data in (("obs", obs), ("error", error)):
                        ds.createVariable(
                            name, "f8", ("time", "y", "x"))[:] = data
                values = dict(dict(nc_maks_path=None,
                                   implementation="distributed"), **values)
                with config(nc_obs_path=folder, obs_var_names=["obs"],
                            obs_error_var_names=["error"], **values), \
                        mock.patch.object(ifn, "nc_idx", return_value=(0, 0)), \
                        mock.patch.object(ifn, "get_dims", return_value=(1, 2)):
                    ifn.check_obs_errors()

            check([3, nan], [0.1, nan])  # no observation: no error needed
            with self.assertRaisesRegex(Exception, "1 observations of obs"):
                check([3, 2], [0.1, nan])
            # the cell is not run
            check([3, 2], [0.1, nan], nc_maks_path=mask)
            check([3, 2], [0.1, nan], implementation="point_scale")
            for values in (dict(nc_maks_path=mask),
                           dict(implementation="point_scale")):
                with self.assertRaisesRegex(Exception, "without error"):
                    check([3, 2], [nan, 0.1], **values)
        finally:
            shutil.rmtree(folder)

    def test_point_out_of_the_grid(self):
        with config(aws_lat=0, aws_lon=0):
            with self.assertRaisesRegex(Exception, "out of the forcing grid"):
                ifn.nc_idx()

    def test_default_configuration(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no warnings either
            ifn.pre_cheks()

    def test_observations_out_of_the_period(self):
        with config(date_ini="2019-09-01 00:00"):
            with self.assertRaisesRegex(Exception, "dates_obs out of"):
                ifn.pre_cheks()

    def test_hpc_task_numbers(self):
        for task_id in (0, 1):  # tasks 1 and 2 of 2
            ifn.check_hpc_task(2, task_id)
        for task_id in (-1, 2):  # tasks 0 and 3 of 2
            with self.assertRaisesRegex(Exception, "numbered from 1"):
                ifn.check_hpc_task(2, task_id)

    def test_var_to_prop(self):
        for var_to_prop in (["SWE"], "snd"):
            with config(implementation="Spatial_propagation",
                        da_algorithm="IES", var_to_assim=["snd"],
                        var_to_prop=var_to_prop):
                with self.assertRaisesRegex(Exception, "var_to_prop must"):
                    ifn.pre_cheks()

    def test_observations_between_timesteps(self):
        dates_obs = list(ifn.cfg.dates_obs)
        dates_obs[0] = dates_obs[0][:-2] + "30"  # hh:30 with dt = 1 h
        with config(dates_obs=dates_obs):
            with self.assertWarnsRegex(UserWarning, "not timesteps"):
                ifn.pre_cheks()


    def test_rain_fraction_float32(self):
        """temp_thld: no NaN with float32 forcing above ~300.75 K."""
        ta = np.array([260.0, 273.689, 301.0, 320.0], dtype=np.float32)
        rain, snow = met.pp_temp_thld_log(ta, np.ones(4, dtype=np.float32))
        self.assertFalse(np.isnan(rain).any() or np.isnan(snow).any())
        np.testing.assert_allclose(rain + snow, 1.0, rtol=1e-6)
        self.assertAlmostEqual(float(rain[1]), 0.5, places=5)

    def test_smrt_without_coupling(self):
        with config(run_smrt=True, numerical_model="dIm"):
            with self.assertRaisesRegex(Exception, "run_smrt is available"):
                ifn.pre_cheks()

    def test_smrt_daily_hour_only_deterministic(self):
        with config(SMRT_daily_hour=18, da_algorithm="PBS"):
            with self.assertRaisesRegex(Exception, "only available with"):
                ifn.pre_cheks()

    def test_smrt_daily_hour_range(self):
        with config(SMRT_daily_hour=24, da_algorithm="deterministic_OL"):
            with self.assertRaisesRegex(Exception, "0 to 23"):
                ifn.pre_cheks()

    def test_smrt_daily_rows(self):
        del_t = ifn.generate_dates(dt.datetime(2019, 1, 1),
                                   dt.datetime(2019, 1, 3, 23), 3600)
        with config(SMRT_daily_hour=18, da_algorithm="deterministic_OL"):
            self.assertEqual(ifn.smrt_daily_rows(del_t), [18, 42, 66])
        with config(SMRT_daily_hour=18, da_algorithm="PBS"):
            self.assertEqual(ifn.smrt_daily_rows(del_t), [])
        with config(SMRT_daily_hour=None, da_algorithm="deterministic_OL"):
            self.assertEqual(ifn.smrt_daily_rows(del_t), [])


class TestResampling(unittest.TestCase):
    def test_unbiased(self):
        """On average each particle is copied N * w times."""
        w = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
        np.random.seed(0)
        for name in ("residual_resample", "stratified_resample",
                     "systematic_resample", "bootstrapping"):
            resample = getattr(flt, name)
            copies = np.mean(
                [np.bincount(resample(w), minlength=len(w))
                 for _ in range(4000)],
                axis=0,
            )
            np.testing.assert_allclose(copies, len(w) * w, atol=0.06,
                                       err_msg=name)

    def test_negligible_weights(self):
        """Particles with a weight of almost 0 are never copied."""
        w = np.full(100, 1e-30)
        w[[20, 70]] = 0.6, 0.4
        np.random.seed(0)
        for name in ("residual_resample", "stratified_resample",
                     "systematic_resample", "bootstrapping"):
            copied = np.unique(getattr(flt, name)(w))
            np.testing.assert_array_equal(copied, [20, 70], err_msg=name)

    def test_same_weights(self):
        """Nothing to resample: every member goes on once."""
        for name in ("residual_resample", "stratified_resample",
                     "systematic_resample", "bootstrapping"):
            with config(resampling_algorithm=name):
                np.testing.assert_array_equal(
                    flt.resampled_indexes(np.full(30, 1 / 30)), np.arange(30)
                )


class TestScalars(unittest.TestCase):
    """
    NumPy >= 2.4 does not convert an array of one element to a scalar (a
    DeprecationWarning before, an error in these tests).
    """

    def setUp(self):
        catch = warnings.catch_warnings()
        catch.__enter__()
        self.addCleanup(catch.__exit__, None, None, None)
        warnings.simplefilter("error", DeprecationWarning)
        np.random.seed(0)

    def test_mcmc_with_emulator(self):
        parameters = np.random.randn(2, 20)
        with config(vars_to_perturbate=["Ta", "Prec"]):
            accepted, chain = flt.AI_mcmc(
                parameters, parameters[:1] + 1.0, np.array([[1.5]]),
                np.array([0.1]), chain_len=50, adaptive=True
            )
        self.assertEqual(chain.shape, (50, 2))
        self.assertTrue(np.isfinite(chain).all())
        self.assertTrue(0 < accepted <= 50)


class TestEmulator(unittest.TestCase):
    def test_training_with_one_iteration(self):
        """Each prediction goes with the parameters that gave it."""
        from types import SimpleNamespace

        import pandas as pd

        members = 6

        def run(factors):
            """Model: the snow depth is the factor of precipitation."""
            ens.state_membres = [pd.DataFrame({"snd": [x, x]})
                                 for x in factors]

        def noise(factors):
            return [{"Prec": np.full(2, x)} for x in factors]

        def iter_update(step, parameters, create, iteration):
            ens.noise_iter = noise(parameters[0])
            run(parameters[0])

        for iterations in (1, 2):
            trained = {}
            prior = np.linspace(0.6, 1.4, members)
            ens = SimpleNamespace(
                members=members, observations=np.array([np.nan, 1.2]),
                errors=np.full(2, 0.01), noise=noise(prior),
                iter_update=iter_update, update_iter_restarts=lambda: None,
                create_MCMC=lambda *_: None, train_parameters=[], train_pred=[]
            )
            run(prior)

            def store(parameters, predicted, _):
                ens.train_parameters.append(parameters)
                ens.train_pred.append(predicted)

            def chain(parameters, predicted, *_, **__):
                trained.update(x=parameters, y=predicted)
                raise StopIteration

            ens.store_train_data = store
            with config(vars_to_perturbate=["Prec"], var_to_assim=["snd"],
                        perturbation_strategy=["lognormal"],
                        da_algorithm="IES-MCMC_AI",
                        max_iterations=iterations), \
                    mock.patch.object(flt, "AI_mcmc", side_effect=chain), \
                    self.assertRaises(StopIteration):
                flt.implement_assimilation(ens, 0)
            self.assertEqual(trained["x"].shape[1], members * (iterations + 1))
            np.testing.assert_allclose(np.exp(trained["x"]), trained["y"])


class TestAMIS(unittest.TestCase):
    def test_many_observations(self):
        """
        AdaPBS weights (one iteration) against exp(-target + proposal),
        also with hundreds of observations in the window.
        """
        rng = np.random.default_rng(0)
        Ne, Np = 20, 2
        prim, pric = np.zeros(Np), np.eye(Np)
        propm, propc = np.full((Np, 1), 0.1), (0.8 * np.eye(Np))[:, :, None]
        props = rng.normal(size=(Np, Ne, 1))
        x = props[:, :, 0]
        for No, r in ((10, 0.04), (600, 0.04), (300, 4.0)):
            obs = rng.normal(size=No)
            noise = rng.normal(scale=0.3, size=(No, Ne, 1))
            pred = obs[:, None, None] + noise
            R = np.full(No, r)
            w, _ = flt.AMIS(obs, pred, R, prim, pric, propm, propc, props)
            target = 0.5 * np.sum(x**2, 0) + 0.5 * np.sum(
                (obs[:, None] - pred[:, :, 0]) ** 2 / r, 0
            )
            a = x - propm
            b = np.linalg.solve(propc[:, :, 0], a)
            proposal = -0.5 * np.sum(a * b, 0)
            logw = -target - proposal
            expected = np.exp(logw - logw.max())
            np.testing.assert_allclose(w, expected / expected.sum(),
                                       rtol=1e-9, err_msg=str(No))


class TestLinearProblem(unittest.TestCase):
    """
    Linear model with two normal parameters and three observations: the
    algorithms must give the mean and sd of the exact posterior.
    """

    n_steps, members = 12, 400

    def posterior(self, algorithm, variance, **values):
        """Mean and sd of the parameters: from MuSA, and the exact ones."""
        from types import SimpleNamespace

        import pandas as pd

        names = ["Ta", "SW"]
        n, members = self.n_steps, self.members
        mean = np.array([flt.cnt.mean_errors[v] for v in names], float)
        sd = np.array([flt.cnt.sd_errors[v] for v in names], float)
        model = np.array([np.ones(n), np.linspace(0.2, 1.2, n)]).T / sd
        seen = [3, 6, 9]
        observations = np.full(n, np.nan)
        observations[seen] = model[seen] @ (mean + [1.2, -0.8] * sd)

        def states(x):
            return [pd.DataFrame({"snd": model @ column}) for column in x.T]

        def noise(x):
            return [dict(zip(names, np.repeat(column[:, None], n, axis=1)))
                    for column in x.T]

        def iter_update(step=None, parameters=None, create=None,
                        iteration=None):
            if create:
                ens.state_membres = states(parameters)
                ens.noise_iter = noise(parameters)
            else:
                ens.noise_iter = ens.noise

        np.random.seed(0)
        prior = mean[:, None] + sd[:, None] * np.random.randn(2, members)
        ens = SimpleNamespace(
            members=members, observations=observations, lat_idx=0, lon_idx=0,
            errors=np.full(n, variance), wgth=np.ones(members) / members,
            state_membres=states(prior), noise=noise(prior), out_members=[],
            iter_update=iter_update, update_iter_restarts=lambda: None,
        )
        with config(vars_to_perturbate=names, var_to_assim=["snd"],
                    perturbation_strategy=["normal", "normal"],
                    da_algorithm=algorithm, max_iterations=4, **values), \
                contextlib.redirect_stdout(io.StringIO()):
            result = flt.implement_assimilation(ens, 0)
        estimated = [[np.ravel(result[v + "_noise_" + stat])[0]
                      for v in names] for stat in ("mean", "sd")]

        precision = np.diag(1 / sd**2) + model[seen].T @ model[seen] / variance
        cov = np.linalg.inv(precision)
        exact = cov @ (mean / sd**2
                       + model[seen].T @ observations[seen] / variance)
        return np.array(estimated), np.array([exact, np.sqrt(np.diag(cov))])

    def check(self, algorithm, variance, **values):
        estimated, exact = self.posterior(algorithm, variance, **values)
        np.testing.assert_allclose(  # in units of the exact sd
            (estimated - exact) / exact[1], 0, atol=0.25, err_msg=algorithm
        )

    def test_exact_solution(self):
        for algorithm in ("PF", "PBS", "ES", "EnKF", "IES", "IEnKF", "PIES",
                          "ProPBS", "AdaPBS"):
            self.check(algorithm, 0.5)

    def test_propbs_collapsed_prior(self):
        """The prior collapses: ProPBS needs several proposals."""
        self.check("ProPBS", 0.02)

    def test_resampling_without_weights(self):
        """A message with the algorithms that do not give weights."""
        for algorithm in ("PF", "PBS", "PIES", "ProPBS", "deterministic_OL",
                          "EnKF", "IEnKF", "ES", "IES", "AdaPBS", "IES-MCMC",
                          "IES-MCMC_AI"):
            for resampling in ("no_resampling", "systematic_resample"):
                out = io.StringIO()
                with config(da_algorithm=algorithm,
                            resampling_algorithm=resampling), \
                        contextlib.redirect_stdout(out):
                    ifn.pre_cheks()
                self.assertEqual(
                    "does nothing with " + algorithm in out.getvalue(),
                    resampling != "no_resampling" and algorithm not in (
                        "PF", "PBS", "PIES", "ProPBS", "deterministic_OL"),
                )

    def test_keep_with_repeated_members(self):
        """A message if the resampling can leave parameters without spread."""
        for algorithm, resampling, parameters, expected in (
            ("AdaPBS", "no_resampling", ["prior", "keep"], True),
            ("ProPBS", "bootstrapping", ["keep", "keep"], True),
            ("PIES", "bootstrapping", ["keep", "posterior"], True),
            ("AdaPBS", "no_resampling", ["prior", "posterior"], False),
            ("PIES", "no_resampling", ["keep", "keep"], False),
            ("PF", "bootstrapping", ["keep", "keep"], False),
        ):
            out = io.StringIO()
            with config(da_algorithm=algorithm, DAW_parameters=parameters,
                        resampling_algorithm=resampling), \
                    contextlib.redirect_stdout(out):
                ifn.pre_cheks()
            self.assertEqual("Singular matrix" in out.getvalue(), expected)

    def test_few_members(self):
        """2 parameters: their covariance needs more than 2 particles."""
        for algorithm, few in (("AdaPBS", 25), ("ProPBS", 2), ("PIES", 2)):
            with config(da_algorithm=algorithm, Neffthrs=0.1):
                with config(ensemble_members=few):
                    with self.assertRaisesRegex(Exception, "needs more"):
                        ifn.pre_cheks()
                with config(ensemble_members=few + 1):
                    ifn.pre_cheks()


class TestCheck(unittest.TestCase):
    """python main.py --check"""

    def summary(self, **values):
        import main

        out = io.StringIO()
        with config(**values), contextlib.redirect_stdout(out), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ifn.pre_cheks()
            main.check_run()
        lines = [x.strip().split(": ", 1) for x in out.getvalue().split("\n")]
        return dict(x for x in lines if len(x) == 2)

    def test_summary(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        files = dict(intermediate_path=folder, save_int_forcing=True,
                     spatial_propagation_storage_path=folder)
        runs = "runs of the model, whole period (at most)"
        windows = "assimilation windows (at most)"
        out = self.summary(implementation="point_scale", da_algorithm="PBS",
                           ensemble_members=10, **files)
        self.assertEqual((out["cells"], out[windows], out[runs]),
                         ("1", "2", "11"))
        out = self.summary(
            implementation="Spatial_propagation", da_algorithm="IES",
            ensemble_members=10, max_iterations=3, **files)
        self.assertEqual((out["cells"], out[windows], out[runs]),
                         ("9", "2", str(9 * 41)))
        self.assertIn("0 of 2, run pre_main_spatial.py", out["prior maps"])
        out = self.summary(implementation="distributed",
                           da_algorithm="deterministic_OL", **files)
        self.assertEqual(out[runs], "9")
        self.assertEqual(os.listdir(folder), [])  # nothing is written

    def test_wrong_values(self):
        for name in ("implementation", "parallelization", "da_algorithm",
                     "resampling_algorithm"):
            with self.assertRaisesRegex(Exception, name + " must be one of"):
                self.summary(**{name: "wrong"})
        with self.assertRaisesRegex(Exception, "Forcing files not found"):
            self.summary(nc_forcing_path="./DATA/wrong")
        with self.assertRaisesRegex(Exception, "17 dates in dates_obs and 18"):
            self.summary(dates_obs=sorted(helpers.cfg.dates_obs)[1:])
        with self.assertRaisesRegex(Exception, "is not an input of"):
            self.summary(vars_to_perturbate=["Ta", "wrong"])


class TestNextWindow(unittest.TestCase):
    """States and parameters from a DA window to the next one."""

    names = ["Ta", "Prec", "SW"]
    strategies = ["normal", "logitnormal_mult", "lognormal"]
    members, weighted = 500, 201

    def window(self, algorithm, origin, resampling="no_resampling",
               low=False, GSC_filename=None):
        """
        States and parameters (normal space) of the members in the window
        after one with the states 0, 1, 2..., the parameters x and weights
        (all of it in the members 100 and 200 if low).
        """
        import pandas as pd

        rng = np.random.default_rng(0)
        x = np.array([1.0, -1.0, 0.5])[:, None] + 0.2 * rng.normal(
            size=(3, self.members))
        weights = np.zeros(self.members)
        weights[[100, 200] if low else slice(0, self.weighted)] = 1.0
        weights /= weights.sum()
        forcing = pd.DataFrame({name: np.ones(4) for name in self.names})
        dumps = []

        def run_members(members):
            for _, dump in members:
                dumps.append(int(dump[0]))
                yield forcing, dump

        with config(da_algorithm=algorithm, ensemble_members=self.members,
                    vars_to_perturbate=self.names,
                    perturbation_strategy=self.strategies,
                    resampling_algorithm=resampling, DAW_parameters=origin):
            ens = SnowEnsemble(0, 0)
            ens.noise_iter = [
                {name: np.repeat(value, 3) for name, value in zip(
                    self.names, flt.transform_space(x, "from_normal")[:, m])}
                for m in range(self.members)
            ]
            ens.noise_mcmc = ens.noise_iter
            ens.out_members_iter = [np.full(1, m)
                                    for m in range(self.members)]
            ens.origin_dump = [np.zeros(1)]
            ens.wgth, ens.lowNeff = weights, low
            ens._run_members = run_members
            ens._run_model = lambda *_: (forcing, np.zeros(1))
            np.random.seed(0)
            ens.create(forcing, np.zeros(4), np.zeros(4), 1, GSC_filename)
            # the new window starts without weights
            np.testing.assert_allclose(ens.wgth, 1 / self.members)
            self.assertFalse(ens.lowNeff)
            new = flt.transform_space(flt.get_parameters(ens, 0), "to_normal")
        return np.array(dumps), new, x

    def check(self, x, mean, sd):
        self.assertAlmostEqual(x.mean(), mean, delta=0.15 * sd)
        self.assertAlmostEqual(x.std(), sd, delta=0.15 * sd)

    def test_origin_of_the_parameters(self):
        for algorithm in ("PF", "PIES", "IES", "IES-MCMC"):
            states, new, x = self.window(
                algorithm, ["keep", "prior", "posterior"])
            np.testing.assert_array_equal(states, np.arange(self.members))
            np.testing.assert_allclose(new[0], x[0])
            self.check(new[1], flt.cnt.mean_errors["Prec"],
                       flt.cnt.sd_errors["Prec"])
            # the posterior has the weights of the window
            posterior = x[2, :self.weighted]
            self.check(new[2], posterior.mean(), posterior.std())
            self.assertEqual(len(np.unique(new[2])), self.members)

    def test_resampling(self):
        """States and parameters together, then the new parameters."""
        for resampling in ("bootstrapping", "residual_resample",
                           "stratified_resample", "systematic_resample"):
            states, new, x = self.window(
                "PF", ["keep", "prior", "posterior"], resampling)
            self.assertLess(states.max(), self.weighted)
            np.testing.assert_allclose(new[0], x[0, states])
            self.assertEqual(len(np.unique(new[1:])), 2 * self.members)

    def test_collapse(self):
        """Low Neff: the posterior with a part of the sd of the prior."""
        states, new, x = self.window("PF", ["keep", "posterior", "posterior"],
                                     "systematic_resample", low=True)
        self.assertEqual(set(states), {100, 200})
        for i, name in ((1, "Prec"), (2, "SW")):
            self.check(new[i], x[i, [100, 200]].mean(),
                       flt.cnt.sd_errors[name] * flt.cnt.sdfrac)

    def test_one_member(self):
        """All the weight in one member, without low Neff: the same fix."""
        ensemble = SnowEnsemble(0, 0)
        ensemble.wgth = np.eye(5)[2]
        ensemble.out_members_iter = [np.zeros(1) for _ in range(5)]
        ensemble.noise_iter = [{"Ta": np.array([float(x)])} for x in range(5)]
        with config(da_algorithm="ProPBS", vars_to_perturbate=["Ta"],
                    perturbation_strategy=["normal"],
                    DAW_parameters=["posterior"]):
            _, prior = ensemble.next_window()
        self.assertEqual(
            prior["Ta"], (2, flt.cnt.sd_errors["Ta"] * flt.cnt.sdfrac))

    def test_prior_maps(self):
        """
        Spatial_propagation: "prior" is the map, "posterior" is the map with
        the mean and sd of the posterior of the cell.
        """
        import netCDF4 as nc

        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        z = np.random.default_rng(1).normal(size=(3, self.members))
        prior = np.array([[table[name] for name in self.names] for table in (
            flt.cnt.mean_errors, flt.cnt.sd_errors)], float)
        with config(vars_to_perturbate=self.names,
                    perturbation_strategy=self.strategies):
            maps = flt.transform_space(
                prior[0][:, None] + prior[1][:, None] * z, "from_normal")
        with nc.Dataset(os.path.join(folder, "1_GSC.nc"), "w") as f:
            for name, n in (("time", 1), ("lat", 1), ("lon", 1),
                            ("N", self.members)):
                f.createDimension(name, n)
            for name, values in zip(self.names, maps):
                f.createVariable(name, "f8", ("time", "lat", "lon", "N"))[
                    :] = values
        with config(implementation="Spatial_propagation",
                    spatial_propagation_storage_path=folder):
            _, new, x = self.window("IES", ["keep", "prior", "posterior"],
                                    GSC_filename="1_GSC.nc")
        np.testing.assert_allclose(new[0], x[0])
        np.testing.assert_allclose(
            new[1], prior[0, 1] + prior[1, 1] * z[1], rtol=1e-6)
        posterior = x[2, :self.weighted]
        np.testing.assert_allclose(
            new[2], posterior.mean() + posterior.std() * z[2], rtol=1e-6)

    def test_wrong_values(self):
        for values in (["prior"], ["prior", "constants"], [True, True]):
            with config(vars_to_perturbate=["Ta", "Prec"],
                        DAW_parameters=values):
                with self.assertRaisesRegex(Exception, "DAW_parameters"):
                    ifn.pre_cheks()


class TestPerturbations(unittest.TestCase):
    def messages(self, variables, strategies):
        with config(vars_to_perturbate=variables,
                    perturbation_strategy=strategies):
            return met.check_perturbation_strategies()

    def test_default(self):
        self.assertEqual(
            self.messages(["Ta", "Prec"],
                          ["logitnormal_adi", "logitnormal_mult"]), []
        )

    def test_strategies_of_constants(self):
        self.assertEqual(
            self.messages(
                ["Ta", "Prec", "SW", "LW", "RH", "Ua", "Ps"],
                ["normal", "logitnormal_mult", "lognormal", "normal",
                 "normal", "lognormal", "normal"],
            ),
            [],
        )

    def test_factor_around_zero(self):
        msg = self.messages(["SW"], ["logitnormal_mult"])
        self.assertEqual(len(msg), 1)
        self.assertIn("SW is multiplied by a factor", msg[0])

    def test_multiplied_temperature(self):
        msg = self.messages(["Ta"], ["lognormal"])
        self.assertIn("additive expected", msg[0])

    def test_random_numbers_untouched(self):
        np.random.seed(1)
        expected = np.random.rand()
        np.random.seed(1)
        self.messages(["Prec"], ["lognormal"])
        self.assertEqual(np.random.rand(), expected)


class TestMCMC(unittest.TestCase):
    def test_initial_state(self):
        """The chain starts from the restart files, as the ensemble."""
        from types import SimpleNamespace

        import pandas as pd

        n = 5
        for step, restart, dump in ((0, False, None), (0, True, "dump"),
                                    (1, False, "dump")):
            runs = []

            def run_model(forcing, dump):
                runs.append(dump)
                return pd.DataFrame({"snd": forcing["Prec"]}), None

            ensemble = SimpleNamespace(
                step=step, real_time_restart=restart, lat_idx=0, lon_idx=0,
                forcing=pd.DataFrame({"Prec": np.ones(n), "Ta": 270.0}),
                observations=np.array([np.nan, np.nan, 1.0, np.nan, np.nan]),
                errors=np.full(n, 0.1), out_members_iter=["dump"],
                train_parameters=[np.ones((2, 6))] * 2,
                train_pred=[np.ones((1, 6))] * 2, _run_model=run_model,
            )
            with config(vars_to_perturbate=["Ta", "Prec"],
                        var_to_assim=["snd"]), \
                    mock.patch.object(flt, "model"), \
                    contextlib.redirect_stdout(io.StringIO()):
                flt.mcmc(ensemble, np.ones((1, 1)), np.array([0.1]),
                         chain_len=3, adaptive=False, histcov=False)
            self.assertEqual(runs, [dump] * 3)

    def test_members_from_the_state_of_the_chain(self):
        """IES-MCMC runs the members from the initial state of the chain."""
        import modules.internal_class as ic

        for algorithm, expected in (("IES-MCMC", ["a", "a"]),
                                    ("IES-MCMC_AI", ["a", "b"])):
            with config(da_algorithm=algorithm, ensemble_members=2), \
                    mock.patch.object(ic, "model"), \
                    mock.patch.object(ic, "met") as met_tools:
                met_tools.perturb_parameters.return_value = ("forcing", {})
                ensemble = ic.SnowEnsemble(0, 0)
                ensemble.out_members_iter = ["a", "b"]
                dumps = []

                def run_members(members):
                    for _, dump in members:
                        dumps.append(dump)
                        yield {}, {}

                ensemble._run_members = run_members
                ensemble.create_MCMC(np.ones((2, 2)), step=1)
                self.assertEqual(dumps, expected)


class TestModels(unittest.TestCase):
    def test_import_model(self):
        for name, module in models.MODEL_MODULES.items():
            with config(numerical_model=name):
                self.assertEqual(models.import_model().__name__, module)

    def test_snowpack_soil_full_of_ice(self):
        """A soil layer without air stops SNOWPACK: leave a bit of air."""
        import modules.snowpack_tools as st

        dump = [
            "[HEADER]\n",
            "fields = timestamp Layer_Thick T Vol_Frac_I Vol_Frac_W"
            " Vol_Frac_V Vol_Frac_S Rho_S\n",
            "[DATA]\n",
            "2018-09-01T00:00:00 0.2 272.1 0.264513 0 0.144187 0.5913 2650\n",
            "2018-09-01T00:00:00 0.1 271.9 0.408700 0 0.000000 0.5913 2650\n",
            "2018-11-30T17:15:00 0.02 271.6 1.000000 0.0 0.000000 0.0 0.0\n",
        ]
        new = st.air_in_frozen_soil(dump)
        # only the soil layer without air changes, its volume is still 1
        self.assertEqual([a == b for a, b in zip(new, dump)],
                         [True, True, True, True, False, True])
        ice, water, air, soil = map(float, new[4].split()[3:7])
        self.assertGreater(air, 0)
        self.assertAlmostEqual(ice + water + air + soil, 1, 6)

    def test_unknown_model(self):
        with config(numerical_model="XYZ"):
            with self.assertRaisesRegex(Exception, "Model not implemented"):
                models.import_model()

    def test_snow17_timestep(self):
        """The compiled model follows dt (numba froze the first cfg.dt)."""
        import pandas as pd

        import modules.snow17_tools as s17

        n = 100
        forcing = {"year": 2019, "month": 1, "day": 1, "hours": 0,
                   "Ta": 278.15, "Prec": 0.0, "press": 8e4}
        forcing = pd.DataFrame(forcing, index=range(n))
        for name in s17.SNOW17_PARAMETERS:
            forcing[name] = getattr(flt.cnt, name)
        forcing["XLAT"] = 42.0
        melted = {}
        for dt_s in (3600, 10800):
            days = pd.date_range("2019-01-01", periods=n, freq=f"{dt_s}s")
            forcing["day"], forcing["hours"] = days.day, days.hour
            snowpack = np.array([0.0, 0.0, 0.0, 900.0, 0.0, 900.0, 0.3])
            with config(dt=dt_s):
                state, _ = s17.model_run(forcing, snowpack)
            melted[dt_s] = 900 - state["SWE"].iloc[-1]
        # n steps of 3 h melt about three times n steps of 1 h
        self.assertGreater(melted[3600], 1)
        self.assertGreater(melted[10800], 2.5 * melted[3600])

    def test_smrt_coupling(self):
        with config(numerical_model="snow17"):
            self.assertIsNone(models.import_smrt())

    @unittest.skipUnless(
        importlib.util.find_spec("smrt"), "needs SMRT (pip install -e .[smrt])"
    )
    def test_snow_layers_for_smrt(self):
        import modules.FSM2SMRT as fsmrt

        for dz in ([0.2], [0.1, 0.2, 0.4], [0.05, 0.1, 0.2, 0.4, 0.8]):
            with config(Dzsnow=dz):
                cols = fsmrt.layer_columns()
            n = len(dz)
            self.assertEqual(len(cols), 5 * n + 2 * fsmrt.N_SOIL)
            self.assertEqual(cols[0], "Rgrn1")
            self.assertEqual(cols[-1], "Sliq{}".format(n))

    @unittest.skipUnless(
        importlib.util.find_spec("smrt"), "needs SMRT (pip install -e .[smrt])"
    )
    def test_soil_for_smrt(self):
        import modules.smrt_utils as su

        # liquid soil water: values written by FSM2 (sthu of THERMAL.F90)
        for Tsoil, liquid in ((280.0, 0.20435), (272.5002, 0.17357),
                              (268.6917, 0.13485), (266.7117, 0.12851)):
            self.assertAlmostEqual(
                su.liquid_soil_water(Tsoil, 0.20435, sand=0.6, clay=0.3),
                liquid, 4
            )

        # moisture of SMRT_soil. None: liquid part of the water of the model.
        # A number replaces it, at any temperature
        for moisture, celsius, used in (
            (None, 0.0, 0.2), (None, -0.5, 0.180), (None, -1.0, 0.164),
            (None, -2.0, 0.150), (None, -5.0, 0.133), (None, -10.0, 0.121),
            (0.3, -5.0, 0.3), (0.3, 5.0, 0.3), (0.0, 5.0, su.MIN_MOISTURE),
        ):
            with config(SMRT_soil={"moisture": moisture}):
                soil = su.make_substrate(
                    su.sensor_list.passive(10.65e9, 55),
                    temperature=273.15 + celsius, water=0.2, sand=0.6,
                    clay=0.3
                )
            self.assertAlmostEqual(soil.moisture, used, 3)
            self.assertEqual((soil.sand, soil.clay), (0.6, 0.3))
            self.assertTrue(np.isfinite(soil.permittivity(10.65e9)))


@unittest.skipUnless(
    importlib.util.find_spec("smrt"), "needs SMRT (pip install -e .[smrt])"
)
class TestSnowpackSMRT(unittest.TestCase):
    """k of each layer and limit of the grains (SNOWPACK2SMRT)."""

    # layers from bottom to top, as in SNOWPACK: depth hoar, rounded grains
    # and new snow. The last one is empty (NaN): fewer layers in this timestep
    LAYERS = {
        "Dsnw": [0.1, 0.4, 0.6, np.nan],  # height of the top (m)
        "rhosnw": [300.0, 350.0, 150.0, np.nan],
        "Tsnow": [270.0, 266.0, 262.0, np.nan],
        "lWE": [0.0, 0.0, 0.0, np.nan],
        "Rgrnm": [8e-4, 2e-4, 1e-4, np.nan],  # m
        "gsz": [2.5, 0.6, 0.4, np.nan],  # mm
        "sph": [0.1, 0.9, 0.5, np.nan],
    }

    def run_smrt(self, forcing, **values):
        """Layers given to SMRT and the state with its results"""
        import pandas as pd

        import modules.SNOWPACK2SMRT as snp

        state = {"snd": [0.6], "SWE": [165.0], "Tsoil1": [272.0],
                 "Wsoil1": [0.2]}
        for name, layers in self.LAYERS.items():
            for i, value in enumerate(layers):
                state["{}_layer{}".format(name, i + 1)] = [value]
        with config(SMRT_sensor_list="passive(36.5e9, 55)", **values):
            with mock.patch.object(
                snp, "make_snowpack", wraps=snp.make_snowpack
            ) as snowpack:
                out = snp.run_SMRT(
                    [0], pd.DataFrame(state), pd.DataFrame(forcing)
                )
        return snowpack.call_args.kwargs, out

    def test_k_profile(self):
        from modules.SNOWPACK2SMRT import k_profile

        gsz = np.array([0.5, 1.5, 2.0, 2.5])
        sph = np.array([0.8, 0.2, 0.1, 0.9])
        k = k_profile(gsz, sph)
        np.testing.assert_allclose(k, [0.630, 0.934, 1.202, 0.630], atol=1e-3)
        np.testing.assert_allclose(k_profile(gsz, sph, 0.8), 0.8 * k)

    def test_limit_grains(self):
        import constants as cnt
        from modules.SNOWPACK2SMRT import limit_grains

        radius = np.array([8e-4, 8e-4, 1e-4])  # angular, rounded, small
        sph = np.array([0.0, 0.9, 0.0])
        np.testing.assert_array_equal(limit_grains(radius, sph), radius)
        with mock.patch.object(cnt, "ssa_min_hoar", 11):
            limited = limit_grains(radius, sph)
        np.testing.assert_allclose(
            limited, [3 / (917 * 11), 8e-4, 1e-4], rtol=1e-3
        )

    def test_order_of_the_layers(self):
        """SMRT gets all the variables from top to bottom."""
        import constants as cnt

        rho = np.array([150.0, 350.0, 300.0])
        radius = np.array([1e-4, 2e-4, 8e-4])
        limited = np.array([1e-4, 2e-4, 3 / (917 * 11)])
        k_hoar = np.array([0.63, 0.63, 1.244])
        for k_layers, ssa, k, grains in (
            (False, None, 0.5, radius), (False, 11, 0.5, limited),
            (True, None, 0.8 * k_hoar, radius),
            (True, 11, 0.8 * k_hoar, limited),
        ):
            forcing = {"k_factor": [0.8]} if k_layers else {"k": [0.5]}
            with mock.patch.object(cnt, "ssa_min_hoar", ssa):
                layers, out = self.run_smrt(forcing, SMRT_k_layers=k_layers)
            np.testing.assert_allclose(layers["thickness"], [0.2, 0.3, 0.1])
            np.testing.assert_allclose(layers["density"], rho)
            np.testing.assert_allclose(
                layers["temperature"], [262.0, 266.0, 270.0]
            )
            np.testing.assert_allclose(
                layers["corr_length"],
                k * 4 / 3 * (1 - rho / 917) * grains, rtol=5e-3
            )
            # no layer columns in the final state
            self.assertEqual(
                list(out), ["snd", "SWE", "36V_i55", "36H_i55"]
            )
            self.assertTrue(np.isfinite(out.to_numpy()).all())

    def test_checks(self):
        k, factor = ["Ta", "k"], ["Ta", "k_factor"]
        for model, k_layers, variables, error in (
            ("SNOWPACK", True, k, "use k_factor instead"),
            ("SNOWPACK", False, factor, "needs SMRT_k_layers"),
            ("FSM2", False, factor, "needs SMRT_k_layers"),
            ("FSM2mem", True, k, "only available with SNOWPACK"),
        ):
            with config(numerical_model=model, run_smrt=True,
                        SMRT_k_layers=k_layers,
                        vars_to_perturbate=variables):
                with self.assertRaisesRegex(Exception, error):
                    ifn.pre_cheks()
        for k_layers, variables in ((True, factor), (False, k)):
            with config(numerical_model="SNOWPACK", run_smrt=True,
                        SMRT_k_layers=k_layers,
                        vars_to_perturbate=variables):
                ifn.pre_cheks()

    def test_perturbed_parameter(self):
        """k_factor from constants.py or the forcing files, and perturbed."""
        import constants as cnt
        import modules.snowpack_tools as snp

        folder = tempfile.mkdtemp()
        values = {"SW": 100, "LW": 300, "PRECC": 0, "TEMP": 270, "RH": 80,
                  "UA": 2, "PRESS": 80000, "kf": 0.9}
        with nc.Dataset(os.path.join(folder, "forcing.nc"), "w") as ds:
            ds.createDimension("time", 24)
            ds.createDimension("northing", 1)
            ds.createDimension("easting", 1)
            for name, value in values.items():
                ds.createVariable(
                    name, "f4", ("time", "northing", "easting")
                )[:] = value
        try:
            with config(nc_forcing_path=folder, intermediate_path=folder,
                        date_ini="2019-01-01 00:00",
                        date_end="2019-01-01 23:00",
                        numerical_model="SNOWPACK", run_smrt=True,
                        save_int_forcing=False, restart_forcing=False,
                        vars_to_perturbate=["k_factor"],
                        perturbation_strategy=["logitnormal_mult"]):
                with config(SMRT_k_layers=False):
                    self.assertEqual(snp.forcing_table(0, 0)["k"][0], cnt.k)
                with config(SMRT_k_layers=True, param_var_names={}):
                    forcing = snp.forcing_table(0, 0)
                    self.assertNotIn("k", forcing)
                    self.assertEqual(forcing["k_factor"][0], cnt.k_factor)
                with config(SMRT_k_layers=True,
                            param_var_names={"k_factor_var_name": "kf"}):
                    forcing = snp.forcing_table(0, 0)
                    np.testing.assert_allclose(forcing["k_factor"], 0.9)
                    self.assertEqual(met.check_perturbation_strategies(), [])
                    member, noise = met.perturb_parameters(forcing)
                np.testing.assert_allclose(
                    member["k_factor"], 0.9 * noise["k_factor"], rtol=1e-6
                )
                self.assertTrue(0.5 < noise["k_factor"][0] < 1.5)
        finally:
            shutil.rmtree(folder)


class TestPool(unittest.TestCase):
    """Parallel runs of cells (internal_fns.safe_pool / pool_wrap)."""

    def run_pool(self, func, lats, **values):
        with config(MPI=False, parallelization="multiprocessing",
                    cells_per_process=2, **values):
            return ifn.safe_pool(
                func, [lats, [3] * len(lats)], 2, in_mem=False
            )

    def test_results_in_order(self):
        with config(MPI=False, parallelization="multiprocessing"):
            out = ifn.pool_wrap(
                helpers.cell_product, [(i, 3) for i in range(7)], 2
            )
        self.assertEqual(out, [3 * i for i in range(7)])

    def test_worker_dies(self):
        t0 = time.time()
        with self.assertRaisesRegex(Exception, "worker process .* died"):
            self.run_pool(helpers.cell_dies, [0, 1, 2], timeout=None)
        self.assertLess(time.time() - t0, 60)  # no hang

    def test_error_says_the_cell(self):
        with self.assertRaises(ValueError) as error:
            self.run_pool(helpers.cell_fails, [0, 1, 2, 3], timeout=None)
        notes = getattr(error.exception, "__notes__", [])
        self.assertIn("MuSA cell: lat_idx = 2, lon_idx = 3", notes)

    @unittest.skipUnless(os.name == "posix", "signals")
    def test_main_process_killed(self):
        """The processes of the cells do not outlive main.py."""
        import subprocess
        import sys

        folder = tempfile.mkdtemp()
        code = ("import tests.helpers as h, modules.internal_fns as ifn;"
                "ifn.pool_wrap(h.cell_writes_pid, [({!r}, 0)] * 2, 2)")
        main = subprocess.Popen([sys.executable, "-c", code.format(folder)],
                                cwd=helpers.REPO)
        try:
            limit = time.time() + 60
            while len(os.listdir(folder)) < 2 and time.time() < limit:
                time.sleep(0.2)
            workers = [int(pid) for pid in os.listdir(folder)]
            self.assertEqual(len(workers), 2)
            main.kill()
            main.wait()
            time.sleep(3)
            alive = []
            for pid in workers:
                try:
                    os.kill(pid, 9)
                    alive.append(pid)
                except ProcessLookupError:
                    pass
            self.assertEqual(alive, [])
        finally:
            main.kill()
            shutil.rmtree(folder)

    def test_timeout(self):
        with self.assertRaisesRegex(Exception, "did not finish in timeout"):
            self.run_pool(helpers.cell_sleeps, [0, 5], timeout=1)


class TestForcingTable(unittest.TestCase):
    def test_types(self):
        """Neither float16 nor small integers in the forcing variables."""
        import pandas as pd

        table = pd.DataFrame({"year": 2019, "Prec": np.zeros(5),
                              "Ta": 273.5, "DMF": 0.125}, index=range(5))
        new = ifn.downcast_forcing(table)
        self.assertEqual(new["year"].dtype, np.uint16)
        for name in ("Prec", "Ta", "DMF"):
            self.assertEqual(new[name].dtype, np.float32, name)

    def test_dt_below_1h(self):
        """The hours keep the minutes: SNOWPACK gets one time per step."""
        import modules.snowpack_tools as st

        period = "2019-02-28 23:00", "2019-03-01 00:50"
        with config(dt=600, date_ini=period[0], date_end=period[1]):
            expected = [f"{d:%Y-%m-%dT%H:%M}" for d in dates(*period)]
            with mock.patch.object(ifn, "cache_forcing_arrays"):
                table = ifn.read_forcing(0, 0, {}, {})
        table = ifn.downcast_forcing(table)
        for name in ("PSUM_PH", "SW", "LW", "Prec", "Ta", "RH", "Ua", "Ps"):
            table[name] = 1.0
        with tempfile.TemporaryDirectory() as folder:
            smet = os.path.join(folder, "cell.smet")
            st.write_smet(table, smet)
            with open(smet) as f:
                rows = f.read().split("[DATA]\n")[1].splitlines()
        self.assertEqual([row.split()[0] for row in rows], expected)


class TestForcingCopies(unittest.TestCase):
    """Spatial_propagation reuses the forcing read in the first window."""

    def test_copies_of_this_run(self):
        import os
        import tempfile

        import pandas as pd

        folder = tempfile.mkdtemp()
        cell = os.path.join(folder, "1_1.pkl")
        stale = pd.DataFrame({"Ta": [1.0]})
        stale.attrs["musa_source"] = ifn._forcing_source()
        ifn.io_write(cell, stale)  # left by a previous run, same forcing
        new = pd.DataFrame({"Ta": [2.0]})
        os.environ["MUSA_RUN_ID"] = "test"
        try:
            with config(implementation="Spatial_propagation",
                        save_int_forcing=False, restart_forcing=False,
                        intermediate_path=folder):
                self.assertIsNone(ifn.read_intermediate_forcing(cell, 1))
                ifn.write_intermediate_forcing(cell, new)
                self.assertIsNone(ifn.read_intermediate_forcing(cell, 0))
                self.assertEqual(
                    ifn.read_intermediate_forcing(cell, 1)["Ta"][0], 2.0
                )
                with config(restart_forcing=True):
                    self.assertEqual(
                        ifn.read_intermediate_forcing(cell, 1)["Ta"][0], 1.0
                    )
                # a file of another period is not reused
                with config(restart_forcing=True,
                            date_ini="2000-01-01 00:00"):
                    with self.assertWarns(UserWarning):
                        self.assertEqual(
                            ifn.read_intermediate_forcing(cell, 1)["Ta"][0],
                            2.0,
                        )
                ifn.remove_run_forcing()
                self.assertFalse(
                    os.path.exists(os.path.join(folder, "run_test"))
                )
        finally:
            del os.environ["MUSA_RUN_ID"]

    def test_restart_forcing_options(self):
        """restart_forcing does not reuse a forcing read for other options."""
        import pandas as pd

        folder = tempfile.mkdtemp()
        cell = os.path.join(folder, "1_1.pkl")
        try:
            with config(save_int_forcing=True, restart_forcing=True,
                        implementation="point_scale", SOIL_T0=285.0,
                        run_smrt=False):
                ifn.write_intermediate_forcing(
                    cell, pd.DataFrame({"Ta": [1.0], "Tsoil0": [285.0]})
                )
                self.assertEqual(
                    ifn.read_intermediate_forcing(cell, 0)["Ta"][0], 1.0
                )
                for changed in ({"SOIL_T0": 270.0}, {"run_smrt": True},
                                {"SMRT_k_layers": True}):
                    with config(**changed):
                        with self.assertWarns(UserWarning):
                            self.assertIsNone(
                                ifn.read_intermediate_forcing(cell, 0)
                            )
                with mock.patch.object(flt.cnt, "DMF", 9.0), \
                        self.assertWarns(UserWarning):
                    self.assertIsNone(ifn.read_intermediate_forcing(cell, 0))
                # the perturbations do not change the forcing
                with mock.patch.object(flt.cnt, "sd_errors", {}):
                    self.assertIsNotNone(
                        ifn.read_intermediate_forcing(cell, 0)
                    )
                # written by MuSA 2.5.0 (without the version)
                old = pd.DataFrame({"Ta": [-9999.0]})
                old.attrs["musa_source"] = ifn._forcing_source()[1:6]
                ifn.io_write(cell, old)
                with self.assertWarns(UserWarning):
                    self.assertIsNone(ifn.read_intermediate_forcing(cell, 0))
        finally:
            shutil.rmtree(folder)


class TestERA5(unittest.TestCase):
    """helpers/ERA5_to_MuSA with a file as those of the CDS (no download)."""

    # one hour, with values out of limits (numerical noise of ERA5-Land)
    values = {"t2m": 271.0, "d2m": 272.0, "ssrd": -36.0, "strd": 3.6e5,
              "tp": -1e-8, "u10": 3.0, "v10": 4.0, "sp": 9e4}

    def setUp(self):
        spec = importlib.util.spec_from_file_location("era5", os.path.join(
            helpers.REPO, "helpers", "ERA5_to_MuSA", "myfuns.py"))
        self.era5 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.era5)

    def retrieve(self, dataset, request, target):
        self.request = request
        folder = os.path.dirname(target)
        with zipfile.ZipFile(target, "w") as files:
            for names in (("t2m", "d2m", "sp", "tp"),
                          ("u10", "v10", "ssrd", "strd")):
                path = os.path.join(folder, names[0] + ".nc")
                with nc.Dataset(path, "w") as ds:
                    ds.createDimension("valid_time", 48)
                    time = ds.createVariable("valid_time", "i8", "valid_time")
                    time.units = "hours since 2015-06-10"
                    time[:] = np.arange(48)
                    for name in names:
                        ds.createVariable(name, "f4", "valid_time")[
                            :] = self.values[name]
                files.write(path, names[0] + ".nc")

    def test_download(self):
        df = self.era5.fromCDS_to_df(self, 100.2, 64.3,
                                     "2015-06-10", "2015-06-12")
        # f_date is exclusive
        self.assertEqual(self.request["date"], ["2015-06-10/2015-06-11"])
        self.assertEqual(len(df), 48)
        new = self.era5.format_forz(df)
        for name, value in (("SW_flux", 0), ("LW_flux", 100), ("PRECC", 0),
                            ("RH", 100), ("Wind", 5), ("2m_temperature", 271),
                            ("surface_pressure", 9e4)):
            np.testing.assert_allclose(new[name], value, err_msg=name)

    def test_points(self):
        """Several points: (time, lat, lon), the order that MuSA reads."""
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "forcing.nc")
        lon, lat = [100.2, 100.4], [64.3, 64.5]
        days = "2015-06-10", "2015-06-12"
        try:
            self.era5.init_netcdf(path, lon, lat, *days)
            for n, temp in enumerate((271, 280)):
                with mock.patch.dict(self.values, t2m=temp):
                    df = self.era5.fromCDS_to_df(self, lon[n], lat[n], *days)
                self.era5.store_era_nc(path, self.era5.format_forz(df), n)
            with nc.Dataset(path) as ds:
                for name in ("SW", "LW", "PRECC", "PRESS", "RH", "TEMP", "UA"):
                    self.assertEqual(ds.variables[name].dimensions,
                                     ("time", "lat", "lon"))
                    self.assertEqual(ds.variables[name].shape, (48, 1, 2))
                np.testing.assert_allclose(
                    ds.variables["TEMP"][:], [[[271, 280]]] * 48)
        finally:
            shutil.rmtree(folder)

    def test_hours_without_data(self):
        with self.assertRaisesRegex(Exception, "not have all the hours"):
            self.era5.fromCDS_to_df(self, 100.2, 64.3,
                                    "2015-06-10", "2015-06-13")


class TestResults(unittest.TestCase):
    def test_tables(self):
        del_t = dates("2019-01-01 00:00", "2019-01-02 00:00")
        da = res.init_result(del_t, DA=True)
        self.assertEqual(list(da.columns), ["Date"])
        stats = res.init_result(del_t)
        self.assertEqual(sorted(stats), ["mean", "std"])
        self.assertEqual(
            list(stats["mean"].columns),
            ["Date"] + list(res.model.model_columns),
        )
        with config(write_stat_full=True):
            self.assertEqual(len(res.init_result(del_t)), 7)

    def test_store_da_one_variable(self):
        """One var_to_assim with more obs_error_var_names than needed."""
        del_t = dates("2019-01-01 00:00", "2019-01-02 00:00")
        n = len(del_t)
        da = res.init_result(del_t, DA=True)
        step_results = {}
        for var in helpers.cfg.vars_to_perturbate:
            step_results[var + "_noise_mean"] = 0.0
            step_results[var + "_noise_sd"] = 1.0
        with config(var_to_assim=["snd"],
                    obs_error_var_names=["sdError", "sdError_SWE"]):
            res.storeDA(da, step_results, np.ones(n), np.full(n, 0.04),
                        {"Assimilation_steps": [0, n]}, 0)
        self.assertTrue((da["sdError"] == 0.04).all())

    def test_spatial_parameters(self):
        """
        Spatial_propagation: mean and sd of the perturbation parameters in
        normal space, for all the members and strategies.
        """
        import types

        import pandas as pd

        import constants as cnt

        rng = np.random.default_rng(0)
        strategies = {"Ta": "normal", "SW": "lognormal",
                      "Prec": "logitnormal_mult"}
        folder = tempfile.mkdtemp()
        try:
            with config(implementation="Spatial_propagation",
                        da_algorithm="IES", filter_DAW=None, max_iterations=1,
                        output_path=folder, spatial_in_mem=False,
                        write_stat_daily=True,
                        vars_to_perturbate=list(strategies),
                        perturbation_strategy=list(strategies.values())):
                starts = list(spM.domain_steps())
                n_steps = 17520  # of the whole simulation
                ends = starts[1:] + [n_steps]
                whole = pd.DataFrame(0.0, index=range(n_steps),
                                     columns=res.model.model_columns)
                normal = rng.normal(size=(len(starts), 6, 3))
                for step, n in enumerate(np.subtract(ends, starts)):
                    noise = []
                    for ta, sw, prec in normal[step]:
                        factors = {"Ta": ta, "SW": np.exp(sw),
                                   "Prec": met.gexpit(
                                       prec, cnt.lower_bounds["Prec"],
                                       cnt.upper_bounds["Prec"])}
                        noise.append({
                            var: np.repeat(x, n) for var, x in factors.items()
                        })
                    ensemble = types.SimpleNamespace(
                        noise_iter=noise, wgth=np.ones(6) / 6,
                        state_membres=[whole[:n]] * 6, origin_state=whole,
                        observations=np.zeros(n), errors=np.zeros(n),
                    )
                    ifn.io_write(os.path.join(
                        folder, "{}_0it_ensbl_0_0_obs_1.pkl.blp".format(step)
                    ), ensemble)
                spM.collect_results(0, 0)
                da = ifn.io_read(os.path.join(folder, "cell_0_0.pkl.blp"))
            self.assertEqual(len(da["mean_Post"]), n_steps // 24)
            da = da["DA_Results"].iloc[starts]
            for i, var in enumerate(strategies):
                np.testing.assert_allclose(
                    da[var + "_noise_mean"], normal[:, :, i].mean(axis=1),
                    rtol=1e-5, err_msg=var
                )
                np.testing.assert_allclose(
                    da[var + "_noise_sd"], normal[:, :, i].std(axis=1),
                    rtol=1e-5, err_msg=var
                )
        finally:
            shutil.rmtree(folder)


class TestSnowpackSubdomains(unittest.TestCase):
    def test_swe(self):
        """SWE of the snow layers in parts of the same thickness."""
        with config(numerical_model="SNOWPACK"):
            import modules.snowpack_tools as sp

        nan = np.nan
        top = np.array([[1.0, 3.0, 4.0], [2.0, nan, nan], [nan, nan, nan]])
        swe = np.array([[100.0, 600.0, 200.0], [500.0, nan, nan], [nan] * 3])
        np.testing.assert_allclose(
            sp.profile_to_subdomains(top, swe, 2),
            [[400, 500], [250, 250], [0, 0]],
        )
        # no snow layer in the whole run
        np.testing.assert_array_equal(
            sp.profile_to_subdomains(top[:, :0], swe[:, :0], 2), np.zeros((3, 2))
        )


if __name__ == "__main__":
    unittest.main()
