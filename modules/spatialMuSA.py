#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This module allows MuSA to propagate information between cells.

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import os
import time
import glob
import shutil
import numpy as np
import pandas as pd
import netCDF4 as nc
import datetime as dt
from copy import deepcopy
from scipy.spatial import distance, cKDTree
from scipy.sparse import lil_matrix, csc_array, issparse, eye
try:
    import sksparse.cholmod

    _CHOLMOD_ERRORS = (sksparse.cholmod.CholmodNotPositiveDefiniteError,)
except ImportError:
    # scikit-sparse is only required for sparse covariance matrices.
    # Keeping it optional lets point and distributed runs work on platforms
    # where SuiteSparse/scikit-sparse is not installed.
    sksparse = None
    _CHOLMOD_ERRORS = ()
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.ndimage import rotate
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# from sklearn.manifold import MDS
import statsmodels.stats.correlation_tools as ct
import modules.internal_fns as ifn
import modules.met_tools as met
import config as cfg
import constants as cnt
import modules.filters as flt
from modules.mds import landmark_MDS
from modules.internal_class import SnowEnsemble

from modules.models import import_model

model = import_model()
import modules.results as res
from statsmodels.stats.weightstats import DescrStatsW
from fnmatch import fnmatchcase
from modules.threading_utils import threadpool_limits_safe


def _remove_quietly(path, attempts=5, delay=0.2):
    """Remove a file, retrying transient Windows sharing violations."""
    for _ in range(attempts):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(delay)


def GC(d, c):

    # d = np.abs(d, out=d) # necesary with negative distances
    # Pre-allocation
    rho = np.zeros(d.shape)  # dtype='float32')

    # Booleans selecting the three (two) categories of points.

    # Correlation for nearby points
    sel_points = d[d < c]
    if len(sel_points != 0):

        sel_points = sel_points / c
        rho[d < c] = (
            (-1 / 4) * (sel_points) ** 5
            + (1 / 2) * (sel_points) ** 4
            + (5 / 8) * (sel_points) ** 3
            - (5 / 3) * (sel_points) ** 2
            + 1
        )

    # Correlation for mid-range points
    sel_points = d[np.logical_and(d >= c, d <= 2 * c)]
    if len(sel_points != 0):

        sel_points = sel_points / c

        rho[np.logical_and(d >= c, d <= 2 * c)] = (
            (1 / 12) * (sel_points) ** 5
            - (1 / 2) * (sel_points) ** 4
            + (5 / 8) * (sel_points) ** 3
            + (5 / 3) * (sel_points) ** 2
            - 5 * (sel_points)
            + 4
            - (2 / 3) * (1 / sel_points)
        )

    # Correlation for far points (not necesary to run)
    # rho[d > 2*c] = 0

    # save memory
    # rho[rho < 0.01] = 0
    # sparse matrix
    # rho = spr.csc_matrix(rho)

    return rho


def fill_nan_arr(array):

    X = np.arange(0, array.shape[1])
    Y = np.arange(0, array.shape[0])

    x_grid, y_grid = np.meshgrid(X, Y)
    mask = ~np.isnan(array)
    x = x_grid[mask].reshape(-1)
    y = y_grid[mask].reshape(-1)

    points = np.array([x, y]).T
    values = array[mask].reshape(-1)

    interp_grid = griddata(points, values, (x_grid, y_grid), method="nearest")

    return interp_grid


def regrid(data, out_x, out_y):
    m = max(data.shape[0], data.shape[1])
    y = np.linspace(0, 1.0 / m, data.shape[0])
    x = np.linspace(0, 1.0 / m, data.shape[1])
    interpolating_function = RegularGridInterpolator(
        (y, x), data.astype("float64")
    )

    yv, xv = np.meshgrid(
        np.linspace(0, 1.0 / m, out_y), np.linspace(0, 1.0 / m, out_x)
    )

    return interpolating_function((xv, yv))


def Sx(dem_arr):
    Sx_dmax = cfg.Sx_dmax
    DEM_res = cfg.DEM_res
    dmax_grid = int(Sx_dmax / DEM_res)

    rotated_arr = rotate(dem_arr, angle=cfg.Sx_angle - 90, cval=np.nan)
    wind_field = rotated_arr.copy()
    wind_field[:] = np.nan
    for (x, y), Z in np.ndenumerate(rotated_arr):

        zwalk = rotated_arr[x, y + 1 : y + dmax_grid]
        if len(zwalk) == 0:
            continue
        distance = (np.arange(y + 1, y + len(zwalk) + 1) - y) * DEM_res
        upward_angle = (zwalk - Z) / distance
        winstral = np.max(np.tan(upward_angle))

        wind_field[x, y] = winstral

    wind_field[np.isnan(wind_field)] = -1

    Sx = rotate(wind_field, angle=-(cfg.Sx_angle - 90), mode="nearest")

    ids = np.where(Sx > 0)
    Sx = Sx[ids[0].min() : ids[0].max(), ids[1].min() : ids[1].max()]
    Sx = regrid(Sx, dem_arr.shape[0], dem_arr.shape[1])

    return Sx


def get_topo_arr():

    dem = cfg.dem_path
    topographic_features = cfg.topographic_features
    nc_dem_varname = cfg.nc_dem_varname

    dem = nc.Dataset(dem)

    dem_arr = dem.variables[nc_dem_varname][:]
    dem_arr = dem_arr.filled(np.nan)  # from numpy.ma to numpy
    dem_arr = fill_nan_arr(dem_arr)

    # Grid spacing
    dels = 1

    x = np.arange(0, dem_arr.shape[1], dels, dtype="float32")
    y = np.arange(0, dem_arr.shape[0], dels, dtype="float32")
    X = np.tile(x, (len(y), 1)) * cfg.DEM_res
    Y = np.tile(y, (len(x), 1)).T * cfg.DEM_res

    # Slope (gradient per metre, not per cell)
    px, py = np.gradient(dem_arr, cfg.DEM_res)
    slope = np.sqrt(px**2 + py**2)
    slope = np.degrees(np.arctan(slope))

    # aspect
    aspect = 57.29578 * np.arctan2(py, -px)

    # Diurnal Anisotropic Heat
    amax = 202.500
    DAH = np.cos((amax - aspect) * np.pi / 180) * np.arctan(
        slope * np.pi / 180
    )

    # TPI (vectorized sliding window)
    side = int(cfg.TPI_size // cfg.DEM_res)
    if side % 2:
        pass
    else:
        side = side + 1

    shape = (side, side)

    try:
        v = np.lib.stride_tricks.sliding_window_view(dem_arr, shape)
        v = np.mean(v, (2, 3))

        v = np.pad(
            v,
            (
                (dem_arr.shape[0] - v.shape[0]) // 2,
                (dem_arr.shape[1] - v.shape[1]) // 2,
            ),
            "constant",
            constant_values=np.nan,
        )
        TPI = dem_arr - v
        TPI = fill_nan_arr(TPI)
    except Exception:
        print("Unable to calculate TPI, assuming flat terrain")
        TPI = np.zeros_like(dem_arr)

    # winstral wind parameter

    try:
        winstral_sx = Sx(dem_arr)
    except Exception:
        print("Unable to calculate Sx parameter, assuming flat terrain")
        winstral_sx = np.zeros_like(dem_arr)

    topo_dic = {
        "Ys": Y,
        "Xs": X,
        "Zs": dem_arr - np.min(dem_arr),
        "slope": slope,
        "DAH": DAH,
        "TPI": TPI,
        "Sx": winstral_sx,
    }

    # remove useless features
    for topo_it, v in list(topographic_features.items()):
        if not v:
            del topo_dic[topo_it]

    return topo_dic


def calculate_coords():

    mask = cfg.nc_maks_path

    if cfg.topo_dict_external:
        topo_dic = ifn.io_read(cfg.topo_dict_external)
    else:
        topo_dic = get_topo_arr()

    topo_dic = {k: v.flatten() for k, v in topo_dic.items()}
    coords = np.array(list(topo_dic.values())).T

    if mask:  # remove cells out of mask
        mask = nc.Dataset(mask)
        mask_value = mask.variables["mask"][:].flatten()
        mask.close()
        coords = coords[mask_value == 1, :]

    if cfg.dimension_reduction in ["PCA", "LMDS"] and (
        cfg.dim_num > coords.shape[1]
    ):
        raise Exception(
            "dim_num = {dim} but only {n} topographic dimensions are used "
            "(topographic_features): the dimension reduction needs "
            "dim_num <= {n}".format(dim=cfg.dim_num, n=coords.shape[1])
        )

    if cfg.dimension_reduction == "PCA":

        x_scaled = StandardScaler().fit_transform(coords)
        pca = PCA(n_components=cfg.dim_num)
        coords = pca.fit_transform(x_scaled)

    elif cfg.dimension_reduction == "LMDS":
        lands = np.random.choice(
            range(0, coords.shape[0], 1),
            int(coords.shape[0] * 0.1),
            replace=False,
        )
        # n landmarks span at most n - 1 dimensions
        if len(lands) <= cfg.dim_num:
            raise Exception(
                "LMDS takes 10% of the cells as landmarks: {n} landmarks "
                "cannot give dim_num = {dim} dimensions. Reduce dim_num or "
                "use PCA".format(n=len(lands), dim=cfg.dim_num)
            )
        Dl2 = distance.cdist(coords[lands, :], coords, cfg.dist_algo)
        coords = landmark_MDS(Dl2, lands, cfg.dim_num)

    else:
        pass

    return coords


def save_distance(d, prior_id):

    spatial_propagation_storage_path = cfg.spatial_propagation_storage_path
    # mask = cfg.nc_maks_path

    name_dist = "dist_" + str(prior_id) + ".nc"
    name_dist = os.path.join(spatial_propagation_storage_path, name_dist)

    """
    if mask:  # remove cells out of mask
        mask = nc.Dataset(mask)
        mask_value = mask.variables['mask'][:].flatten()
        mask.close()

        distmask = distance.cdist(mask_value.reshape(-1, 1),
                                  mask_value.reshape(-1, 1),
                                  "euclidean")

        distmask[~np.isnan(distmask)] = d.flatten()
        d = distmask
    """
    f = nc.Dataset(name_dist, "w", format="NETCDF4")

    f.createDimension("Y", d.shape[0])
    f.createDimension("X", d.shape[1])

    # float 64 is necesary, otherwise distance matrix is not PD
    distnc = f.createVariable(
        "Dist",
        np.float64,
        ("Y", "X"),
        zlib=True,
        complevel=4,
        fletcher32=True,
        chunksizes=(d.shape[0], 1),
    )

    distnc[:, :] = d

    f.close()


def closePD(C):
    # TODO: Check Curriero method
    # TODO: Check other approaches https://stackoverflow.com/questions/10939213/how-can-i-calculate-the-nearest-positive-semi-definite-matrix
    # Another algo.

    if cfg.closePDmethod == "clipped":  # faster
        return ct.cov_nearest(C, method="clipped")

    elif cfg.closePDmethod == "nearest":
        return ct.cov_nearest(C, method="nearest")
    else:
        raise Exception("closePD method not implemented yet")


def add_jitter(K, jitter=1e-6):
    if issparse(K):
        jitter_matrix = eye(K.shape[0], format="csc") * jitter
        K = K + jitter_matrix
    else:
        K += np.eye(K.shape[0]) * jitter
    return K


def _cholmod_lower(C):
    """Return the lower Cholesky factor using either scikit-sparse API."""
    try:
        # scikit-sparse >= 0.5 changed ordering_method to order and returns
        # the factor directly (instead of a Factor object with .L()).
        return sksparse.cholmod.cholesky(C, order=None, lower=True)
    except TypeError as exc:
        if "order" not in str(exc):
            raise
        # scikit-sparse < 0.5
        return sksparse.cholmod.cholesky(
            C, ordering_method="natural"
        ).L()


def _cholesky_factor(C):
    """Cholesky factor of a dense or sparse covariance matrix."""
    if issparse(C):
        if sksparse is None:
            raise RuntimeError(
                "scikit-sparse is required to factorize sparse covariance "
                "matrices. Install it with 'conda install -c conda-forge "
                "scikit-sparse' or use distance_mat_calc = 'Regular'."
            )
        return _cholmod_lower(C)
    return np.linalg.cholesky(C)


def GSC(mu, sigma, rho):

    N = cfg.ensemble_members
    mask = cfg.nc_maks_path

    # rho = get_rho()
    n = rho.shape[0]
    C = rho * sigma**2

    try:
        S = _cholesky_factor(C)

    except (np.linalg.LinAlgError,) + _CHOLMOD_ERRORS:

        if cfg.jitter > 0.0:  # Adding jitter to the diagonal
            count = 0  # Safety exit

            jitter = cfg.jitter  # initial jitter
            while True:
                if count == 5:
                    print("Cov matrix non PD after jitter")
                    break
                print("Adding jitter. Iter: {count}".format(count=count))
                count = count + 1
                C = add_jitter(C, jitter=jitter)
                try:
                    S = _cholesky_factor(C)
                    break
                except (np.linalg.LinAlgError,) + _CHOLMOD_ERRORS:
                    jitter *= 10.0  # update jitter value
                    pass

        if cfg.closePDmethod and "S" not in locals():
            print("rho is not positive-define, finding closer PD...")
            if issparse(C):
                print(
                    "Closer PD is not possible with sparse matrices,",
                    "transforming to dense matrix (high memory requirement)",
                )
                C = C.toarray()

            count = 0  # Safety exit
            while True:
                if count == 10:  # 10 is really a lot
                    print("Cov matrix non PD after closePD")
                    break
                C = closePD(C)
                count = count + 1
                try:
                    C = csc_array(C)
                    print("trying Cholesky decomposition again...")
                    S = _cholesky_factor(C)
                    break
                except _CHOLMOD_ERRORS:

                    print(
                        "rho remains not positive-define,"
                        " finding closer PD..."
                    )
                    C = C.toarray()

                    pass

    if "S" not in locals():  # If we do not have S, Exception

        raise Exception(
            "rho is not is not positive-definite."
            "Options:\n"
            "\u2022 Increase jitter\n"
            "\u2022 try closePD = method\n"
            "\u2022 Change cut-off distance for the"
            " Gaspari and Cohn function\n"
            "\u2022 Change topographical setup\n"
            "\u2022 Check dist_algo\n"
            "\u2022 Perform PCA, to reduce dimensions\n"
            "\u2022 If the distances are read from"
            " an external file, ensure its precision"
            " is at least float64\n"
        )

    # S is a lower triangular matrix loosely cooresponding to a standard
    # deviation matrix.

    z = np.random.normal(size=[n, N])
    x = mu + S @ z
    n_lats, n_lons = ifn.get_dims()

    if mask:  # recover original structure

        mask = nc.Dataset(mask)
        mask_value = mask.variables["mask"][:].flatten()
        mask.close()

        real_x = np.zeros([n_lats * n_lons, N])
        real_x[:] = np.nan
        id_realx = np.squeeze(np.argwhere(mask_value == 1))
        real_x[id_realx, :] = x
        x = real_x

    # tidy matrix
    x = x[:, :, np.newaxis]
    x = x.reshape((n_lats, n_lons, N), order="C")
    # x = x.reshape((n_lats, n_lons, N), order='F')

    return x


def get_rho(prior_id):

    c = cfg.c

    if c.count(c[0]) == len(c):  # save memory if all c are the same
        c = [c[0]]

    coords = calculate_coords()

    # The distances are the same for every prior map: only the first one
    # writes them (dist_0.nc, the file that is read)
    save = int(prior_id) == 0

    if cfg.distance_mat_calc == "Sparse":

        if save:  # create netcdf to save distances line by line
            spatial_propagation_storage_path = (
                cfg.spatial_propagation_storage_path
            )

            name_dist = "dist_" + str(prior_id) + ".nc"
            name_dist = os.path.join(
                spatial_propagation_storage_path, name_dist
            )

            f = nc.Dataset(name_dist, "w", format="NETCDF4")

            f.createDimension("Y", coords.shape[0])
            f.createDimension("X", coords.shape[0])

            # float 64 is necesary, otherwise distance matrix is not PD
            distnc = f.createVariable(
                "Dist",
                np.float64,
                ("Y", "X"),
                zlib=True,
                complevel=4,
                fletcher32=True,
                chunksizes=(coords.shape[0], 1),
            )

            f.close()

            dist_nc = nc.Dataset(name_dist, "a")

        # allocate lil_mat

        rho_spar = lil_matrix((coords.shape[0], coords.shape[0]))
        rho_spar = [rho_spar.copy() for _ in range(len(c))]

        # loop over rows to avoid calculate all distances

        for n in range(coords.shape[0]):

            tmp_row = coords[n, :][np.newaxis, :]

            tmp_dis = distance.cdist(coords, tmp_row, cfg.dist_algo)

            # compute GC row by row
            rho_tmp = [GC(tmp_dis, c[nn]) for nn in range(len(c))]

            # Insert row rho in the preallocated lil_mat
            for nn in range(len(c)):
                rho_spar[nn][n, :] = rho_tmp[nn]

            if save:  # Saves row distances in the netcdf
                tmp_dis[tmp_dis > max(c) * 2] = np.nan
                dist_nc["Dist"][:, n] = tmp_dis
        if save:
            dist_nc.close()

        # transform frmo lil_mat to csc to perform the chol latter
        rho = [csc_array(nn) for nn in rho_spar]
    elif cfg.distance_mat_calc == "Regular":

        d = distance.cdist(coords, coords, cfg.dist_algo)

        d[d > max(c) * 2] = np.nan
        if save:
            save_distance(d, prior_id)

        # Transform to sparse matrix
        rho = [csc_array(GC(d, c_par)) for c_par in c]

    elif cfg.distance_mat_calc == "KDtree":
        # raise Exception('KDtree implementation not finished yet')

        A = cKDTree(coords)

        # KDtree only has Minkowski distances: the p of dist_algo
        p_dist = {"euclidean": 2.0, "cityblock": 1.0, "chebyshev": np.inf}
        if cfg.dist_algo not in p_dist:
            raise Exception(
                "distance_mat_calc = 'KDtree' works with dist_algo "
                "'euclidean', 'cityblock' or 'chebyshev', not '{}' (use "
                "'Regular' or 'Sparse')".format(cfg.dist_algo)
            )

        d = A.sparse_distance_matrix(
            A, max(c) * 2, p=p_dist[cfg.dist_algo], output_type="coo_matrix"
        )
        # Scompute correlations01

        data_dense = [GC(d.data, c_par) for c_par in c]

        # desnse values
        rho = [d.copy() for _ in range(len(c))]

        for i in range(len(c)):
            rho[i].data = data_dense[i]
            rho[i] = csc_array(rho[i])

        d = csc_array(d)

        if not save:
            return rho

        # SAVEMATRAIXHERE
        # create netcdf to save distances line by line
        spatial_propagation_storage_path = cfg.spatial_propagation_storage_path

        name_dist = "dist_" + str(prior_id) + ".nc"
        name_dist = os.path.join(spatial_propagation_storage_path, name_dist)

        f = nc.Dataset(name_dist, "w", format="NETCDF4")

        f.createDimension("Y", coords.shape[0])
        f.createDimension("X", coords.shape[0])

        # float 64 is necesary, otherwise distance matrix is not PD
        distnc = f.createVariable(
            "Dist",
            np.float64,
            ("Y", "X"),
            zlib=True,
            complevel=4,
            fletcher32=True,
            chunksizes=(coords.shape[0], 1),
        )

        for n in range(coords.shape[0]):
            # Save line by line, to not todense() the whole d matrix

            # NaN beyond 2c, as in "Regular". Every stored pair is a
            # neighbour, also at distance 0 (cells with the same coords)
            col = d[:, [n]]
            tmp_dis = np.full(coords.shape[0], np.nan)
            tmp_dis[col.indices] = col.data
            tmp_dis[n] = 0.0  # put 0 in diagonal

            distnc[:, n] = tmp_dis
        f.close()
    else:
        raise Exception("No valid distance_mat_calc")

    return rho


def create_corelated_nc(prior_id):

    # Seed once per prior map, as cell_assimilation does per cell. It depends
    # only on the DA window, so the maps do not depend on how the windows are
    # split among HPC.array tasks.
    if cfg.seed is not None:
        np.random.seed([cfg.seed, int(prior_id)])

    vars_to_perturbate = cfg.vars_to_perturbate
    perturbation_strategy = cfg.perturbation_strategy
    spatial_propagation_storage_path = cfg.spatial_propagation_storage_path
    mean_errors = cnt.mean_errors
    sd_errors = cnt.sd_errors
    upper_bounds = cnt.upper_bounds
    lower_bounds = cnt.lower_bounds

    # Clear message instead of a KeyError (as in met.perturb_parameters)
    for var in vars_to_perturbate:
        if var not in mean_errors or var not in sd_errors:
            raise Exception(
                "vars_to_perturbate: add {} to mean_errors and sd_errors "
                "(and upper_bounds, lower_bounds and dyn_noise) in "
                "constants.py".format(var)
            )

    N = cfg.ensemble_members
    n_lats, n_lons = ifn.get_dims()

    lat = np.arange(0, n_lats, 1)
    lon = np.arange(0, n_lons, 1)

    memb = np.arange(0, N, 1)

    # Path to intermediate file
    tmp_file_name = os.path.join(
        spatial_propagation_storage_path, str(prior_id) + "_tmp_GSC.nc"
    )

    file_name = os.path.join(
        spatial_propagation_storage_path, (str(prior_id) + "_GSC.nc")
    )

    try:  # remove temporal file if exists
        os.remove(tmp_file_name)
    except OSError:
        pass

    try:  # remove file if exists
        os.remove(file_name)
    except OSError:
        pass

    f = nc.Dataset(tmp_file_name, "w", format="NETCDF4")

    f.createDimension("lat", len(lat))
    f.createDimension("lon", len(lon))
    f.createDimension("N", len(memb))
    f.createDimension("time", None)

    latitude = f.createVariable("Latitude", "f4", "lat")
    longitude = f.createVariable("Longitude", "f4", "lon")

    levels = f.createVariable("Members", "i4", "N")
    time = f.createVariable("Time", "i4", "time")

    latitude[:] = lat
    longitude[:] = lon

    levels[:] = memb

    # Add todays time
    today = dt.datetime.today()
    time_num = today.toordinal()
    time[0] = time_num

    # Atributes
    # Add global attributes
    f.description = "Spatially correlated Gaussian prior from \
        Cholesky-based Gaussian Sampler"
    f.history = "Created " + today.strftime("%d/%m/%y")

    # Add local attributes to variable instances
    longitude.units = "cells"
    latitude.units = "cells"
    time.units = "days since Jan 01, 0001"
    levels.units = "members"

    rho = get_rho(prior_id)
    # add GSC maps
    for count, var in enumerate(vars_to_perturbate):

        mu = mean_errors[var]
        sigma = sd_errors[var]
        if cfg.c.count(cfg.c[0]) == len(cfg.c):  # save memory if all c are =
            gsc_arr = GSC(mu, sigma, rho[0])
        else:
            gsc_arr = GSC(mu, sigma, rho[count])

        if perturbation_strategy[count] == "lognormal":
            gsc_arr = np.exp(gsc_arr)

        elif perturbation_strategy[count] in [
            "logitnormal_mult",
            "logitnormal_adi",
        ]:

            gsc_arr = met.gexpit(gsc_arr, lower_bounds[var], upper_bounds[var])

        gsc_var = f.createVariable(var, "f4", ("time", "lat", "lon", "N"))
        gsc_var[0, :, :, :] = gsc_arr
    f.close()

    # Rename file to allow other processes to find it. os.replace also
    # works on Windows when the destination already exists (os.rename does
    # not).
    os.replace(tmp_file_name, file_name)


def generate_prior_maps_onenode(ini_DA_window):

    for id_win in range(n_prior_maps(ini_DA_window)):
        create_corelated_nc(id_win)


def generate_prior_maps(GSC_filenames, ini_DA_window):

    # spatial_propagation_storage_path = cfg.spatial_propagation_storage_path

    for id_win in range(n_prior_maps(ini_DA_window)):

        create_corelated_nc(id_win)

    """
    files = [os.path.join(spatial_propagation_storage_path, x)
             for x in GSC_filenames]

    # then wait until finish

    while True:
        if all(list(map(os.path.isfile, files))):
            break
        else:
            time.sleep(5)
    """


def read_parameter(GSC_filename, lat_idx, lon_idx, var_tmp, mbr):

    f = nc.Dataset(GSC_filename)
    # plain array (dIm and snow17 numba functions reject masked arrays)
    parameter = np.ma.getdata(f.variables[var_tmp][:, lat_idx, lon_idx, mbr])
    f.close()
    return parameter


def domain_steps():
    """
    First timestep of each DA window, shared by all the cells: the seasons
    (ES, IES), one window per date of dates_obs (EnKF, IEnKF) or da_DAW
    timesteps (windows without observations in the domain join the next
    one). The same windows as ifn.simulation_steps gives to every cell.
    """
    date_ini = dt.datetime.strptime(cfg.date_ini, "%Y-%m-%d %H:%M")
    date_end = dt.datetime.strptime(cfg.date_end, "%Y-%m-%d %H:%M")
    n_steps = len(ifn.generate_dates(date_ini, date_end))
    dates_obs = np.asarray(
        [d for d in ifn.get_dates_obs() if date_ini <= d <= date_end]
    )

    # the windows do not depend on the observations of a cell here
    steps = ifn.simulation_steps(np.full(n_steps, np.nan), dates_obs)
    return steps["Assimilation_steps"][:-1]


def new_prior_each_window():
    """
    ES/IES draw new prior parameters (maps) in every season; EnKF/IEnKF,
    and every algorithm with da_DAW (as in point_scale and distributed),
    only in the first window, and then go on with the posterior of the
    previous window.
    """
    return cfg.da_algorithm in ("ES", "IES") and cfg.da_DAW is None


def n_prior_maps(ini_DA_window):
    """Number of prior maps (N_GSC.nc) for the DA windows."""
    return len(ini_DA_window) if new_prior_each_window() else 1


def prepare_forcing(lat_idx, lon_idx, step):

    dates_obs = ifn.get_dates_obs()
    observations, errors = ifn.obs_array(dates_obs, lat_idx, lon_idx)
    time_dict = ifn.simulation_steps(observations, dates_obs)
    main_forcing = model.forcing_table(lat_idx, lon_idx, step)

    return main_forcing, time_dict, observations, errors


def get_idrow_from_cor(lat_idx, lon_idx):

    lat_idx = np.asarray(lat_idx).ravel()
    lon_idx = np.asarray(lon_idx).ravel()

    mask = cfg.nc_maks_path

    n_lats, n_lons = ifn.get_dims()
    lats = np.arange(n_lats)
    lons = np.arange(n_lons)

    # every (lat, lon) pair
    mesh_lats, mesh_lons = np.meshgrid(lats, lons, indexing="ij")

    grid = np.column_stack((mesh_lats.flatten(), mesh_lons.flatten()))

    if mask:  # If mask exists, return string if masked
        mask = nc.Dataset(mask)
        mask_value = mask.variables["mask"][:]
        mask.close()
        mask = mask_value.flatten()

        grid = grid[mask == 1, :]

    if lat_idx.size == 1:

        matching_rows = np.where(
            (grid[:, 0] == lat_idx) & (grid[:, 1] == lon_idx)
        )[0]
        idrow = int(matching_rows[0])
    else:
        idrow = np.concatenate(
            [
                np.where(
                    (grid[:, 0] == lat_idx[x]) & (grid[:, 1] == lon_idx[x])
                )[0]
                for x in range(lat_idx.size)
            ]
        )

    return idrow


def read_distances(lat_idx, lon_idx):

    spatial_propagation_storage_path = cfg.spatial_propagation_storage_path
    c = cfg.c
    c = max(c)

    name_dist = "dist_0.nc"
    name_dist = os.path.join(spatial_propagation_storage_path, name_dist)

    idrow = get_idrow_from_cor(lat_idx, lon_idx)

    f = nc.Dataset(name_dist, format="NETCDF4")
    distances = f.variables["Dist"][:, idrow]
    f.close()

    # distances[distances > c*2] = np.nan # far distances already masked

    return distances


def create_neigb(lat_idx, lon_idx, step, j, sim_dic=None):

    mask = cfg.nc_maks_path

    distances = read_distances(lat_idx, lon_idx)

    n_lats, n_lons = ifn.get_dims()

    id_neigb = np.asarray(np.where(~np.isnan(distances)))

    lats = np.arange(n_lats)
    lons = np.arange(n_lons)

    # every (lat, lon) pair
    mesh_lats, mesh_lons = np.meshgrid(lats, lons, indexing="ij")

    grid = np.column_stack((mesh_lats.flatten(), mesh_lons.flatten()))

    if mask:  # If mask exists, return string if masked
        mask = nc.Dataset(mask)
        mask_value = mask.variables["mask"][:]
        mask.close()
        mask = mask_value.flatten()

        grid = grid[mask == 1, :]

    neigb = np.squeeze(grid[id_neigb])

    # numpy....
    if neigb.ndim == 1:
        neigb = neigb[np.newaxis, :]

    if j == 0:
        neigb = [
            "{step}pri_ensbl_{lat}_{lon}_obsTrue.pkl.blp".format(
                step=step, lat=neigb[x, 0], lon=neigb[x, 1]
            )
            for x in range(neigb.shape[0])
        ]

    else:
        neigb = [
            "{step}_{j}it_ensbl_{lat}_{lon}_obsTrue.pkl.blp".format(
                step=step, j=j - 1, lat=neigb[x, 0], lon=neigb[x, 1]
            )
            for x in range(neigb.shape[0])
        ]

    # add current cell
    if j == 0:
        current_path = "{step}pri_ensbl_{lat}_{lon}_obsTrue.pkl.blp".format(
            step=step, lat=lat_idx, lon=lon_idx
        )

    else:
        current_path = "{step}_{j}it_ensbl_{lat}_{lon}_obsTrue.pkl.blp".format(
            step=step, j=j - 1, lat=lat_idx, lon=lon_idx
        )

    current_path = os.path.join(cfg.save_ensemble_path, current_path)
    neigb.append(current_path)

    # If for some reason there are duplicates, remove them
    neigb = list(dict.fromkeys(neigb))

    # remove files if they do not exist
    if cfg.spatial_in_mem:
        check = [i for i in neigb if i in sim_dic.keys()]
    else:
        neigb = [
            os.path.join(cfg.save_ensemble_path, neigb[x])
            for x in range(len(neigb))
        ]
        check = [i for i in neigb if os.path.isfile(i)]

    return check


def get_neig_info(lat_idx, lon_idx, step, j, sim_dic):

    files = create_neigb(lat_idx, lon_idx, step, j, sim_dic)

    neig_obs = []
    neig_pred_obs = []
    neig_r_cov = []
    neig_lat = []
    neig_long = []

    var_to_assim = cfg.var_to_assim
    var_to_prop = cfg.var_to_prop

    pos = []
    [pos.append(var_to_assim.index(x)) for x in var_to_prop]

    if len(files) == 0 or len(pos) == 0:
        return neig_obs, neig_pred_obs, neig_r_cov, neig_lat, neig_long

    for count, file in enumerate(files):

        try:  # If the file do not have observations, it will fail

            if cfg.spatial_in_mem:
                ens_tmp = ifn.io_read(sim_dic[file], in_mem=True)
            else:
                ens_tmp = ifn.io_read(file)

        except FileNotFoundError:
            continue

        if len(var_to_assim) > 1:
            obs = ens_tmp.observations[:, pos]
            errors = ens_tmp.errors[:, pos]
        else:
            obs = ens_tmp.observations
            errors = ens_tmp.errors

        list_state = ens_tmp.state_membres
        predicted = flt.get_predictions(list_state, var_to_prop)

        obs_masked, predicted, tmp_r_cov = flt.tidy_obs_pred_rcov(
            predicted, obs, errors
        )

        if predicted.ndim == 1:
            predicted = predicted[np.newaxis, :]

        if tmp_r_cov.ndim == 0:
            tmp_r_cov = tmp_r_cov[np.newaxis]

        lat_idx_ng = ens_tmp.lat_idx
        lon_idx_ng = ens_tmp.lon_idx

        lat_idx_ng = np.ones(obs_masked.shape) * lat_idx_ng
        lon_idx_ng = np.ones(obs_masked.shape) * lon_idx_ng

        neig_obs.append(obs_masked)
        neig_pred_obs.append(predicted)
        neig_r_cov.append(tmp_r_cov)
        neig_lat.append(lat_idx_ng)
        neig_long.append(lon_idx_ng)

    if len(neig_obs) == 0:  # If no observations in the neig, do nothing
        return neig_obs, neig_pred_obs, neig_r_cov, neig_lat, neig_long

    else:
        neig_obs = np.concatenate(neig_obs, axis=0)
        neig_pred_obs = np.concatenate(neig_pred_obs, axis=0)
        neig_r_cov = np.concatenate(neig_r_cov, axis=0)
        neig_lat = np.concatenate(neig_lat, axis=0)
        neig_long = np.concatenate(neig_long, axis=0)

        return neig_obs, neig_pred_obs, neig_r_cov, neig_lat, neig_long


def add_local_obs(Ensemble, neig_obs, neig_pred_obs, neig_r_cov):

    var_to_assim = set(cfg.var_to_assim)
    var_to_prop = set(cfg.var_to_prop)

    var_rem = list(var_to_assim - var_to_prop)
    var_to_assim = cfg.var_to_assim

    pos = []
    [pos.append(var_to_assim.index(x)) for x in var_rem]

    if len(Ensemble.observations.shape) > 1:
        observations = Ensemble.observations[:, pos]
        errors = Ensemble.errors[:, pos]

    else:
        observations = Ensemble.observations
        errors = Ensemble.errors

    predicted = flt.get_predictions(Ensemble.state_membres, var_rem)

    observations_sbst_masked, predicted, r_cov = flt.tidy_obs_pred_rcov(
        predicted, observations, errors
    )
    r_cov = np.atleast_1d(r_cov)  # 0-d with a single observation

    if len(neig_obs) > 0:

        neig_obs = np.concatenate((neig_obs, observations_sbst_masked), axis=0)
        neig_pred_obs = np.concatenate((neig_pred_obs, predicted), axis=0)
        neig_r_cov = np.concatenate((neig_r_cov, r_cov), axis=0)

    else:

        neig_obs = observations_sbst_masked
        neig_pred_obs = predicted
        neig_r_cov = r_cov

    return neig_obs, neig_pred_obs, neig_r_cov


def add_local_coords(Ensemble, curren_lat, current_lon, neig_lat, neig_long):

    var_to_assim = set(cfg.var_to_assim)
    var_to_prop = set(cfg.var_to_prop)

    var_rem = list(var_to_assim - var_to_prop)

    var_to_assim = cfg.var_to_assim

    pos = []
    [pos.append(var_to_assim.index(x)) for x in var_rem]

    if len(Ensemble.observations.shape) > 1:
        n = np.logical_not(np.isnan(Ensemble.observations[:, pos])).sum()
    else:
        n = np.logical_not(np.isnan(Ensemble.observations)).sum()

    if len(neig_lat) > 0:
        neig_lat = np.concatenate(
            (neig_lat, np.repeat(curren_lat, n)[:, np.newaxis])
        )
        neig_long = np.concatenate(
            (neig_long, np.repeat(current_lon, n)[:, np.newaxis])
        )
    else:
        neig_lat = np.repeat(curren_lat, n)[:, np.newaxis]
        neig_long = np.repeat(current_lon, n)[:, np.newaxis]

    return neig_lat, neig_long


def generate_local_rho(curren_lat, current_lon, neig_lat, neig_long):

    c = cfg.c
    spatial_propagation_storage_path = cfg.spatial_propagation_storage_path

    name_dist = "dist_0.nc"
    name_dist = os.path.join(spatial_propagation_storage_path, name_dist)

    current_id = get_idrow_from_cor(curren_lat, current_lon)
    # Always an array, also with a single observation in the neighbourhood
    neig_ids = np.atleast_1d(get_idrow_from_cor(neig_lat, neig_long))

    f = nc.Dataset(name_dist)
    d_curent_neig = f.variables["Dist"][
        neig_ids.flatten().astype(int), current_id
    ]
    d_neig_neig = f.variables["Dist"][
        neig_ids.flatten().astype(int), neig_ids.flatten().astype(int)
    ]
    f.close()

    rho_par_predicted_obs = [GC(d_curent_neig, c_par) for c_par in c]
    rho_predicted_obs = GC(d_neig_neig, max(c))

    return rho_par_predicted_obs, rho_predicted_obs


def create_ensemble_cell(
    lat_idx,
    lon_idx,
    ini_DA_window,
    step,
    gsc_count,
    sim_dic=None,
    in_mem=None,
):

    if in_mem is None:  # read at call time, not when importing
        in_mem = cfg.spatial_in_mem
    real_time_restart = cfg.real_time_restart

    main_forcing, time_dict, observations, errors = prepare_forcing(
        lat_idx, lon_idx, step
    )
    # subset forcing and observations
    # subset forcing, errors and observations
    observations_sbst = observations[
        time_dict["Assimilation_steps"][step] : time_dict[
            "Assimilation_steps"
        ][step + 1]
    ]
    error_sbst = errors[
        time_dict["Assimilation_steps"][step] : time_dict[
            "Assimilation_steps"
        ][step + 1]
    ]

    forcing_sbst = main_forcing[
        time_dict["Assimilation_steps"][step] : time_dict[
            "Assimilation_steps"
        ][step + 1]
    ].copy()

    obs_flag = ~np.isnan(observations_sbst).all()

    name_ensemble_end = "{step}pri_ensbl_{lat}_{lon}_obs{obs}.pkl.blp".format(
        step=step, lat=lat_idx, lon=lon_idx, obs=obs_flag
    )

    # If file exists adn restart = True, continue to next
    if cfg.restart_run and os.path.isfile(name_ensemble_end):

        return None

    if ifn.forcing_check(main_forcing):
        # The other cells would wait forever for the ensemble of this one
        raise Exception(
            "NA's or inf found in: {},{}. Spatial_propagation needs the "
            "forcing of every cell of the mask".format(lat_idx, lon_idx)
        )

    if step == 0:

        if real_time_restart:  # open previous ensemble if exists

            try:

                name_restart = (
                    "init_" + str(lat_idx) + "_" + str(lon_idx) + ".pkl.blp"
                )
                name_restart = os.path.join(
                    cfg.real_time_restart_path, name_restart
                )
                Ensemble = ifn.io_read(name_restart)
                Ensemble.real_time_restart = True

            except FileNotFoundError:  # No restart file aval

                Ensemble = SnowEnsemble(lat_idx, lon_idx)
        else:
            Ensemble = SnowEnsemble(lat_idx, lon_idx)

    else:
        # Open cell to create new ensemble. The previous window may have a
        # different obs flag than the current one, so match any of them.
        name_ensemble = "{step}_{j}it_ensbl_{lat}_{lon}_obs*.pkl.blp".format(
            step=step - 1,
            j=cfg.max_iterations - 1,
            lat=lat_idx,
            lon=lon_idx,
        )

        if in_mem:
            name_ensemble = [
                k for k in sim_dic.keys() if fnmatchcase(k, name_ensemble)
            ][0]
            Ensemble = deepcopy(
                ifn.io_read(sim_dic[name_ensemble], in_mem=True)
            )
        else:
            name_ensemble = os.path.join(cfg.output_path, name_ensemble)
            name_ensemble = glob.glob(name_ensemble)[0]
            Ensemble = ifn.io_read(name_ensemble)

    # Ensemble.create(forcing_sbst, observations_sbst, error_sbst, step)

    # With real_time_restart the first window goes on with the posterior of
    # the previous run (as in point_scale), unless ES/IES draw new maps
    if (
        step == 0 and not Ensemble.real_time_restart
    ) or new_prior_each_window():
        GSC_filename = str(gsc_count) + "_GSC.nc"

        Ensemble.create(
            forcing_sbst,
            observations_sbst,
            error_sbst,
            step,
            readGSC=True,
            GSC_filename=GSC_filename,
        )

    else:  # EnKF/IEnKF: posterior parameters and states of the last window
        Ensemble.create(forcing_sbst, observations_sbst, error_sbst, step)

    # Save space. Not possible. If save space and no local or neig obs, the
    # output would be broken
    # Ensemble.save_space()

    if in_mem:
        Ensemble.reduce_precision()
        ens_comp = ifn.io_write(Ensemble, in_mem=True)
        return {name_ensemble_end: ens_comp}
    else:
        name_ensemble_end = os.path.join(
            cfg.save_ensemble_path, name_ensemble_end
        )
        ifn.io_write(name_ensemble_end, Ensemble)


# With HPC.array, a task that fails leaves a mark so that the other tasks
# stop instead of waiting forever for its ensembles. Marks of previous runs
# are ignored: those of another job array (Slurm/PBS job id) or, without a
# job id, those older than the start of this task.
RUN_START = time.time()
RUN_ID = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get(
    "PBS_JOBID", ""
).split("[")[0]


def mark_failed_task(HPC_task_id):
    name = "failed_task_{}".format(HPC_task_id)
    with open(os.path.join(cfg.save_ensemble_path, name), "w") as f:
        f.write(RUN_ID)


def check_failed_tasks():
    marks = glob.glob(os.path.join(cfg.save_ensemble_path, "failed_task_*"))
    for f in marks:
        try:
            with open(f) as fid:
                same_run = fid.read() == RUN_ID
            newer = os.path.getmtime(f) >= RUN_START
        except OSError:
            continue
        if same_run if RUN_ID else newer:
            raise Exception(
                "Another HPC.array task failed ({}), see its log".format(
                    os.path.basename(f)
                )
            )


def wait_for_ensembles(step, HPC_task_id, j=None):

    grid = ifn.expand_grid()

    # At the last iteration task 0 moves the ensembles to output_path as soon
    # as it sees all of them, so the other tasks may never see them all in
    # save_ensemble_path. They wait for them in output_path instead.
    if HPC_task_id != 0 and j == cfg.max_iterations - 1:
        pattern = os.path.join(
            cfg.output_path, "{step}_{j}it*.pkl.blp".format(step=step, j=j)
        )
        while len(glob.glob(pattern)) != len(grid):
            check_failed_tasks()
            time.sleep(2)
        return

    if j is None:  # prior ensembles of the window
        files = glob.glob(
            os.path.join(
                cfg.save_ensemble_path, "{step}pri*.pkl.blp".format(step=step)
            )
        )
    else:
        files = glob.glob(
            os.path.join(
                cfg.save_ensemble_path,
                "{step}_{j}it*.pkl.blp".format(step=step, j=j),
            )
        )

    # wait until finish
    while True:
        if len(grid) == len(files):
            # try to desyncrhonice to speedup IO
            time.sleep(float(np.random.rand()))
            # free a bit of space, remove previous iteration from first task
            if j is not None:
                # try to remove prior files
                if HPC_task_id == 0:
                    rm_files = glob.glob(
                        os.path.join(cfg.save_ensemble_path, "*pri*.pkl.blp")
                    )
                    for f in rm_files:
                        if os.path.isfile(f):
                            _remove_quietly(f)

                # [or] Solution in case of no iterations. If not,
                # it will not clean
                if HPC_task_id == 0 and j > 0 or cfg.max_iterations == 1:
                    rm_files = glob.glob(
                        os.path.join(
                            cfg.save_ensemble_path,
                            "{step}_{j}it*.pkl.blp".format(step=step, j=j - 1),
                        )
                    )
                    for f in rm_files:
                        if os.path.isfile(f):
                            _remove_quietly(f)

                    # if end of the Kalman iterations move ensembles to results
                    # (already there if save_ensemble_path is output_path)
                    if j == cfg.max_iterations - 1 and not os.path.samefile(
                        cfg.save_ensemble_path, cfg.output_path
                    ):
                        for f in files:
                            shutil.move(f, cfg.output_path)

            break

        else:
            check_failed_tasks()
            time.sleep(2)
            if j is None:
                files = glob.glob(
                    os.path.join(
                        cfg.save_ensemble_path,
                        "{step}pri*.pkl.blp".format(step=step),
                    )
                )
            else:
                files = glob.glob(
                    os.path.join(
                        cfg.save_ensemble_path,
                        "{step}_{j}it*.pkl.blp".format(step=step, j=j),
                    )
                )


def spatial_assim(lat_idx, lon_idx, step, j, sim_dic=None, in_mem=None):

    if in_mem is None:  # read at call time, not when importing
        in_mem = cfg.spatial_in_mem
    vars_to_perturbate = cfg.vars_to_perturbate

    # Open cell to assim
    if j == 0:
        file = "{step}pri_ensbl_{lat}_{lon}_obs*.pkl.blp".format(
            step=step, lat=lat_idx, lon=lon_idx
        )
    else:
        file = "{step}_{j}it_ensbl_{lat}_{lon}_obs*.pkl.blp".format(
            step=step, j=j - 1, lat=lat_idx, lon=lon_idx
        )

    # trick to find the local ensemble
    if in_mem:
        file = [k for k in sim_dic.keys() if fnmatchcase(k, file)][0]
    else:
        file = os.path.join(cfg.save_ensemble_path, file)
        file = glob.glob(file)[0]

    # in both obs:TRUE/FALSE using wildcardsEnsemble = ifn.io_read(sim_dic[file], in_mem=True)
    try:  # If current cell do not exist return None
        if in_mem:
            Ensemble = deepcopy(ifn.io_read(sim_dic[file], in_mem=True))
        else:

            Ensemble = ifn.io_read(file)

    except FileNotFoundError:
        print("Not found: " + file)

        return None

    # If new file exist from a previous run, continue
    obs_flag = ~np.isnan(Ensemble.observations).all()
    name_ensemble = "{step}_{j}it_ensbl_{lat}_{lon}_obs{obs}.pkl.blp".format(
        step=step, j=j, lat=lat_idx, lon=lon_idx, obs=obs_flag
    )

    if cfg.restart_run and os.path.isfile(name_ensemble):
        # If file exists, continue to next
        return None

    # try to update with neig inf (a numerical failure keeps the prior)
    try:

        neig_obs, neig_pred_obs, neig_r_cov, neig_lat, neig_long = (
            get_neig_info(lat_idx, lon_idx, step, j, sim_dic)
        )

        # in case var_to_prop != var_to_assim, get_neig_info gets only the neigborhood obs and not the local observation:
        # add the local observations and coordinates in case some variables are not spatially propagated.
        if set(cfg.var_to_prop) != set(cfg.var_to_assim):

            neig_obs, neig_pred_obs, neig_r_cov = add_local_obs(
                Ensemble, neig_obs, neig_pred_obs, neig_r_cov
            )

            # add the coordinates of the local obs
            neig_lat, neig_long = add_local_coords(
                Ensemble, lat_idx, lon_idx, neig_lat, neig_long
            )

        # if no obs do nothing

        if len(neig_obs) == 0:
            save_space_flag = False
            Ensemble.iter_update(create=False)

        else:
            save_space_flag = True

            # create neig rho
            rho_par_predicted_obs, rho_predicted_obs = generate_local_rho(
                lat_idx, lon_idx, neig_lat, neig_long
            )

            prior = np.ones((len(vars_to_perturbate), Ensemble.members))
            for cont, var in enumerate(vars_to_perturbate):
                if j == 0:
                    var_tmp = [
                        Ensemble.noise[x][var] for x in range(Ensemble.members)
                    ]
                else:
                    var_tmp = [
                        Ensemble.noise_iter[x][var]
                        for x in range(Ensemble.members)
                    ]
                var_tmp = np.asarray(var_tmp)
                var_tmp = np.squeeze(var_tmp)
                # HACK: next lines have to be modified with time varying
                # perturbations
                # var_tmp = np.squeeze(var_tmp[:, mask])
                prior[cont, :] = var_tmp[:, 0]

            # translate paramsto normal distribution
            prior = flt.transform_space(prior, "to_normal")

            with threadpool_limits_safe(cfg.numpy_threads):
                try:

                    updated_pars = flt.ens_klm(
                        prior,
                        neig_obs,
                        neig_pred_obs,
                        cfg.max_iterations,
                        neig_r_cov,
                        rho_AB=rho_par_predicted_obs,
                        rho_BB=rho_predicted_obs,
                        stochastic=False,
                    )
                # Numerical failure (e.g. a matrix that is not positive
                # definite): try without localisation. Other errors are
                # bugs and stop the run
                except np.linalg.LinAlgError as ex:
                    print(
                        "({ex}) update fail, trying with rho=1:"
                        "{lat}:lat_idx, {lon}:lon_idx".format(
                            lat=lat_idx, lon=lon_idx, ex=ex
                        )
                    )
                    updated_pars = flt.ens_klm(
                        prior,
                        neig_obs,
                        neig_pred_obs,
                        cfg.max_iterations,
                        neig_r_cov,
                        stochastic=False,
                    )

                updated_pars = flt.transform_space(updated_pars, "from_normal")

    except np.linalg.LinAlgError as ex:
        # Numerical failure also without localisation: the cell keeps the
        # prior. Other errors (bugs, unreadable files) stop the run instead
        # of leaving the prior silently
        print(
            "({ex}) Cell not updated: {lat}:lat_idx, {lon}:lon_idx".format(
                lat=lat_idx, lon=lon_idx, ex=ex
            )
        )

        save_space_flag = False
        Ensemble.iter_update(create=False)

    # Run the members with the updated parameters out of the try: if the
    # model fails, the ensemble is left half updated (results with NaN or a
    # crash later), so stop as the other implementations do
    if save_space_flag:
        Ensemble.iter_update(step, updated_pars, create=True, iteration=j)
        # As in the non-spatial IES: every iteration restarts from the
        # end of the previous window; keep the new restarts only at the end
        if j == cfg.max_iterations - 1:
            Ensemble.update_iter_restarts()

    # Save updated ensemble
    if j < cfg.max_iterations - 1 and save_space_flag:
        Ensemble.save_space()
    if j == cfg.max_iterations - 1:
        Ensemble.rm_forz()

    if in_mem:
        Ensemble.reduce_precision()
        ens_comp = ifn.io_write(Ensemble, in_mem=True)
        return {name_ensemble: ens_comp}
    else:
        name_ensemble = os.path.join(cfg.save_ensemble_path, name_ensemble)
        ifn.io_write(name_ensemble, Ensemble)
        return None


def collect_results(lat_idx, lon_idx, list_of_simdic=None):

    date_ini = cfg.date_ini
    date_end = cfg.date_end

    filename = "cell_" + str(lat_idx) + "_" + str(lon_idx) + ".pkl.blp"
    filename = os.path.join(cfg.output_path, filename)
    # restart_run: cell already collected (its ensembles were removed)
    if cfg.restart_run and os.path.isfile(filename):
        return None
    done_files = []  # ensembles to remove once the results are written

    # remove prior files
    #    rm_files = glob.glob(os.path.join(cfg.save_ensemble_path, "*pri*.blp"))
    #    for f in rm_files:
    #        if os.path.isfile(f):
    #            os.remove(f)

    # create dates:
    date_ini = dt.datetime.strptime(date_ini, "%Y-%m-%d %H:%M")
    date_end = dt.datetime.strptime(date_end, "%Y-%m-%d %H:%M")
    del_t = ifn.generate_dates(date_ini, date_end)

    # loop over files to retrieve results
    ini_DA_window = domain_steps()

    if cfg.write_stat_full:
        stat_name_list = ["min", "max", "Q1", "Q3", "median", "mean", "std"]
    else:
        stat_name_list = ["mean", "std"]

    # HACK: fake time_dict
    time_dict = {
        "Assimilation_steps": np.append(ini_DA_window, len(del_t)),
        "del_t": ifn.generate_dates(date_ini, date_end),
    }

    # create filenames
    DA_Results = res.init_result(time_dict["del_t"], DA=True)  # DA parameter
    OL_Sim = res.init_result(time_dict["del_t"], OL=True)  # OL simulation
    poste_stat = res.init_result(time_dict["del_t"])

    # loop over DA steps
    for step in range(len(ini_DA_window)):

        # Open file
        fname = "{step}_{j}it_ensbl_{lat_idx}_{lon_idx}_obs*.pkl.blp".format(
            step=step,
            j=cfg.max_iterations - 1,
            lat_idx=lat_idx,
            lon_idx=lon_idx,
        )

        try:
            if cfg.spatial_in_mem:
                fname = [
                    k
                    for k in list_of_simdic[step].keys()
                    if fnmatchcase(k, fname)
                ][0]
                Ensemble = deepcopy(
                    ifn.io_read(list_of_simdic[step][fname], in_mem=True)
                )

            else:
                fname = os.path.join(cfg.output_path, fname)
                fname = glob.glob(fname)[0]
                Ensemble = ifn.io_read(fname)

        except FileNotFoundError:
            continue

        # remove the ensemble file (at the end)
        if os.path.isfile(fname):
            done_files.append(fname)
        if cfg.spatial_in_mem:
            list_of_simdic[step][fname] = None

        step_results = {}
        # extract psoterior parameters
        for cont, var_p in enumerate(cfg.vars_to_perturbate):

            noise_ens_temp = [
                Ensemble.noise_iter[x][var_p]
                for x in range(len(Ensemble.noise_iter))
            ]
            noise_ens_temp = np.vstack(noise_ens_temp)
            noise_ens_temp = flt.transform_space(
                noise_ens_temp,
                "to_normal",
                pert_stra=cfg.perturbation_strategy[cont],
                vari=var_p,
            )

            d1 = DescrStatsW(noise_ens_temp, weights=Ensemble.wgth)
            noise_tmp_avg = d1.mean
            noise_tmp_sd = d1.std

            step_results[var_p + "_noise_mean"] = noise_tmp_avg
            step_results[var_p + "_noise_sd"] = noise_tmp_sd

        res.storeDA(
            DA_Results,
            step_results,
            Ensemble.observations,
            Ensemble.errors,
            time_dict,
            step,
        )

        res.store_sim(poste_stat, Ensemble, time_dict, step)

    # the whole OL is stored in the last Ensemble
    try:
        res.storeOL(OL_Sim, Ensemble, Ensemble.observations, time_dict, step)
    except NameError:
        pass

    # Write results
    cell_data = {
        **{"DA_Results": DA_Results, "OL_Sim": OL_Sim},
        **{key + "_Post": poste_stat[key] for key in stat_name_list},
    }

    # Save ensemble
    if cfg.save_ensemble:
        name_ensemble = (
            "ensbl_" + str(lat_idx) + "_" + str(lon_idx) + ".pkl.blp"
        )
        name_ensemble = os.path.join(cfg.save_ensemble_path, name_ensemble)
        ifn.io_write(name_ensemble, Ensemble)

    if cfg.real_time_restart:  # save space
        name_restart = "init_" + str(lat_idx) + "_" + str(lon_idx) + ".pkl.blp"
        name_restart = os.path.join(cfg.real_time_restart_path, name_restart)
        Ensemble.forcing = []  # save some space
        Ensemble.origin_state = pd.DataFrame()
        Ensemble.state_membres = [0 for i in range(Ensemble.members)]
        ifn.io_write(name_restart, Ensemble)

    # The results last: with them the cell is done (restart_run)
    ifn.io_write(filename, ifn.downcast_output(cell_data))
    for f in done_files:
        os.remove(f)
