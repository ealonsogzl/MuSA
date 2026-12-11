#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""

import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import datetime as dt
import pandas as pd
import config as cfg
import constants as cnt
import modules.met_tools as met
import secrets
import pdcast as pdc
import warnings
import numpy as np
import netCDF4 as nc
import modules.internal_fns as ifn

if cfg.run_smrt:
    import modules.SNOWPACK2SMRT as smrt
# TODO: homogenize documentation format

model_columns = ["snd", "SWE"]

if cfg.post_profile:
    model_columns.extend(f"SWE_sub{i}" for i in range(1, cfg.pro_domains + 1))

if cfg.run_smrt:
    model_columns.extend(smrt.return_col_names())

if cfg.DAsord:
    model_columns.extend(cfg.DAord_names)

model_columns = tuple(model_columns)

# Soil under the snow, as in FSM2: 4 layers (thickness in m, top to bottom)
# and fraction of saturation; the initial temperature is SOIL_T0 of config.py
# The bottom of the soil is insulated (SOIL_FLUX = TRUE, GEO_HEAT = 0), so no TSG is needed
SOIL_DZ = (0.1, 0.2, 0.4, 0.8)
SOIL_FSAT = 0.5


def model_copy(y_id, x_id):

    to_directory = cfg.tmp_path

    if to_directory is None:
        tmp_dir = tempfile.mkdtemp()
        final_directory = os.path.join(tmp_dir, (str(y_id) + "_" + str(x_id)))
    else:
        token = secrets.token_urlsafe(16)  # safe path to run multiple sesions
        # absolute: the model is run with cwd = final_directory
        final_directory = os.path.join(
            os.path.abspath(to_directory), token, (str(y_id) + "_" + str(x_id))
        )
    if os.path.exists(final_directory):
        shutil.rmtree(final_directory, ignore_errors=True)

    os.makedirs(final_directory)  # also tmp_path/token
    os.mkdir(os.path.join(final_directory, "input"))
    os.mkdir(os.path.join(final_directory, "output"))
    os.mkdir(os.path.join(final_directory, "RESTARTDATA"))

    return final_directory


def model_compile():
    """
    just check that just check that it can be called
    """

    try:
        subprocess.call(
            ["snowpack"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    except Exception as e:
        print(e)
        print("Error when calling SNOWPACK – is it in the PATH?")


def model_compile_HPC(HPC_task_id):

    # Just check if its in the PATH
    model_compile()


def model_remove(wd_path):
    """
    Remove the temporal wd directory
    Parameters
    ----------
    wd_path : string
        wd temporal location.

    Returns
    -------
    None.

    """
    if os.path.exists(wd_path):
        if cfg.tmp_path is not None:  # Remove the random path
            wd_path = os.path.split(wd_path)[0]

        shutil.rmtree(wd_path, ignore_errors=True)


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

    # forcing already read (restart_forcing, or a previous window of this
    # Spatial_propagation run)
    forcing_df = ifn.read_intermediate_forcing(final_directory, step)
    if forcing_df is None:

        # Open each forcing file once and extract every variable needed by
        # this model, instead of one full pass over the files per variable.
        _forcing_names = [
            forcing_var_names["SW_var_name"],
            forcing_var_names["LW_var_name"],
            forcing_var_names["Precip_var_name"],
            forcing_var_names["Temp_var_name"],
            forcing_var_names["RH_var_name"],
            forcing_var_names["Wind_var_name"],
        ]
        if forcing_var_names["Press_var_name"] != "from_DEM":
            _forcing_names.append(forcing_var_names["Press_var_name"])
        ifn.cache_forcing_arrays(
            nc_forcing_path,
            lat_idx,
            lon_idx,
            _forcing_names,
            date_ini,
            date_end,
        )

        short_w = ifn.nc_array_forcing(
            nc_forcing_path,
            lat_idx,
            lon_idx,
            forcing_var_names["SW_var_name"],
            date_ini,
            date_end,
        )

        long_wave = ifn.nc_array_forcing(
            nc_forcing_path,
            lat_idx,
            lon_idx,
            forcing_var_names["LW_var_name"],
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

        rel_humidity = ifn.nc_array_forcing(
            nc_forcing_path,
            lat_idx,
            lon_idx,
            forcing_var_names["RH_var_name"],
            date_ini,
            date_end,
        )

        wind = ifn.nc_array_forcing(
            nc_forcing_path,
            lat_idx,
            lon_idx,
            forcing_var_names["Wind_var_name"],
            date_ini,
            date_end,
        )

        if forcing_var_names["Press_var_name"] == "from_DEM":

            with nc.Dataset(cfg.dem_path) as dem:
                topo = dem.variables[cfg.nc_dem_varname][lat_idx, lon_idx]
                sfc_pres = met.pres_from_dem(topo)
                press = np.full_like(wind, sfc_pres)

        else:
            press = ifn.nc_array_forcing(
                nc_forcing_path,
                lat_idx,
                lon_idx,
                forcing_var_names["Press_var_name"],
                date_ini,
                date_end,
            )

        # Search for parameters or use the default settings
        # example
        """
        try:
            vegh = ifn.nc_array_forcing(nc_forcing_path, lat_idx, lon_idx,
                                        param_var_names["vegh_var_name"],
                                        date_ini, date_end)
        except KeyError:
            vegh = np.repeat(cnt.vegh, len(prec))
        """

        date_ini = dt.datetime.strptime(date_ini, "%Y-%m-%d %H:%M")
        date_end = dt.datetime.strptime(date_end, "%Y-%m-%d %H:%M")
        del_t = ifn.generate_dates(date_ini, date_end)

        forcing_df = pd.DataFrame(
            {
                "year": del_t,
                "month": del_t,
                "day": del_t,
                "hours": del_t,
                "SW": short_w,
                "LW": long_wave,
                "Prec": prec,
                "Ta": temp,
                "RH": rel_humidity,
                "Ua": wind,
                "Ps": press,
            }
        )

        forcing_df["year"] = forcing_df["year"].dt.year
        forcing_df["month"] = forcing_df["month"].dt.month
        forcing_df["day"] = forcing_df["day"].dt.day
        forcing_df["hours"] = forcing_df["hours"].dt.hour

        if cfg.run_smrt:
            try:
                k = ifn.nc_array_forcing(
                    nc_forcing_path,
                    lat_idx,
                    lon_idx,
                    param_var_names["k_var_name"],
                    date_ini,
                    date_end,
                )
            except KeyError:
                k = np.repeat(cnt.k, len(prec))

            forcing_df["k"] = k

        forcing_df = unit_conversion(forcing_df)

        # initial soil temperature of the cell, from the whole forcing
        forcing_df["Tsoil0"] = initial_soil_temperature(forcing_df["Ta"])

        ifn.check_forcing_period(len(forcing_df.index), del_t)

        # write intermediate file to avoid re-reading the nc files
        ifn.write_intermediate_forcing(final_directory, forcing_df)

    return forcing_df

def initial_soil_temperature(air_temp):
    """
    Initial soil temperature (K): SOIL_T0 of config.py or mean air
    temperature of the first year of forcing if "MAAT"
    """
    if cfg.SOIL_T0 == "MAAT":
        n_year = int(round(365 * 86400 / cfg.dt))
        return float(np.nanmean(np.asarray(air_temp)[:n_year]))

    return float(cfg.SOIL_T0)


def unit_conversion(forcing_df):

    forcing_offset = cnt.forcing_offset
    forcing_multiplier = cnt.forcing_multiplier

    forcing_df.SW = forcing_df.SW * forcing_multiplier["SW"]
    forcing_df.LW = forcing_df.LW * forcing_multiplier["LW"]
    forcing_df.Prec = forcing_df.Prec * forcing_multiplier["Prec"]
    forcing_df.Ta = forcing_df.Ta * forcing_multiplier["Ta"]
    forcing_df.RH = forcing_df.RH * forcing_multiplier["RH"]
    forcing_df.Ua = forcing_df.Ua * forcing_multiplier["Ua"]
    forcing_df.Ps = forcing_df.Ps * forcing_multiplier["Ps"]

    forcing_df.SW = forcing_df.SW + forcing_offset["SW"]
    forcing_df.LW = forcing_df.LW + forcing_offset["LW"]
    forcing_df.Prec = forcing_df.Prec + forcing_offset["Prec"]
    forcing_df.Ta = forcing_df.Ta + forcing_offset["Ta"]
    forcing_df.RH = forcing_df.RH + forcing_offset["RH"]
    forcing_df.Ua = forcing_df.Ua + forcing_offset["Ua"]
    forcing_df.Ps = forcing_df.Ps + forcing_offset["Ps"]

    # Save some space
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        forcing_df = pdc.downcast(forcing_df, numpy_dtypes_only=True)

    return forcing_df


def stable_forcing(forcing_df):

    temp_forz_def = forcing_df.copy()

    # Negative SW to 0
    temp_forz_def.loc[temp_forz_def["SW"] < 0, "SW"] = 0

    # Negative LW to 0
    temp_forz_def.loc[temp_forz_def["LW"] < 0, "LW"] = 0

    # Negative Prec to 0
    temp_forz_def.loc[temp_forz_def["Prec"] < 0, "Prec"] = 0

    # Negative wind to 0
    temp_forz_def.loc[temp_forz_def["Ua"] < 0, "Ua"] = 0

    # RH limits
    temp_forz_def.loc[temp_forz_def["RH"] > 100, "RH"] = 100
    temp_forz_def.loc[temp_forz_def["RH"] < 0, "RH"] = 1

    return temp_forz_def


def model_forcing_wrt(forcing_df, wd_path, step=0):

    temp_forz_def = forcing_df.copy()
    temp_forz_def = stable_forcing(temp_forz_def)

    liquid_prec, solid_prec, rain_fr = met.pp_psychrometric(
        temp_forz_def["Ta"].values,
        temp_forz_def["RH"].values,
        temp_forz_def["Prec"].values,
        ret_fr=True,
    )
    temp_forz_def.insert(4, "PSUM_PH", rain_fr)

    temp_forz_def["Prec"] = temp_forz_def["Prec"] * cfg.dt
    temp_forz_def["RH"] = temp_forz_def["RH"] / 100

    firstdate = pd.Timestamp(
        year=int(temp_forz_def["year"].iloc[0]),
        month=int(temp_forz_def["month"].iloc[0]),
        day=int(temp_forz_def["day"].iloc[0]),
        hour=int(temp_forz_def["hours"].iloc[0]),
    )

    # Forcing gotta start at least two timesteps before:
    # the (.sno) restart has date: firstdate - dt, and
    # PSUM::ACCUMULATE needs an earlier date.
    # In a restart (e.g two seasons) SNOWPACK will simulate 
    # again the timestep from (.sno) but keeps precip = 0 to
    # avoid double-counting.
    for n_dt in (1, 2):
        prev_date = firstdate - pd.Timedelta(hours=n_dt * cfg.dt / 3600)

        temp_forz_def = pd.concat([temp_forz_def.iloc[[0]], temp_forz_def])

        temp_forz_def.iloc[
            0,
            temp_forz_def.columns.get_indexer(
                ["year", "month", "day", "hours", "Prec"]
            ),
        ] = [
            prev_date.year,
            prev_date.month,
            prev_date.day,
            prev_date.hour,
            0.0
        ]

    file_name = os.path.join(wd_path, "input", "justacell.smet")
    write_smet(temp_forz_def, file_name)

    if step == 0:  # unlike FSM2, SNOWPACK always needs an initial state:
        write_empty_smet(
            Path(os.path.join(wd_path, "input", "justacell.sno")),
            firstdate.strftime("%Y-%m-%dT%H:%M:%S"),
            soil_t0 = float(forcing_df["Tsoil0"].iloc[0]),
        )

    params = None

    write_nlst(wd_path, params, step)


def write_smet(
    df: pd.DataFrame,
    output_file: str | Path,
    station_id: str = "justacell",
    station_name: str = "justacell",
    latitude: float = 42.0,
    longitude: float = 0.0,
    altitude: float = 2000.0,
    timezone: float = 0.0,
) -> None:

    # timestamps as strings only once
    timestamps = pd.to_datetime(
        {
            "year": df["year"],
            "month": df["month"],
            "day": df["day"],
            "hour": df["hours"],
        }
    ).dt.strftime("%Y-%m-%dT%H:%M")

    # numpy is faster than iterating over pandas rows
    values = (
        df[["PSUM_PH", "SW", "LW", "Prec", "Ta", "RH", "Ua", "Ps"]]
        .fillna(-999)
        .to_numpy(dtype=np.float64)
    )

    header = (
        "SMET 1.1 ASCII\n\n"
        "[HEADER]\n"
        f"station_id = {station_id}\n"
        f"station_name = {station_name}\n"
        f"latitude = {latitude}\n"
        f"longitude = {longitude}\n"
        f"altitude = {altitude}\n"
        "nodata = -999\n"
        f"tz = {timezone}\n"
        "fields = timestamp PSUM_PH ISWR ILWR PSUM TA RH VW P\n"
        "[DATA]\n"
    )

    output_file = Path(output_file)

    with output_file.open("w", encoding="utf-8", buffering=1024 * 1024) as f:
        f.write(header)

        np.savetxt(
            f,
            np.column_stack((timestamps, values)),
            fmt=[
                "%s",  # timestamp
                "%.1f",  # PSUM_PH
                "%.1f",  # ISWR
                "%.2f",  # ILWR
                "%.1f",  # PSUM
                "%.2f",  # TA
                "%.1f",  # RH
                "%.2f",  # VW
                "%.2f",  # P
            ],
            delimiter=" ",
        )


def read_smet(filepath, variables=None):
    """
    Read a SMET 1.1 ASCII file into a pandas DataFrame.

    Values in the [DATA] section are corrected using the
    units_multiplier and units_offset values defined in the header:

        corrected_value = raw_value * multiplier + offset

    Parameters
    ----------
    filepath : str
        Path to the .smet file.
    variables : list[str], optional
        Variables to return. If None, all variables are returned.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing the SMET data.
    """

    fields = None
    multipliers = None
    offsets = None
    nodata = None

    # Read file and parse header
    with open(filepath, "r") as f:
        lines = f.readlines()

    for line in lines:
        stripped_line = line.strip()

        if not stripped_line or stripped_line.startswith("#"):
            continue

        if "=" not in stripped_line:
            continue

        key, value = stripped_line.split("=", 1)
        key = key.strip().lower()
        value = value.strip()

        if key == "fields":
            fields = value.split()

        elif key in {"units_multiplier", "multiplier"}:
            multipliers = [float(v) for v in value.split()]

        elif key in {"units_offset", "offset"}:
            offsets = [float(v) for v in value.split()]

        elif key == "nodata":
            nodata = float(value)

    if fields is None:
        raise ValueError("No 'fields' line found in SMET file.")

    # Find [DATA] section
    try:
        data_start = (
            next(
                i
                for i, line in enumerate(lines)
                if line.strip().upper() == "[DATA]"
            )
            + 1
        )
    except StopIteration:
        raise ValueError("No [DATA] section found in SMET file.")

    # Read data
    df = pd.read_csv(
        filepath,
        sep=r"\s+",
        skiprows=data_start,
        names=fields,
        comment="#",
    )

    # Use neutral values if multiplier or offset are not specified
    if multipliers is None:
        multipliers = [1.0] * len(fields)

    if offsets is None:
        offsets = [0.0] * len(fields)

    if len(multipliers) != len(fields):
        raise ValueError(
            "The number of multiplier values does not match the "
            f"number of fields: {len(multipliers)} != {len(fields)}"
        )

    if len(offsets) != len(fields):
        raise ValueError(
            "The number of offset values does not match the "
            f"number of fields: {len(offsets)} != {len(fields)}"
        )

    # Correct values from the [DATA] section
    for field, multiplier, offset in zip(fields, multipliers, offsets):

        # Timestamp and other non-numeric columns remain unchanged
        if not pd.api.types.is_numeric_dtype(df[field]):
            continue

        # Do not transform nodata values
        if nodata is not None:
            valid = df[field].notna() & df[field].ne(nodata)
        else:
            valid = df[field].notna()

        df.loc[valid, field] = df.loc[valid, field] * multiplier + offset

    # Convert timestamp
    """
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
    """

    # Select requested variables
    if variables is not None:
        missing = [var for var in variables if var not in df.columns]

        if missing:
            raise ValueError(
                f"Variables not found in SMET file: {missing}\n"
                f"Available variables: {list(df.columns)}"
            )

        df = df[variables]

    return df


def write_empty_smet(
    output_file: str | Path,
    profile_date: str | dt.datetime,
    soil_t0: float = 285.0,
) -> None:
    """
    Escribe un archivo SMET vacío con una fecha de perfil modificable.

    Parameters
    ----------
    output_file : str | Path
        Ruta del archivo SMET que se va a crear.

    profile_date : str | datetime
        Fecha del perfil. Puede proporcionarse como:
        - datetime
        - String con formato 'YYYY-MM-DDTHH:MM:SS'

    soil_t0 : float
        Initial temperature of the soil (K), the same in all layers
    """

    # With METAMORPHISM_MODEL = NIED, SNOWPACK writes the dsm column in its
    # restart (.sno) files, but reads it only with READ_DSM=TRUE. The initial
    # .sno needs that column too
    if cfg.METAMORPHISM_MODEL == "NIED":
        dsm_field, dsm_value = " dsm", " 0"
    else:
        dsm_field, dsm_value = "", ""

    if isinstance(profile_date, dt.datetime):
        profile_date = profile_date.strftime("%Y-%m-%dT%H:%M:%S")
    else:
        # expected format of the string
        profile_date = dt.datetime.strptime(
            profile_date,
            "%Y-%m-%dT%H:%M:%S",
        ).strftime("%Y-%m-%dT%H:%M:%S")

    # Soil layers (bottom to top) with the soil of FSM2 (FSM2.F90), from
    # the clay and sand fractions of constants.py
    fcly, fsnd = cnt.fcly, cnt.fsnd
    Vsat = 0.505 - 0.037 * fcly - 0.142 * fsnd  # porosity
    hcap_soil = (2.128 * fcly + 2.385 * fsnd) * 1e6 / (fcly + fsnd)  # J/K/m3
    rho_s = 2650.0  # density of the soil minerals (kg/m3)
    k_s = 1.16**fcly * 1.57 ** (1 - fcly)  # their conductivity (W/m/K)
    c_s = hcap_soil / ((1 - Vsat) * rho_s)  # same dry heat capacity as FSM2
    f_s = round(1 - Vsat, 4)
    f_w = round(SOIL_FSAT * Vsat, 4)
    f_v = round(1 - f_s - f_w, 4)
    soil = "".join(
        f"{profile_date} {dz:.3f} {soil_t0:.3f} 0.0000 {f_w:.4f} {f_v:.4f} "
        f"{f_s:.4f} {rho_s:.1f} {k_s:.4f} {c_s:.2f} "
        "10000 0.00 0.0 0.0 0 0.0 1 0 0" + dsm_value + "\n"
        for dz in SOIL_DZ[::-1]
    )

    header = f"""SMET 1.1 ASCII
[HEADER]
station_id       = justacell
station_name     = justacell
longitude        = 0.00
latitude         = 42.00
altitude         = 2000.0
nodata           = -999
tz               = 0.0
ProfileDate      = {profile_date}
HS_Last          = 0.0000
SlopeAngle       = 0.0
SlopeAzi         = 0.0
nSoilLayerData   = {len(SOIL_DZ)}
nSnowLayerData   = 0
SoilAlbedo       = 0.09
BareSoil_z0      = 0.200
CanopyHeight     = 0.00
CanopyLeafAreaIndex = 0.00
CanopyDirectThroughfall = 1.00
WindScalingFactor = 1.00
ErosionLevel     = 0
TimeCountDeltaHS = 0.000000
fields           = timestamp Layer_Thick  T  Vol_Frac_I  Vol_Frac_W  Vol_Frac_V  Vol_Frac_S Rho_S Conduc_S HeatCapac_S  rg  rb  dd  sp  mk mass_hoar ne CDot metamo {dsm_field}
[DATA]
"""

    Path(output_file).write_text(header + soil, encoding="utf-8")


def write_nlst(wd_path, params=None, step=None):

    if cfg.post_profile or cfg.run_smrt:
        write_profile = True
    else:
        write_profile = False

    # NIED: read back the dsm column of the restart (.sno), otherwise the soil is wrong
    read_dsm = "TRUE" if cfg.METAMORPHISM_MODEL == "NIED" else "FALSE"

    # SNOWPACK tstep (min); PSUM is re-accumulated over the same period (s)
    calc_step = cfg.snowpack_tstep
    psum_period = int(round(calc_step * 60))
    if psum_period <= 0 or cfg.dt % psum_period != 0:
        raise Exception(
            f"snowpack_tstep = {calc_step} min must divide the"
            "forcing "
            f"timestep dt = {cfg.dt} s exactly"
        )

    # one output per forcing time step (4.1666e-2 days with dt = 3600 s)
    out_days = "{:.6g}".format(4.1666e-2 * cfg.dt / 3600)

    content = f"""[General]
    BUFFER_SIZE = 370
    BUFF_BEFORE = 1.5
    BUFF_GRIDS = 10
    
    [Input]
    COORDSYS = CH1903
    TIME_ZONE = 0.00
    METEO = SMET
    METEOPATH = ./input
    METEOFILE1 = justacell
    SNOWFILE1 = justacell
    
    [InputEditing]
    ENABLE_TIMESERIES_EDITING = FALSE
    
    [Output]
    COORDSYS = CH1903
    TIME_ZONE = 1
    METEO\t= SMET
    METEOPATH = ./output
    WRITE_PROCESSED_METEO = FALSE
    EXPERIMENT = EXP
    SNOW_WRITE = TRUE
    SNOW = SMET
    SNOWPATH = RESTARTDATA
    SNOW_DAYS_BETWEEN = 9999.000000
    FIRST_BACKUP = 9999.000000
    PROF_WRITE = {write_profile}
    PROF_DAYS_BETWEEN = {out_days}
    TS_WRITE = TRUE
    TS_FORMAT = SMET
    ACDD_WRITE = FALSE
    TS_START = 0
    TS_DAYS_BETWEEN = {out_days}
    AVGSUM_TIME_SERIES = TRUE
    CUMSUM_MASS = FALSE
    PRECIP_RATES = FALSE
    OUT_CANOPY = FALSE
    OUT_HAZ = FALSE
    OUT_SOILEB = FALSE
    OUT_HEAT = FALSE
    OUT_T = FALSE
    OUT_LW = FALSE
    OUT_SW = TRUE
    OUT_MASS = TRUE
    OUT_METEO = TRUE
    OUT_STAB = FALSE
    
    [Snowpack]
    CALCULATION_STEP_LENGTH = {calc_step:.3f}
    ROUGHNESS_LENGTH = 0.001
    HEIGHT_OF_METEO_VALUES = 2.0
    HEIGHT_OF_WIND_VALUE = 10.0
    ENFORCE_MEASURED_SNOW_HEIGHTS = FALSE
    SW_MODE = INCOMING
    ATMOSPHERIC_STABILITY = {cfg.ATMOSPHERIC_STABILITY}
    CANOPY = FALSE
    MEAS_TSS = FALSE
    CHANGE_BC = FALSE
    SNP_SOIL = TRUE
    SOIL_FLUX = TRUE
    GEO_HEAT = 0.0
    
    [SnowpackAdvanced]
    FIXED_POSITIONS = 0.25 0.5 1.0 -0.25 -0.10
    SNOW_EROSION = {cfg.SNOW_EROSION}
    HN_DENSITY_PARAMETERIZATION = {cfg.HN_DENSITY_PARAMETERIZATION}
    VISCOSITY_MODEL = {cfg.VISCOSITY_MODEL}
    METAMORPHISM_MODEL = {cfg.METAMORPHISM_MODEL}
    READ_DSM = {read_dsm}
    ALBEDO_PARAMETERIZATION = {cfg.ALBEDO_PARAMETERIZATION}
    WATERTRANSPORTMODEL_SNOW = {cfg.WATERTRANSPORTMODEL_SNOW}
    WATERTRANSPORTMODEL_SOIL = {cfg.WATERTRANSPORTMODEL_SOIL}
    SOIL_EVAP_MODEL = {cfg.SOIL_EVAP_MODEL}
    COMBINE_ELEMENTS = TRUE
    REDUCE_N_ELEMENTS = TRUE
    HEIGHT_NEW_ELEM = 0.03
    MINIMUM_L_ELEMENT = 0.02

    [Interpolations1D]
    PSUM::resample = accumulate
    PSUM::accumulate::period = {psum_period}
    """
    filename = Path(os.path.join(wd_path, "io_justacell.ini"))
    with open(filename, "w") as f:
        f.write(content)


def read_snowpack_profile(filename, variables, rename=None):
    """
    Read a SNOWPACK .pro profile into a DataFrame.

    Parameters
    ----------
    filename : str
        Ruta al fichero .pro.

    variables : list
        Variables a extraer. Puede contener códigos ('0502')
        o nombres ('element density').

    rename : dict, optional
        Diccionario para renombrar variables.
        Ejemplo:
        {
            "0502": "density",
            "0503": "temperature"
        }

    Returns
    -------
    pd.DataFrame
        Índice temporal y columnas variable_capa.
    """

    if rename is None:
        rename = {}

    # ------------------------------------------------------------------
    # header: map code -> description
    # ------------------------------------------------------------------
    code_to_name = {}

    with open(filename, "r") as f:

        in_header = False

        for line in f:

            line = line.strip()

            if line == "[HEADER]":
                in_header = True
                continue

            if line == "[DATA]":
                break

            if not in_header:
                continue

            parts = line.split(",", 2)

            if len(parts) < 3:
                continue

            code = parts[0]
            description = parts[2]

            code_to_name[code] = description

    # ------------------------------------------------------------------
    # the requested variables
    # ------------------------------------------------------------------
    variable_codes = []

    for var in variables:

        if var in code_to_name:
            variable_codes.append(var)
            continue

        matches = [
            code
            for code, desc in code_to_name.items()
            if var.lower() in desc.lower()
        ]

        if len(matches) == 0:
            raise ValueError(f"No encuentro variable '{var}'")

        variable_codes.append(matches[0])

    variable_codes = list(dict.fromkeys(variable_codes))

    # ------------------------------------------------------------------
    # Crear nombres finales
    # ------------------------------------------------------------------
    code_to_output_name = {}

    for code in variable_codes:

        if code in rename:
            code_to_output_name[code] = rename[code]
        else:
            code_to_output_name[code] = code

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    stamps = []  # timestamp strings, parsed all at once
    steps = []  # per timestep: {code: list of value strings}
    columns = []  # (code, layer) in order of first appearance
    n_seen = dict.fromkeys(variable_codes, 0)  # layers seen per code

    with open(filename, "r") as f:

        for line in f:
            if line.strip() == "[DATA]":
                break

        current_data = None

        for line in f:
            parts = line.strip().split(",")
            code = parts[0]

            # Nuevo timestep
            if code == "0500":

                stamps.append(parts[1])
                current_data = {}
                steps.append(current_data)
                continue

            if current_data is None or code not in n_seen:
                continue

            if len(parts) < 3:
                continue

            values = parts[2:2 + int(parts[1])]
            current_data[code] = values

            for i in range(n_seen[code], len(values)):
                columns.append((code, i))
            n_seen[code] = max(n_seen[code], len(values))

    # (n timesteps x n layers) array per variable, NaN where a timestep has
    # fewer layers
    data = {}
    for code in variable_codes:
        arr = np.full((len(steps), n_seen[code]), np.nan)
        for t, step in enumerate(steps):
            values = step.get(code)
            if values:
                arr[t, : len(values)] = np.asarray(values, dtype=float)
        data[code] = arr

    df = pd.DataFrame(
        {
            f"{code_to_output_name[code]}_layer{i + 1}": data[code][:, i]
            for code, i in columns
        },
        index=pd.DatetimeIndex(
            pd.to_datetime(stamps, format="%d.%m.%Y %H:%M:%S"),
            name="timestamp",
        ),
    )

    return df


def profile_to_subdomains(
    df,
    n_subdomains=3,
    thickness_prefix="Dsnw",
    # stats=("mean", "min", "max"),
):
    """
    Convierte perfiles SNOWPACK en un conjunto fijo de features.

    Parameters
    ----------
    df : DataFrame
        DataFrame generado a partir del perfil.
    n_subdomains : int
        Número de subdominios verticales.
    thickness_prefix : str
        Variable que contiene el espesor de capa.
    stats : iterable

    Returns
    -------
    DataFrame
    """

    # ------------------------
    # identificar variables
    # ------------------------

    layer_pattern = re.compile(r"(.+)_layer(\d+)")

    variables = sorted(
        {m.group(1) for col in df.columns if (m := layer_pattern.match(col))}
    )

    def layer_num(c):
        return int(c.split("layer")[-1])

    thickness_cols = sorted(
        df.filter(regex=rf"^{thickness_prefix}_layer\d+$").columns,
        key=layer_num,
    )
    var_cols = {
        var: sorted(
            df.filter(regex=rf"^{var}_layer\d+$").columns, key=layer_num
        )
        for var in variables
    }

    # variables.discard(thickness_prefix)

    # numpy arrays instead of df.iterrows() and per-row pandas selections
    # (same operations and sums, much faster)
    thickness_all = df[thickness_cols].to_numpy(dtype=float)
    vals_all = {
        var: df[var_cols[var]].to_numpy(dtype=float) for var in variables
    }

    outputs = []

    for i in range(len(df)):

        out = {}

        thickness = thickness_all[i]
        thickness = thickness[np.isfinite(thickness)]
        n = len(thickness)

        # no layers / no snow -> row of NaNs
        if n == 0 or thickness[-1] <= 0:
            outputs.append(out)
            continue

        hs = thickness[-1]
        bottom = np.concatenate(([0.0], thickness[:-1]))
        bounds = np.linspace(0, hs, n_subdomains + 1)

        # ----------------------------------
        # recorrer variables
        # ----------------------------------

        for var in variables:

            vals = vals_all[var][i][:n]
            m = len(vals)  # layers with values
            t, b = thickness[:m], bottom[:m]
            dz = t - b
            valid = ~np.isnan(vals)

            # overlap of each layer (columns) with each subdomain (rows)
            overlap = np.minimum(t, bounds[1:, None]) - np.maximum(
                b, bounds[:-1, None]
            )

            for j in range(n_subdomains):

                sel = valid & (overlap[j] > 1e-9)

                if sel.any():
                    out[f"{var}_sub{j+1}"] = np.sum(
                        vals[sel] * (overlap[j][sel] / dz[sel])
                    )

        outputs.append(out)

    return pd.DataFrame(outputs, index=df.index)


def drop_soil(df, height="Dsnw", snow_only=()):
    """
    Remove the soil from a profile of read_snowpack_profile. Below the snow,
    the height has n_soil + 1 values (bottom of the soil and top of each soil
    element) and the other variables n_soil values, except the snow only
    variables of the .pro (e.g. grain size, 0535), given in snow_only. The
    snow layers are renumbered from 1, as without soil.
    """
    n_soil = len(SOIL_DZ)
    layer_pattern = re.compile(r"(.+)_layer(\d+)$")
    drop, rename = [], {}
    for col in df.columns:
        m = layer_pattern.match(col)
        if m is None or m.group(1) in snow_only:
            continue
        k = int(m.group(2)) - n_soil - (m.group(1) == height)
        if k < 1:
            drop.append(col)
        else:
            rename[col] = f"{m.group(1)}_layer{k}"

    return df.drop(columns=drop).rename(columns=rename)


def model_read_output(wd_path, step, read_dump=True):
    """
    Read snowpack outputs and return it in a dataframe

    Parameters:

    wd_path : str
        Location of snowpack outputs

    """
    directory = os.path.join(wd_path, "output/")
    directory = Path(directory)

    files = list(directory.glob("*.smet"))

    if len(files) > 1:
        raise Exception("Too many .smet files in output")

    state = read_smet(files[0], variables=["HS_mod", "SWE"])
    # Traslate into MuSA (vars and units)
    state.columns = ["snd", "SWE"]
    if cfg.DAsord:  # time of each row, for the second order variables
        stamps = pd.to_datetime(
            read_smet(files[0], variables=["timestamp"])["timestamp"]
        )

    # the .pro is read once, with the variables of both post_profile and
    # run_smrt
    pro_vars = {}
    if cfg.post_profile or cfg.run_smrt:
        pro_vars.update({
            "0501": "Dsnw",  # height (cm)
            "0502": "rhosnw",  # density (kg m-3)
        })
    if cfg.run_smrt:
        pro_vars.update({
            "0503": "Tsnow",  # Temp (C)
            "0506": "lWE",  # liquid water content by volume (%)
            "0535": "Rgrnm",  # optical equivalent grain size (mm)
        })
    if pro_vars:

        file_pro = list(directory.glob("*.pro"))
        profile = read_snowpack_profile(
            file_pro[0], variables=list(pro_vars), rename=pro_vars
        )

    if cfg.post_profile:
        df = profile.filter(regex=r"^(Dsnw|rhosnw)_layer")
        df = drop_soil(df)

        D = df.filter(regex=r"^Dsnw_layer") / 100
        # thickness of each layer
        thick = D.diff(axis=1)

        # the first layer starts at the ground (no snow layer at all if there
        # is no snow in the whole run, e.g. a summer window of PF/EnKF)
        if D.shape[1] > 0:
            thick.iloc[:, 0] = D.iloc[:, 0]
        rho = df.filter(regex=r"^rhosnw_layer")

        SWE = pd.DataFrame(
            thick.to_numpy() * rho.to_numpy(),
            index=D.index,
            columns=[f"SWE_layer{i}" for i in range(1, D.shape[1] + 1)],
        )

        df = pd.concat([D, SWE], axis=1)

        domains = profile_to_subdomains(df, n_subdomains=cfg.pro_domains)
        domains = domains.drop(columns=domains.filter(regex="Dsnw").columns)

        # Si no snow, SWE = 0 (all the subdomains, also without snow in the
        # whole run)
        domains = domains.reindex(
            columns=[f"SWE_sub{i}" for i in range(1, cfg.pro_domains + 1)]
        ).fillna(0)

        state = pd.concat(
            [state.reset_index(drop=True), domains.reset_index(drop=True)],
            axis=1,
        )

    if cfg.run_smrt:

        df = profile
        # units, all columns at once: assigning each variable splitted
        # the DataFrame in one block per column (PerformanceWarning).
        # variable: (factor, offset); SI: value * factor + offset
        # !! Has to be modified if reading more variables from .pro files
        units = {
            "Dsnw": (1 / 100, 0.0),  # cm -> m
            "rhosnw": (1.0, 0.0),  # kg m-3
            "Tsnow": (1.0, 273.15),  # C -> K
            "lWE": (1 / 100, 0.0),  # % -> fraction
            "Rgrnm": (1 / 2000, 0.0),  # grain size (mm) -> radius (m)
        }

        var = df.columns.str.replace(r"_layer\d+$", "", regex=True)
        factor = np.array([units[v][0] for v in var])
        offset = np.array([units[v][1] for v in var])
        df = df * factor + offset

        # temperature of the top soil element (K), for the SMRT substrate
        df["Tsoil1"] = df[f"Tsnow_layer{len(SOIL_DZ)}"]
        df = drop_soil(df, snow_only=("Rgrnm",))

        state = pd.concat(
            [state.reset_index(drop=True), df.reset_index(drop=True)], axis=1
        )
    # after the first window, drop the overlapping first row
    if step > 0:
        state = state.iloc[1:]
    # add optional variables
    if cfg.DAsord:
        stamps = stamps.iloc[len(stamps) - len(state):]  # same rows
        state = ifn.second_order(
            state,
            stamps.dt.year,
            stamps.dt.month,
            stamps.dt.day,
            stamps.dt.hour,
        )

    if read_dump:
        directory = os.path.join(wd_path, "RESTARTDATA/")
        directory = Path(directory)
        files = list(directory.glob("*.sno"))
        if len(files) > 1:
            raise Exception("Too many .sno (restart) files in output")

        with open(files[0], "r") as f:
            dump = f.readlines()

    # Clean Directories
    folder = Path(os.path.join(wd_path, "output/"))
    for f in folder.iterdir():
        if f.is_file():
            f.unlink()

    folder = Path(os.path.join(wd_path, "RESTARTDATA/"))
    for f in folder.iterdir():
        if f.is_file():
            f.unlink()

    folder = Path(os.path.join(wd_path, "input/"))
    for f in folder.iterdir():
        if f.is_file():
            f.unlink()

    if read_dump:
        return state, dump
    else:
        return state


def write_dump(dump, wd_path):

    file_name = os.path.join(wd_path, "input", "justacell.sno")

    with open(file_name, "w") as f:

        f.writelines(dump)


def get_last_date_smet(filename):
    with open(filename, "rb") as f:
        f.seek(0, 2)  # final del archivo

        pos = f.tell() - 1
        line = b""

        while pos >= 0:
            f.seek(pos)
            char = f.read(1)

            if char == b"\n" and line:
                break

            line = char + line
            pos -= 1

    timestamp = line.decode().strip().split()[0]
    return pd.to_datetime(timestamp)


def model_run(wd_path):
    """
    Just run FSM in a directory

    Parameters:

    fsm_path : str
        Location of FSM binary

    Returns:

    [None]

    """

    file_name = os.path.join(wd_path, "io_justacell.ini")
    end_date = get_last_date_smet(
        os.path.join(wd_path, "input", "justacell.smet")
    )

    try:
        subprocess.run(
            [
                "snowpack",
                "-c",
                file_name,
                "-e",
                end_date.strftime("%Y-%m-%dT%H:%M"),
            ],
            cwd=wd_path,  # working directory
            capture_output=True,
            text=True,
            check=True,
        )

    except subprocess.CalledProcessError as e:
        raise Exception(
            f"Snowpack terminó con código {e.returncode}\n\n"
            f"STDERR:\n{e.stderr}\n\n"
            f"STDOUT:\n{e.stdout}"
        )

    except Exception as e:
        raise Exception(f"Error al ejecutar Snowpack: {e}")
