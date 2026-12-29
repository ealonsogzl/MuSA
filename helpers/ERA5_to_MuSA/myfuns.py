#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
My functions

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""
import datetime as dt
import os
import tempfile
import zipfile

import pandas as pd
import numpy as np
import netCDF4 as nc4


# Variables of ERA5-Land: name in the request and in the files of the CDS
ERA5_VARIABLES = {
    "2m_temperature": "t2m",
    "2m_dewpoint_temperature": "d2m",
    "surface_solar_radiation_downwards": "ssrd",
    "surface_thermal_radiation_downwards": "strd",
    "total_precipitation": "tp",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "surface_pressure": "sp",
}


def fromCDS_to_df(client, lon, lat, i_date, f_date):
    """
    Hourly ERA5-Land data of the grid point nearest to lon, lat. In this
    dataset radiation and precipitation are the totals of the previous hour,
    not accumulated from the beginning of the day.
    """
    # f_date is exclusive, but the last day of the request is not
    hours = pd.date_range(i_date, f_date, freq="h", inclusive="left")
    request = {
        "variable": list(ERA5_VARIABLES),
        "location": {"longitude": lon, "latitude": lat},
        "date": ["{:%Y-%m-%d}/{:%Y-%m-%d}".format(hours[0], hours[-1])],
        "data_format": "netcdf",
    }

    era5df = pd.DataFrame(index=hours)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "era5.zip")
        client.retrieve("reanalysis-era5-land-timeseries", request, path)

        with zipfile.ZipFile(path) as files:  # some variables in each file
            for name in files.namelist():
                with nc4.Dataset(name, memory=files.read(name)) as ds:
                    time = ds.variables["valid_time"]
                    time = nc4.num2date(time[:], time.units,
                                        only_use_cftime_datetimes=False)
                    for var, short in ERA5_VARIABLES.items():
                        if short in ds.variables:
                            values = np.ma.filled(ds.variables[short][:],
                                                  np.nan)
                            era5df[var] = pd.Series(values, index=time)

    if era5df.reindex(columns=ERA5_VARIABLES).isna().any(axis=None):
        raise Exception("ERA5-Land does not have all the hours from {} to {} "
                        "in lon = {}, lat = {} (is it in the sea, or are the "
                        "dates too recent?)".format(i_date, f_date, lon, lat))

    return era5df


def format_forz(era5df):

    tidy_df = era5df.copy()

    # Shortwave
    # To W
    tidy_df['SW_flux'] = tidy_df['surface_solar_radiation_downwards']/3600
    # Remove negative noise
    tidy_df['SW_flux'] = tidy_df['SW_flux'].clip(lower=0)

    # Longwave
    # To W
    tidy_df['LW_flux'] = tidy_df['surface_thermal_radiation_downwards']/3600
    # Remove negative noise
    tidy_df['LW_flux'] = tidy_df['LW_flux'].clip(lower=0)

    # RH
    TD = tidy_df['2m_dewpoint_temperature'] - 273.15
    T = tidy_df['2m_temperature'] - 273.15
    tidy_df['RH'] = 100 * (np.exp((17.625 * TD) / (243.04 + TD)) /
                           np.exp((17.625 * T) / (243.04 + T)))
    # Force bounds
    tidy_df['RH'] = tidy_df['RH'].clip(lower=0, upper=100)

    # Wind
    U = tidy_df['10m_u_component_of_wind']
    V = tidy_df['10m_v_component_of_wind']
    tidy_df['Wind'] = np.sqrt(U**2 + V**2)

    # Precipitation
    tidy_df['PRECC'] = tidy_df['total_precipitation']*1000/3600
    tidy_df['PRECC'] = tidy_df['PRECC'].clip(lower=0)

    # remove old columns
    del tidy_df['surface_solar_radiation_downwards']
    del tidy_df['surface_thermal_radiation_downwards']
    del tidy_df['2m_dewpoint_temperature']
    del tidy_df['10m_u_component_of_wind']
    del tidy_df['10m_v_component_of_wind']
    del tidy_df['total_precipitation']

    return tidy_df


def init_netcdf(nc_name, era_lon, era_lat, i_date, f_date):
    lon = range(len(era_lon))
    lat = 0

    # Create ncdf
    f = nc4.Dataset(nc_name, 'w', format='NETCDF4')

    # create dimensions (spatial are fake)
    f.createDimension('lon', len(lon))
    f.createDimension('lat', 1)
    f.createDimension('time', None)

    # create dim vars
    longitude = f.createVariable('Lon', 'f4', 'lon')
    longitude.units = 'number of points'
    longitude.long_name = 'longitude'

    latitude = f.createVariable('Lat', 'f4', 'lat')
    latitude.units = 'Just one'
    latitude.long_name = 'latitude'

    time = f.createVariable('time', np.float64, ('time',))
    time.units = 'hours since 1900-01-01'
    time.long_name = 'time'

    # calculate number of hours
    sdate = dt.datetime.strptime(i_date, "%Y-%m-%d")
    edate = dt.datetime.strptime(f_date, "%Y-%m-%d")

    hour_since = (sdate - dt.datetime.strptime
                  ('1900-01-01', "%Y-%m-%d")).total_seconds()/3600
    hour_until = (edate - dt.datetime.strptime
                  ('1900-01-01', "%Y-%m-%d")).total_seconds()/3600

    hours_era = range(int(hour_since), int(hour_until))

    # add dim values
    longitude[:] = lon
    latitude[:] = lat
    time[:] = np.asarray(hours_era)

    f.description = "Forcing for MuSA from ERA5-Land (CDS)"

    # Create met vars
    sw = f.createVariable('SW', 'f4', ('time', 'lat', 'lon'))
    sw.long_name = 'surface_solar_radiation_downwards_hourly'
    sw.units = 'W/m2'
    lw = f.createVariable('LW', 'f4', ('time', 'lat', 'lon'))
    lw.long_name = 'surface_thermal_radiation_downwards_hourly'
    lw.units = 'W/m2'
    precc = f.createVariable('PRECC', 'f4', ('time', 'lat', 'lon'))
    precc.long_name = 'precipitation_flux_hourly'
    precc.units = 'kg/m2s'
    press = f.createVariable('PRESS', 'f4', ('time', 'lat', 'lon'))
    press.long_name = 'surface_pressure'
    press.units = 'Pa'
    rh = f.createVariable('RH', 'f4', ('time', 'lat', 'lon'))
    rh.long_name = 'relative_humidity'
    rh.units = '-'
    temp = f.createVariable('TEMP', 'f4', ('time', 'lat', 'lon'))
    temp.long_name = 'temperature'
    temp.units = 'K'
    ua = f.createVariable('UA', 'f4', ('time', 'lat', 'lon'))
    ua.long_name = 'wind_speed'
    ua.units = 'm/s2'

    f.close()


def store_era_nc(nc_name, MuSA_era5, n):

    f = nc4.Dataset(nc_name, "r+")
    f.variables["SW"][:, 0, n] = MuSA_era5['SW_flux']
    f.variables["LW"][:, 0, n] = MuSA_era5['LW_flux']
    f.variables["PRECC"][:, 0, n] = MuSA_era5['PRECC']
    f.variables["PRESS"][:, 0, n] = MuSA_era5['surface_pressure']
    f.variables["RH"][:, 0, n] = MuSA_era5['RH']
    f.variables["TEMP"][:, 0, n] = MuSA_era5['2m_temperature']
    f.variables["UA"][:, 0, n] = MuSA_era5['Wind']
    f.close()
