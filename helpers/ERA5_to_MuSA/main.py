#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Small application to download data from ERA5-Land ready to be used by MuSA,
from the Copernicus Climate Data Store (CDS). To use it you need the official
API (pip install "cdsapi>=0.7.7"), your key in ~/.cdsapirc and to accept the
licence of the dataset in its web page:
https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-timeseries

It creates a flat netcdf. Dimensions: (time x 1 x number of locations)

Author: Esteban Alonso González - alonsoe@ipe.csic.es
"""
import cdsapi
import myfuns as myf

# forcing name
nc_name = "MuSA_forz.nc"

# Initial date of interest (inclusive).
i_date = "2015-01-16"

# Final date of interest (exclusive).
f_date = "2017-01-16"

# Define the locations of interest in degrees.
era_lon = [100.233]
era_lat = [64.266]


###
# ------- Hopefully it will not be necessary to touch under this line ------- #
###

# Check if same n of lat & lon
if len(era_lon) != len(era_lat):
    raise Exception('check coordinates')

# Create netcdf
myf.init_netcdf(nc_name, era_lon, era_lat, i_date, f_date)

# Initialize the library.
client = cdsapi.Client()

# Loop over coordinates (the CDS asks not to send requests in parallel)
for n in range(len(era_lon)):

    print("Solving cell: " + str(n+1)+" of " + str(len(era_lon)))

    # get pandas df from the CDS
    era5df = myf.fromCDS_to_df(client, era_lon[n], era_lat[n], i_date, f_date)

    # prepare columns for MuSA
    MuSA_era5 = myf.format_forz(era5df)

    myf.store_era_nc(nc_name, MuSA_era5, n)
