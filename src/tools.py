import numpy as np
import xarray as xr

def create_segment_coords(lon_start, lat_start, lon_end, lat_end, resolution=1 / 12):
    """Create evenly spaced lon/lat DataArray along a segment.

    The spacing between points will be <= resolution (degrees). Returns a tuple
    (lon, lat) where each is an xarray.DataArray with dim "obs".
    """
    if resolution <= 0:
        raise ValueError("resolution must be positive")

    d_lon = abs(lon_end - lon_start)
    d_lat = abs(lat_end - lat_start)

    # number of steps so that spacing <= resolution
    n_steps = int(np.ceil(max(d_lon, d_lat) / resolution))
    n_steps = max(n_steps, 1)

    t = np.linspace(0, 1, n_steps + 1)

    lon_values = lon_start + t * (lon_end - lon_start)
    lat_values = lat_start + t * (lat_end - lat_start)

    lon = xr.DataArray(lon_values, dims="obs", name="longitude")
    lat = xr.DataArray(lat_values, dims="obs", name="latitude")

    return lon, lat