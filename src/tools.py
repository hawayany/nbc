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


def transect_angle_from_lonlat(lon, lat, obs_dim="obs"):
    """Return the transect angle in radians, measured counterclockwise from east.

    The angle is computed from the first and last points along the transect.
    A local equirectangular approximation is used so longitude is scaled by
    cos(mean latitude).
    """
    lon_start = lon.isel({obs_dim: 0})
    lon_end = lon.isel({obs_dim: -1})
    lat_start = lat.isel({obs_dim: 0})
    lat_end = lat.isel({obs_dim: -1})

    lon_start = np.deg2rad(lon_start)
    lon_end = np.deg2rad(lon_end)
    lat_start = np.deg2rad(lat_start)
    lat_end = np.deg2rad(lat_end)

    mean_lat = 0.5 * (lat_start + lat_end)
    dx = (lon_end - lon_start) * np.cos(mean_lat)
    dy = lat_end - lat_start

    return np.arctan2(dy, dx)


def rotate_uv_complex(uo, vo, angle):
    """Rotate east/north velocity components into along/cross coordinates.

    The rotation uses complex numbers:
    (uo + i vo) * exp(-i angle)

    where angle is the transect angle measured counterclockwise from east.
    The real part is the along-transect component and the imaginary part is the
    cross-transect component.
    """
    velocity = uo + 1j * vo
    rotated = velocity * np.exp(-1j * angle)

    along = np.real(rotated)
    cross = np.imag(rotated)

    return along, cross


def rotate_uv_to_transect(uo, vo, lon, lat, obs_dim="obs"):
    """Convenience wrapper that derives the transect angle from lon/lat."""
    angle = transect_angle_from_lonlat(lon, lat, obs_dim=obs_dim)
    return rotate_uv_complex(uo, vo, angle)