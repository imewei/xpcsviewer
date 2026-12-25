# tests/unit/simplemask/_result_files.py
import h5py
import numpy as np

from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

GEOM_6X7 = {
    "bcx": 3.0,
    "bcy": 2.5,
    "det_dist": 5000.0,
    "pix_dim": 0.075,
    "energy": 10.0,
}  # mm; 5 m and 75 um
ENTRY_PATHS = {  # SM xpcs_result.py:25-31, the fallback group
    "beam_center_x": "/entry/instrument/detector_1/beam_center_x",
    "beam_center_y": "/entry/instrument/detector_1/beam_center_y",
    "energy": "/entry/instrument/incident_beam/incident_energy",
    "detector_distance": "/entry/instrument/detector_1/distance",
    "pixel_size": "/entry/instrument/detector_1/x_pixel_size",
}


def make_result_h5(
    tmp_path,
    *,
    name="result.h5",
    minimal=False,
    drop=None,
    image_shape=(1, 6, 7),
    pixel_size=75e-6,
    units=None,
    mask=None,
    layout_version=None,
    maps=True,
    geometry="qmap",
    fallback=False,
    swing=None,
    static_shape=None,
    mapping_minus_one=False,
    map_units_mismatch=False,
):
    """Return the path of a result file. geometry="entry" writes the scalars only under /entry/instrument,
    fallback=True under both; swing=(h, v) writes the two swing attrs on /xpcs/qmap; units=(pixel_size_unit,
    distance_unit) writes unit attrs; static_shape, mapping_minus_one, map_units_mismatch and layout_version
    each corrupt the partition in one way."""
    kernel = SimpleMaskKernel()
    kernel.read_data(np.full((6, 7), 10.0), dict(GEOM_6X7))
    part = kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    distance = 5000.0 if units and units[1] == "mm" else 5.0
    scalars = {
        "beam_center_x": 3.0,
        "beam_center_y": 2.5,
        "energy": 10.0,
        "detector_distance": distance,
        "pixel_size": pixel_size,
    }
    skip = set(scalars) | ({"blemish", "source_file"} if minimal else set())
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        f["/xpcs/temporal_mean/scattering_2d"] = np.full(image_shape, 10.0)
        g = f.require_group("/xpcs/qmap")
        if geometry == "qmap" or fallback:
            for key, val in scalars.items():
                if key != drop:
                    g[key] = val
            if units:
                g["pixel_size"].attrs["unit"], g["detector_distance"].attrs["unit"] = (
                    units
                )
        if geometry == "entry" or fallback:
            for key, val in scalars.items():
                f[ENTRY_PATHS[key]] = val
        if swing is not None:
            g.attrs.update(
                swing_angle_horizontal=swing[0], swing_angle_vertical=swing[1]
            )
        if layout_version is not None:
            g.attrs["layout_version"] = layout_version
        for key, val in part.items() if maps else ():
            if key in skip or key == drop:
                continue
            if key == "mask":
                val = np.ones((6, 7), np.uint8) if mask is None else mask
            elif key == "static_roi_map" and static_shape:
                val = np.asarray(val)[: static_shape[0]]
            elif key == "dynamic_index_mapping" and mapping_minus_one:
                val = np.r_[-1, np.asarray(val)[1:]]
            g[key] = val
            if "_v_list_dim" in key:
                dim = int(key[-1])
                unit = (
                    "bogus"
                    if map_units_mismatch and key == "dynamic_v_list_dim0"
                    else part["map_units"][dim]
                )
                g[key].attrs.update(
                    unit=unit, name=part["map_names"][dim], size=np.asarray(val).size
                )
    return str(path)


def embedded(src, tmp_path, name="result.h5"):
    """Copy the /qmap group of a partition file to /xpcs/qmap of a result-like file."""
    out = tmp_path / name
    with h5py.File(src, "r") as f, h5py.File(out, "w") as g:
        f.copy("qmap", g.create_group("xpcs"), name="qmap")
    return out


def embed_partition_as_result(kernel, tmp_path):
    """Save the kernel's partition, then copy that /qmap group to /xpcs/qmap of a result file."""
    partition_path = tmp_path / "partition.h5"
    kernel.save_partition(str(partition_path))
    result_path = embedded(partition_path, tmp_path, "embedded.h5")
    with h5py.File(result_path, "r+") as f:
        f["/xpcs/temporal_mean/scattering_2d"] = kernel.detector_image[None]
    return str(result_path), str(partition_path)
