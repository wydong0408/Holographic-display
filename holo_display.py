import numpy as np
import torch
from PIL import Image

from hologram_synthesis import (
    compute_effective_slm_resolution,
    generate_subhologram_coordinates,
    interpolate_phase_coefficients_2D,
    synthesize_complex_hologram_2D,
    interpolate_phase_coefficients_3D,
    synthesize_complex_hologram_3D,
)

def Holo_display_2D(
    ampl_path,
    phase_coeffs_path,
    num_sampled_sub_x,
    num_sampled_sub_y,
    sub_width_px,
    sub_height_px,
    max_slm_width_px,
    max_slm_height_px,
    pixel_pitch_mm,
    wavelength_mm,
    *,
    spatial_method="cubic",
    image_channel=2,
    interp_dtype=np.float32,
    dtype=torch.float32,
    device=None,
):
    """Generate a complex hologram for a 2D amplitude map."""

    sampled_phase_coeffs = np.load(phase_coeffs_path)

    with Image.open(ampl_path) as image:
        ampl = np.asarray(image)

    if ampl.ndim == 3:
        ampl = ampl[:, :, image_channel]

    ampl_map = ampl.astype(np.float32)
    ampl_max = ampl_map.max()

    if ampl_max <= 0:
        raise ValueError("The amplitude image must contain at least one positive value.")

    ampl_map /= ampl_max

    eff_slm_width_px, eff_slm_height_px = compute_effective_slm_resolution(
        num_sampled_sub_x,
        num_sampled_sub_y,
        sub_width_px,
        sub_height_px,
        max_slm_width_px,
        max_slm_height_px,
    )

    x_grid_mm, y_grid_mm = generate_subhologram_coordinates(
        sub_width_px,
        sub_height_px,
        pixel_pitch_mm,
    )

    interp_phase_coeffs = interpolate_phase_coefficients_2D(
        sampled_phase_coeffs,
        sub_width_px,
        sub_height_px,
        eff_slm_width_px,
        eff_slm_height_px,
        spatial_method=spatial_method,
        dtype=interp_dtype,
    )

    holo = synthesize_complex_hologram_2D(
        ampl_map,
        interp_phase_coeffs,
        x_grid_mm,
        y_grid_mm,
        wavelength_mm,
        dtype=dtype,
        device=device,
    )

    return holo

def Holo_display_3D(
    ampl_path,
    depth_map_path,
    phase_coeffs_path,
    sampled_diopters,
    num_sampled_sub_x,
    num_sampled_sub_y,
    sub_width_px,
    sub_height_px,
    max_slm_width_px,
    max_slm_height_px,
    pixel_pitch_mm,
    wavelength_mm,
    *,
    num_diopter_levels=256,
    spatial_method="cubic",
    diopter_method="pchip",
    image_channel=2,
    interp_dtype=np.float32,
    dtype=torch.float32,
    device=None,
):
    """Generate a complex hologram for the amplitude and depth maps."""

    sampled_phase_coeffs = np.load(phase_coeffs_path)

    with Image.open(ampl_path) as image:
        ampl = np.asarray(image)

    with Image.open(depth_map_path) as image:
        depth_map = np.asarray(image)

    if ampl.ndim == 3:
        ampl = ampl[:, :, image_channel]

    if depth_map.ndim == 3:
        depth_map = depth_map[:, :, image_channel]

    ampl_map = ampl.astype(np.float32)
    ampl_max = ampl_map.max()

    if ampl_max <= 0:
        raise ValueError("The amplitude image must contain at least one positive value.")

    ampl_map /= ampl_max
    depth_map = depth_map.astype(np.int64)

    if ampl_map.shape != depth_map.shape:
        raise ValueError("The amplitude map and depth map must have the same shape.")

    if depth_map.min() < 0 or depth_map.max() >= num_diopter_levels:
        raise ValueError(f"The depth-map indices must lie within [0, {num_diopter_levels - 1}].")

    eff_slm_width_px, eff_slm_height_px = compute_effective_slm_resolution(
        num_sampled_sub_x,
        num_sampled_sub_y,
        sub_width_px,
        sub_height_px,
        max_slm_width_px,
        max_slm_height_px,
    )

    x_grid_mm, y_grid_mm = generate_subhologram_coordinates(
        sub_width_px,
        sub_height_px,
        pixel_pitch_mm,
    )

    interp_phase_coeffs, target_diopters = interpolate_phase_coefficients_3D(
        sampled_phase_coeffs,
        sampled_diopters,
        sub_width_px,
        sub_height_px,
        eff_slm_width_px,
        eff_slm_height_px,
        num_diopter_levels=num_diopter_levels,
        spatial_method=spatial_method,
        diopter_method=diopter_method,
        dtype=interp_dtype,
    )

    holo = synthesize_complex_hologram_3D(
        ampl_map,
        depth_map,
        interp_phase_coeffs,
        x_grid_mm,
        y_grid_mm,
        wavelength_mm,
        dtype=dtype,
        device=device,
    )

    return holo, target_diopters