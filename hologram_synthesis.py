import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import PchipInterpolator, griddata, interp1d

def compute_effective_slm_resolution(
        num_sampled_sub_x: int,
        num_sampled_sub_y: int,
        sub_width_px: int,
        sub_height_px: int,
        max_slm_width_px: int,
        max_slm_height_px: int,
):
    """Compute the effective SLM resolution compatible with uniform integer sample spacing.

    Parameters
    ----------
    num_sampled_sub_x : int
        Number of sub-holograms sampled along the horizontal image-domain axis.
    num_sampled_sub_y : int
        Number of sub-holograms sampled along the vertical image-domain axis.
    sub_width_px : int
        Width of each sub-hologram in SLM pixels.
    sub_height_px : int
        Height of each sub-hologram in SLM pixels.
    max_slm_width_px : int
        Maximum physical SLM width in pixels.
    max_slm_height_px : int
        Maximum physical SLM height in pixels.

    Returns
    -------
    eff_slm_width_px : int
        Maximum effective SLM width not exceeding `max_slm_width_px`.
    eff_slm_height_px : int
        Maximum effective SLM height not exceeding `max_slm_height_px`.
    """

    if num_sampled_sub_x < 2 or num_sampled_sub_y < 2:
        raise ValueError("At least two sampled sub-holograms are required along each axis.")

    if min(sub_width_px, sub_height_px, max_slm_width_px, max_slm_height_px) < 1:
        raise ValueError("sub-hologram and SLM dimensions must be positive.")

    if sub_width_px > max_slm_width_px or sub_height_px > max_slm_height_px:
        raise ValueError("The sub-hologram cannot exceed the physical SLM resolution.")

    num_intervals_x = num_sampled_sub_x - 1
    num_intervals_y = num_sampled_sub_y - 1

    avail_trans_x_px = max_slm_width_px - sub_width_px
    avail_trans_y_px = max_slm_height_px - sub_height_px

    sample_pos_spacing_x_px = avail_trans_x_px // num_intervals_x
    sample_pos_spacing_y_px = avail_trans_y_px // num_intervals_y

    if sample_pos_spacing_x_px < 1 or sample_pos_spacing_y_px < 1:
        raise ValueError("The SLM is too small for the requested spatial sampling grid.")

    eff_slm_width_px = sub_width_px + num_intervals_x * sample_pos_spacing_x_px
    eff_slm_height_px = sub_height_px + num_intervals_y * sample_pos_spacing_y_px

    return eff_slm_width_px, eff_slm_height_px


def generate_subhologram_coordinates(sub_width_px: int, sub_height_px: int, pixel_pitch_mm: float, *,
                                     dtype=np.float64, ):

    """Generate the local Cartesian coordinate grid of a centered sub-hologram.

    Parameters
    ----------
    sub_width_px : int
        Number of SLM pixels across the horizontal extent of the sub-hologram.
    sub_height_px : int
        Number of SLM pixels across the vertical extent of the sub-hologram.
    pixel_pitch_mm : float
        SLM pixel pitch in millimetres per pixel.
    dtype : numpy.dtype or type, optional
        Floating-point data type of the returned coordinate arrays. Supported
        values are `numpy.float32` and `numpy.float64`.

    Returns
    -------
    x_grid_mm : numpy.ndarray
        Horizontal local coordinates in millimetres, with shape`(sub_height_px, sub_width_px)`.
    y_grid_mm : numpy.ndarray
        Vertical local coordinates in millimetres, with the same shape as `x_grid_mm`.

    """

    dtype = np.dtype(dtype)

    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64.")

    if sub_width_px < 1 or sub_height_px < 1:
        raise ValueError("sub-hologram dimensions must be positive.")

    if pixel_pitch_mm <= 0:
        raise ValueError("pixel_pitch_mm must be positive.")

    sub_width_mm = (sub_width_px - 1) * pixel_pitch_mm
    sub_height_mm = (sub_height_px - 1) * pixel_pitch_mm

    x_coords_mm = np.linspace(-sub_width_mm / 2, sub_width_mm / 2, sub_width_px, dtype=dtype, )
    y_coords_mm = np.linspace(-sub_height_mm / 2, sub_height_mm / 2, sub_height_px, dtype=dtype, )
    x_grid_mm, y_grid_mm = np.meshgrid(x_coords_mm, y_coords_mm, indexing="xy")

    return x_grid_mm, y_grid_mm


def generate_xy_polynomial_basis(x_grid_mm, y_grid_mm, num_phase_terms: int, *, dtype: torch.dtype = torch.float32,
                                 device=None, ):
    """Generate the Cartesian polynomial basis.

    Parameters
    ----------
    x_grid_mm : array_like or torch.Tensor
        Horizontal local coordinates of the sub-hologram in millimetres, with shape `(sub_height_px, sub_width_px)`.
    y_grid_mm : array_like or torch.Tensor
        Vertical local coordinates of the sub-hologram in millimetres, with the same shape as `x_grid_mm`.
    num_phase_terms : int
        Number of nonconstant Cartesian monomials. Terms are generated in the
        order `x, y, x**2, x*y, y**2, ...`. Values from 1 through 65 represent
        polynomial terms up to total degree ten.
    dtype : torch.dtype, optional
        Real floating-point data type used to evaluate and store the polynomial
        basis. Supported values are `torch.float32` and `torch.float64`.
    device : torch.device, str, or None, optional
        Device on which the polynomial basis is evaluated. If `None`, the
        device of a tensor coordinate input is preserved; NumPy and other
        array-like inputs remain on the CPU.

    Returns
    -------
    poly_basis : torch.Tensor
        Evaluated polynomial terms with shape`(num_phase_terms, sub_height_px, sub_width_px)`.
    """

    if dtype not in (torch.float32, torch.float64):
        raise TypeError("dtype must be torch.float32 or torch.float64.")

    if isinstance(num_phase_terms, bool) or not isinstance(num_phase_terms, (int, np.integer)):
        raise TypeError("num_phase_terms must be an integer.")

    num_phase_terms = int(num_phase_terms)

    if not 1 <= num_phase_terms <= 65:
        raise ValueError("num_phase_terms must be between 1 and 65 for polynomial orders up to ten.")

    if device is None:
        if torch.is_tensor(x_grid_mm):
            device = x_grid_mm.device
        elif torch.is_tensor(y_grid_mm):
            device = y_grid_mm.device
        else:
            device = "cpu"

    device = torch.device(device)
    x_grid_tensor = torch.as_tensor(x_grid_mm, dtype=dtype, device=device)
    y_grid_tensor = torch.as_tensor(y_grid_mm, dtype=dtype, device=device)

    if x_grid_tensor.ndim != 2 or x_grid_tensor.shape != y_grid_tensor.shape:
        raise ValueError("x_grid_mm and y_grid_mm must be matching two-dimensional arrays.")

    req_poly_order = 1
    while req_poly_order * (req_poly_order + 3) // 2 < num_phase_terms:
        req_poly_order += 1

    x_powers = [torch.ones_like(x_grid_tensor)]
    y_powers = [torch.ones_like(y_grid_tensor)]

    for _ in range(req_poly_order):
        x_powers.append(x_powers[-1] * x_grid_tensor)
        y_powers.append(y_powers[-1] * y_grid_tensor)

    poly_terms = []

    for total_order in range(1, req_poly_order + 1):
        for y_order in range(total_order + 1):
            x_order = total_order - y_order
            poly_terms.append(x_powers[x_order] * y_powers[y_order])

    return torch.stack(poly_terms[:num_phase_terms], dim=0)

def interpolate_phase_coefficients_2D(
        sampled_phase_coeffs,
        sub_width_px: int,
        sub_height_px: int,
        eff_slm_width_px: int,
        eff_slm_height_px: int,
        *,
        spatial_method: str = "cubic",
        dtype=np.float32,
):
    """Interpolate phase-function coefficients over spatial image domain.

    Parameters
    ----------
    sampled_phase_coeffs : array_like
        Phase-function coefficients at the uniformly sampled sub-hologram
        positions, with shape
        `(num_sampled_sub_y, num_sampled_sub_x, num_phase_terms)`.
        The phase-term axis must follow the ordering defined by
        `generate_xy_polynomial_basis`.
    sub_width_px : int
        Width of each sub-hologram in SLM pixels.
    sub_height_px : int
        Height of each sub-hologram in SLM pixels.
    eff_slm_width_px : int
        Horizontal resolution of the effective SLM region in pixels.
    eff_slm_height_px : int
        Vertical resolution of the effective SLM region in pixels.
    spatial_method : {'linear', 'nearest', 'cubic'}, optional
        Two-dimensional interpolation method applied across the image domain.
    dtype : numpy.dtype or type, optional
        Floating-point data type of the returned coefficient array.

    Returns
    -------
    interp_phase_coeffs : numpy.ndarray
        Phase-function coefficients at every sub-hologram position, with shape
        `(image_height_px, image_width_px, num_phase_terms)`.
    """

    dtype = np.dtype(dtype)

    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64.")

    sampled_phase_coeffs = np.asarray(sampled_phase_coeffs, dtype=np.float64)

    if sampled_phase_coeffs.ndim != 3:
        raise ValueError(
            "sampled_phase_coeffs must have shape "
            "(num_sampled_sub_y, num_sampled_sub_x, num_phase_terms)."
        )

    num_sampled_sub_y, num_sampled_sub_x, num_phase_terms = sampled_phase_coeffs.shape

    if num_sampled_sub_x < 2 or num_sampled_sub_y < 2:
        raise ValueError("At least two sampled sub-holograms are required along each axis.")

    if num_phase_terms < 1:
        raise ValueError("At least one phase-function coefficient is required.")

    if not np.all(np.isfinite(sampled_phase_coeffs)):
        raise ValueError("sampled_phase_coeffs must contain finite values.")

    spatial_method = spatial_method.strip().lower()

    if spatial_method not in {"linear", "nearest", "cubic"}:
        raise ValueError("spatial_method must be 'linear', 'nearest', or 'cubic'.")

    image_width_px = eff_slm_width_px - sub_width_px + 1
    image_height_px = eff_slm_height_px - sub_height_px + 1

    if image_width_px < 1 or image_height_px < 1:
        raise ValueError("The effective SLM must accommodate the sub-hologram.")

    if ((image_width_px - 1) % (num_sampled_sub_x - 1) != 0 or
            (image_height_px - 1) % (num_sampled_sub_y - 1) != 0):
        raise ValueError("The effective SLM dimensions do not produce integer spatial-sample spacing.")

    sampled_x_pos_px = np.linspace(1, image_width_px, num_sampled_sub_x, dtype=np.float64)
    sampled_y_pos_px = np.linspace(1, image_height_px, num_sampled_sub_y, dtype=np.float64)
    sampled_grid_x_px, sampled_grid_y_px = np.meshgrid(sampled_x_pos_px, sampled_y_pos_px, indexing="xy")
    sampled_points_px = np.column_stack((sampled_grid_x_px.ravel(), sampled_grid_y_px.ravel()))

    target_x_pos_px = np.arange(1, image_width_px + 1, dtype=np.float64)
    target_y_pos_px = np.arange(1, image_height_px + 1, dtype=np.float64)
    target_grid_x_px, target_grid_y_px = np.meshgrid(target_x_pos_px, target_y_pos_px, indexing="xy")
    target_points_px = np.column_stack((target_grid_x_px.ravel(), target_grid_y_px.ravel()))

    flat_phase_coeffs = sampled_phase_coeffs.reshape(
        num_sampled_sub_y * num_sampled_sub_x,
        num_phase_terms,
    )

    interp_phase_coeffs = griddata(
        sampled_points_px,
        flat_phase_coeffs,
        target_points_px,
        method=spatial_method,
    ).reshape(
        image_height_px,
        image_width_px,
        num_phase_terms,
    )

    if not np.all(np.isfinite(interp_phase_coeffs)):
        raise FloatingPointError("Spatial interpolation produced non-finite values.")

    return interp_phase_coeffs.astype(dtype, copy=False)

def interpolate_phase_coefficients_3D(
        sampled_phase_coeffs,
        sampled_diopters,
        sub_width_px: int,
        sub_height_px: int,
        eff_slm_width_px: int,
        eff_slm_height_px: int,
        *,
        num_diopter_levels: int = 256,
        spatial_method: str = "cubic",
        diopter_method: str = "pchip",
        dtype=np.float32,
):
    """Interpolate phase-function coefficients over spatial image and dioptric domains.

    Parameters
    ----------
    sampled_phase_coeffs : array_like
        Phase-function coefficients at the uniformly sampled
        sub-hologram positions and sampled diopters. The required shape is
        `(num_sampled_sub_y, num_sampled_sub_x,
        num_phase_terms, num_sampled_diopters)`. The phase-term axis must follow
        the ordering defined by `generate_xy_polynomial_basis`.
    sampled_diopters : array_like
        Distinct sampled depths in diopters, with shape
        `(num_sampled_diopters,)`. The samples may be uniformly or nonuniformly
        distributed and supplied in any order; they are sorted internally.
    sub_width_px : int
        Width of each sub-hologram in SLM pixels.
    sub_height_px : int
        Height of each sub-hologram in SLM pixels.
    eff_slm_width_px : int
        Horizontal resolution of the effective SLM region in pixels.
    eff_slm_height_px : int
        Vertical resolution of the effective SLM region in pixels.
    num_diopter_levels : int, optional
        Number of uniformly quantized diopter levels spanning the minimum and maximum sampled diopters.
    spatial_method : {'linear', 'nearest', 'cubic'}, optional
        Two-dimensional interpolation method applied across the image domain
        at every sampled diopter.
    diopter_method : {'linear', 'nearest', 'cubic', 'pchip'}, optional
        One-dimensional interpolation method applied along the dioptric domain.
    dtype : numpy.dtype or type, optional
        Floating-point data type used to store the spatially interpolated
        coefficient volume and the returned coefficient array. Supported values
        are `numpy.float32` and `numpy.float64`.

    Returns
    -------
    interp_phase_coeffs : numpy.ndarray
        Phase-function coefficients at every sub-hologram position
        and quantized diopter level. The shape is
        `(image_height_px, image_width_px, num_phase_terms,
        num_diopter_levels)`.
    target_diopters : numpy.ndarray
        Uniformly quantized diopter values in ascending order, with shape
        `(num_diopter_levels,)` and data type `numpy.float64`.

    Notes
    -----
    For each sampled diopter, two-dimensional interpolation extends the
    phase-function coefficients from the uniformly sampled sub-holograms to all
    one-pixel-spaced sub-hologram positions across the complete
    image domain. One-dimensional interpolation subsequently extends the
    coefficients from the sampled diopters to the quantized diopter axis.

    The interpolation is performed on the CPU using NumPy and SciPy. The sampled
    coefficients, sampled diopters, and spatial coordinates are converted to
    double precision before spatial interpolation. The spatial interpolation
    result is then converted to `dtype` before interpolation along the diopter
    axis.
    """

    dtype = np.dtype(dtype)

    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64.")

    sampled_phase_coeffs = np.asarray(sampled_phase_coeffs, dtype=np.float64)
    sampled_diopters = np.asarray(sampled_diopters, dtype=np.float64)

    if sampled_phase_coeffs.ndim != 4:
        raise ValueError(
            "sampled_phase_coeffs must have shape "
            "(num_sampled_sub_y, num_sampled_sub_x, "
            "num_phase_terms, num_sampled_diopters)."
        )

    (num_sampled_sub_y, num_sampled_sub_x, num_phase_terms, num_sampled_diopters,) = sampled_phase_coeffs.shape

    if num_sampled_sub_x < 2 or num_sampled_sub_y < 2:
        raise ValueError("At least two sampled sub-holograms are required along each axis.")

    if num_phase_terms < 1:
        raise ValueError("At least one phase-function coefficient is required.")

    if sampled_diopters.ndim != 1:
        raise ValueError("sampled_diopters must be one-dimensional.")

    if sampled_diopters.size != num_sampled_diopters:
        raise ValueError("sampled_diopters must match the final coefficient axis.")

    if num_sampled_diopters < 2:
        raise ValueError("At least two sampled diopters are required.")

    if num_diopter_levels < 2:
        raise ValueError("num_diopter_levels must be at least two.")

    if not np.all(np.isfinite(sampled_phase_coeffs)):
        raise ValueError("sampled_phase_coeffs must contain finite values.")

    if not np.all(np.isfinite(sampled_diopters)):
        raise ValueError("sampled_diopters must contain finite values.")

    spatial_method = spatial_method.strip().lower()
    diopter_method = diopter_method.strip().lower()

    if spatial_method not in {"linear", "nearest", "cubic"}:
        raise ValueError("spatial_method must be 'linear', 'nearest', or 'cubic'.")

    if diopter_method not in {"linear", "nearest", "cubic", "pchip"}:
        raise ValueError("diopter_method must be 'linear', 'nearest', 'cubic', or 'pchip'.")

    if diopter_method == "cubic" and num_sampled_diopters < 4:
        raise ValueError("Cubic diopter interpolation requires at least four samples.")

    image_width_px = eff_slm_width_px - sub_width_px + 1
    image_height_px = eff_slm_height_px - sub_height_px + 1

    if image_width_px < 1 or image_height_px < 1:
        raise ValueError("The effective SLM must accommodate the sub-hologram.")

    if ((image_width_px - 1) % (num_sampled_sub_x - 1) != 0 or (image_height_px - 1) % (num_sampled_sub_y - 1) != 0):
        raise ValueError("The effective SLM dimensions do not produce integer spatial-sample spacing.")

    # Arrange the diopter axis in ascending order and preserve coefficient correspondence.
    diopter_sort_idx = np.argsort(sampled_diopters)
    sampled_diopters = sampled_diopters[diopter_sort_idx]
    sampled_phase_coeffs = sampled_phase_coeffs[..., diopter_sort_idx]

    if np.any(np.diff(sampled_diopters) <= 0):
        raise ValueError("sampled_diopters must contain distinct values.")

    target_diopters = np.linspace(sampled_diopters[0], sampled_diopters[-1], num_diopter_levels, dtype=np.float64, )

    # Uniformly distribute the sampled sub-holograms over the complete image domain.
    sampled_x_pos_px = np.linspace(1, image_width_px, num_sampled_sub_x, dtype=np.float64, )
    sampled_y_pos_px = np.linspace(1, image_height_px, num_sampled_sub_y, dtype=np.float64, )
    sampled_grid_x_px, sampled_grid_y_px = np.meshgrid(sampled_x_pos_px, sampled_y_pos_px, indexing="xy", )
    sampled_points_px = np.column_stack((sampled_grid_x_px.ravel(), sampled_grid_y_px.ravel()))

    target_x_pos_px = np.arange(1, image_width_px + 1, dtype=np.float64)
    target_y_pos_px = np.arange(1, image_height_px + 1, dtype=np.float64)
    target_grid_x_px, target_grid_y_px = np.meshgrid(target_x_pos_px, target_y_pos_px, indexing="xy", )
    target_points_px = np.column_stack((target_grid_x_px.ravel(), target_grid_y_px.ravel()))

    flat_phase_coeffs = sampled_phase_coeffs.reshape(num_sampled_sub_y * num_sampled_sub_x,
                                                     num_phase_terms * num_sampled_diopters, )

    spatial_interp_coeffs = griddata(
        sampled_points_px,
        flat_phase_coeffs,
        target_points_px,
        method=spatial_method,
    ).reshape(
        image_height_px,
        image_width_px,
        num_phase_terms,
        num_sampled_diopters,
    )

    if not np.all(np.isfinite(spatial_interp_coeffs)):
        raise FloatingPointError("Spatial interpolation produced non-finite values.")

    spatial_interp_coeffs = spatial_interp_coeffs.astype(dtype, copy=False)

    if diopter_method == "pchip":
        diopter_interp = PchipInterpolator(sampled_diopters, spatial_interp_coeffs, axis=-1, )
    else:
        diopter_interp = interp1d(
            sampled_diopters,
            spatial_interp_coeffs,
            kind=diopter_method,
            axis=-1,
            bounds_error=True,
            assume_sorted=True,
        )

    interp_phase_coeffs = np.asarray(diopter_interp(target_diopters), dtype=dtype, )

    return interp_phase_coeffs, target_diopters

def synthesize_complex_hologram_2D(
        ampl_map,
        interp_phase_coeffs,
        x_grid_mm,
        y_grid_mm,
        wavelength_mm: float,
        *,
        dtype: torch.dtype = torch.float32,
        device=None,
):
    """Synthesize a 2D complex hologram by coherently superposing sub-holograms.

    Parameters
    ----------
    ampl_map : array_like
        Amplitude assigned to each image point, with shape
        `(image_height_px, image_width_px)`.
    interp_phase_coeffs : array_like
        Phase-function coefficients with shape
        `(image_height_px, image_width_px, num_phase_terms)`.
        The phase-term order must match `generate_xy_polynomial_basis`.
    x_grid_mm : array_like
        Horizontal local coordinates of one sub-hologram in millimetres, with
        shape `(sub_height_px, sub_width_px)`.
    y_grid_mm : array_like
        Vertical local coordinates of one sub-hologram in millimetres, with the
        same shape as `x_grid_mm`.
    wavelength_mm : float
        Wavelength used for the hologram calculation, in millimetres.
    dtype : torch.dtype, optional
        Real floating-point data type used for phase evaluation and field
        accumulation.
    device : torch.device, str, or None, optional
        PyTorch computation device.

    Returns
    -------
    complex_hologram : torch.Tensor
        Synthesized complex field with shape
        `(image_height_px + sub_height_px - 1,
        image_width_px + sub_width_px - 1)`.
    """

    if wavelength_mm <= 0:
        raise ValueError("wavelength_mm must be positive.")

    if dtype not in (torch.float32, torch.float64):
        raise TypeError("dtype must be torch.float32 or torch.float64.")

    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)

    ampl_map = np.asarray(ampl_map, dtype=np_dtype)
    interp_phase_coeffs = np.asarray(interp_phase_coeffs)
    x_grid_mm = np.asarray(x_grid_mm, dtype=np_dtype)
    y_grid_mm = np.asarray(y_grid_mm, dtype=np_dtype)

    if ampl_map.ndim != 2:
        raise ValueError("ampl_map must be two-dimensional.")

    if interp_phase_coeffs.ndim != 3:
        raise ValueError(
            "interp_phase_coeffs must have shape "
            "(image_height_px, image_width_px, num_phase_terms)."
        )

    if interp_phase_coeffs.shape[:2] != ampl_map.shape:
        raise ValueError("The spatial coefficient dimensions must match ampl_map.")

    if x_grid_mm.ndim != 2 or x_grid_mm.shape != y_grid_mm.shape:
        raise ValueError("x_grid_mm and y_grid_mm must be matching two-dimensional arrays.")

    image_height_px, image_width_px, num_phase_terms = interp_phase_coeffs.shape

    if not 1 <= num_phase_terms <= 65:
        raise ValueError("num_phase_terms must be between 1 and 65 for polynomial orders up to ten.")

    interp_phase_coeffs = np.ascontiguousarray(interp_phase_coeffs, dtype=np_dtype)

    ampl_tensor = torch.as_tensor(ampl_map, dtype=dtype, device=device)
    phase_coeff_tensor = torch.as_tensor(interp_phase_coeffs, dtype=dtype, device=device)
    x_grid_tensor = torch.as_tensor(x_grid_mm, dtype=dtype, device=device)
    y_grid_tensor = torch.as_tensor(y_grid_mm, dtype=dtype, device=device)

    sub_height_px, sub_width_px = x_grid_tensor.shape
    eff_slm_height_px = image_height_px + sub_height_px - 1
    eff_slm_width_px = image_width_px + sub_width_px - 1

    poly_basis = generate_xy_polynomial_basis(
        x_grid_tensor,
        y_grid_tensor,
        num_phase_terms,
        dtype=dtype,
        device=device,
    ).reshape(num_phase_terms, -1).contiguous()

    horiz_field_real = torch.empty(
        (image_height_px, sub_height_px, eff_slm_width_px),
        dtype=dtype,
        device=device,
    )
    horiz_field_imag = torch.empty_like(horiz_field_real)
    k = 2.0 * torch.pi / wavelength_mm

    with torch.inference_mode():
        for image_row_idx in range(image_height_px):
            ampl_row = ampl_tensor[image_row_idx].unsqueeze(1)
            phase_coeff_row = phase_coeff_tensor[image_row_idx]

            phase_matrix_rad = torch.mm(phase_coeff_row, poly_basis)
            phase_matrix_rad.mul_(k)

            field_real = phase_matrix_rad.cos()
            field_real.mul_(ampl_row)

            field_imag = phase_matrix_rad.sin_()
            field_imag.mul_(ampl_row)

            horiz_field_real[image_row_idx] = F.fold(
                field_real,
                output_size=(sub_height_px, eff_slm_width_px),
                kernel_size=(1, image_width_px),
                stride=1,
            ).squeeze(0)

            horiz_field_imag[image_row_idx] = F.fold(
                field_imag,
                output_size=(sub_height_px, eff_slm_width_px),
                kernel_size=(1, image_width_px),
                stride=1,
            ).squeeze(0)

            del phase_coeff_row, phase_matrix_rad, field_real, field_imag

        holo_field_real = F.fold(
            horiz_field_real.reshape(image_height_px, -1),
            output_size=(eff_slm_height_px, eff_slm_width_px),
            kernel_size=(image_height_px, 1),
            stride=1,
        ).squeeze(0)

        holo_field_imag = F.fold(
            horiz_field_imag.reshape(image_height_px, -1),
            output_size=(eff_slm_height_px, eff_slm_width_px),
            kernel_size=(image_height_px, 1),
            stride=1,
        ).squeeze(0)

    return torch.complex(holo_field_real, holo_field_imag)

def synthesize_complex_hologram_3D(
        ampl_map,
        depth_map,
        interp_phase_coeffs,
        x_grid_mm,
        y_grid_mm,
        wavelength_mm: float,
        *,
        dtype: torch.dtype = torch.float32,
        device=None,
):
    """Synthesize a complex hologram by coherently superposing sub-holograms.

    Parameters
    ----------
    ampl_map : array_like
        Amplitude assigned to each image point, with shape`(image_height_px, image_width_px)`.
        Each value weights the complex field generated by the corresponding sub-hologram.
    depth_map : array_like of int
        Quantized depth-level indices with the same shape as `ampl_map`.
        Each value selects one entry along the final axis of `interp_phase_coeffs`.
        The values are indices rather than metric depths or diopters.
    interp_phase_coeffs : array_like
        Phase-function coefficients with shape `(image_height_px, image_width_px, num_phase_terms, num_diopter_levels)`.
        The phase-term order must match `generate_xy_polynomial_basis`.
    x_grid_mm : array_like
        Horizontal local coordinates of one sub-hologram in millimetres, with
        shape `(sub_height_px, sub_width_px)`.
    y_grid_mm : array_like
        Vertical local coordinates of one sub-hologram in millimetres, with the
        same shape as `x_grid_mm`.
    wavelength_mm : float
        Wavelength used for the current hologram calculation, in millimetres.
        The supplied phase-function coefficients must correspond to this wavelength.
    dtype : torch.dtype, optional
        Real floating-point data type used for phase evaluation and complex
        field accumulation. Supported values are `torch.float32` and
        `torch.float64`.
    device : torch.device, str, or None, optional
        PyTorch computation device. If `None`, CUDA is selected when available;
        otherwise the CPU is used.

    Returns
    -------
    complex_hologram : torch.Tensor
        Synthesized complex field with shape`(image_height_px + sub_height_px - 1, image_width_px + sub_width_px - 1)`.
        The output data type is `torch.complex64` for `torch.float32` calculations and`torch.complex128` for `torch.float64` calculations.

    """

    if wavelength_mm <= 0:
        raise ValueError("wavelength_mm must be positive.")

    if dtype not in (torch.float32, torch.float64):
        raise TypeError("dtype must be torch.float32 or torch.float64.")

    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)

    ampl_map = np.asarray(ampl_map, dtype=np_dtype)
    depth_map = np.asarray(depth_map, dtype=np.int64)
    interp_phase_coeffs = np.asarray(interp_phase_coeffs)
    x_grid_mm = np.asarray(x_grid_mm, dtype=np_dtype)
    y_grid_mm = np.asarray(y_grid_mm, dtype=np_dtype)

    if ampl_map.ndim != 2:
        raise ValueError("ampl_map must be two-dimensional.")

    if depth_map.shape != ampl_map.shape:
        raise ValueError("depth_map must match ampl_map.")

    if interp_phase_coeffs.ndim != 4:
        raise ValueError(
            "interp_phase_coeffs must have shape " "(image_height_px, image_width_px, num_phase_terms, num_diopter_levels).")

    if interp_phase_coeffs.shape[:2] != ampl_map.shape:
        raise ValueError("The spatial coefficient dimensions must match ampl_map.")

    if x_grid_mm.ndim != 2 or x_grid_mm.shape != y_grid_mm.shape:
        raise ValueError("x_grid_mm and y_grid_mm must be matching two-dimensional arrays.")

    image_height_px, image_width_px, num_phase_terms, num_diopter_levels = (interp_phase_coeffs.shape)

    if not 1 <= num_phase_terms <= 65:
        raise ValueError("num_phase_terms must be between 1 and 65 for polynomial orders up to ten.")

    # Select one phase-coefficient vector for each quantized depth index.
    depth_idx = np.clip(depth_map, 0, num_diopter_levels - 1)[..., None, None]
    selected_phase_coeffs = np.take_along_axis(interp_phase_coeffs, depth_idx, axis=-1, )[..., 0]
    selected_phase_coeffs = np.ascontiguousarray(selected_phase_coeffs, dtype=np_dtype, )

    ampl_tensor = torch.as_tensor(ampl_map, dtype=dtype, device=device)
    phase_coeff_tensor = torch.as_tensor(selected_phase_coeffs, dtype=dtype, device=device)
    x_grid_tensor = torch.as_tensor(x_grid_mm, dtype=dtype, device=device)
    y_grid_tensor = torch.as_tensor(y_grid_mm, dtype=dtype, device=device)

    del depth_idx, selected_phase_coeffs

    sub_height_px, sub_width_px = x_grid_tensor.shape
    eff_slm_height_px = image_height_px + sub_height_px - 1
    eff_slm_width_px = image_width_px + sub_width_px - 1

    poly_basis = generate_xy_polynomial_basis(
        x_grid_tensor,
        y_grid_tensor,
        num_phase_terms,
        dtype=dtype,
        device=device,
    ).reshape(num_phase_terms, -1).contiguous()

    horiz_field_real = torch.empty((image_height_px, sub_height_px, eff_slm_width_px), dtype=dtype, device=device, )
    horiz_field_imag = torch.empty_like(horiz_field_real)
    k = 2.0 * torch.pi / wavelength_mm

    with torch.inference_mode():
        for image_row_idx in range(image_height_px):
            ampl_row = ampl_tensor[image_row_idx].unsqueeze(1)
            phase_coeff_row = phase_coeff_tensor[image_row_idx]

            phase_matrix_rad = torch.mm(phase_coeff_row, poly_basis)
            phase_matrix_rad.mul_(k)

            field_real = phase_matrix_rad.cos()
            field_real.mul_(ampl_row)

            field_imag = phase_matrix_rad.sin_()
            field_imag.mul_(ampl_row)

            # Accumulate horizontal translations for one image row.
            horiz_field_real[image_row_idx] = F.fold(
                field_real,
                output_size=(sub_height_px, eff_slm_width_px),
                kernel_size=(1, image_width_px),
                stride=1,
            ).squeeze(0)

            horiz_field_imag[image_row_idx] = F.fold(
                field_imag,
                output_size=(sub_height_px, eff_slm_width_px),
                kernel_size=(1, image_width_px),
                stride=1,
            ).squeeze(0)

            del phase_coeff_row, phase_matrix_rad, field_real, field_imag

        # Accumulate the row fields over vertical translations.
        holo_field_real = F.fold(
            horiz_field_real.reshape(image_height_px, -1),
            output_size=(eff_slm_height_px, eff_slm_width_px),
            kernel_size=(image_height_px, 1),
            stride=1,
        ).squeeze(0)

        holo_field_imag = F.fold(
            horiz_field_imag.reshape(image_height_px, -1),
            output_size=(eff_slm_height_px, eff_slm_width_px),
            kernel_size=(image_height_px, 1),
            stride=1,
        ).squeeze(0)

    return torch.complex(holo_field_real, holo_field_imag)
