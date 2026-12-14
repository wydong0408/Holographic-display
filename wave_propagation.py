import numpy as np
import torch
import torch.nn.functional as F

def propagation_ASM(input_field,
                        prop_dist,
                        wavelength,
                        pixel_pitch: float,
                        *,
                        band_limit: bool = True,
                        linear_conv: bool = True,
                        crop: bool = True,
                        dtype: torch.dtype = torch.complex64,
                        device=None):
    """Propagate a complex field using the angular spectrum method (ASM) [1].

    Parameters
    ----------
    input_field : torch.Tensor or numpy.ndarray
        Two-dimensional complex field with shape `(H, W)`.
    prop_dist : float or scalar torch.Tensor
        Signed propagation distance in millimetres.
    wavelength : float or scalar torch.Tensor
        Wavelength in millimetres.
    pixel_pitch : float
        Spatial sampling interval in millimetres per pixel, assumed identical along the x and y directions.
    band_limit : bool, optional
        Apply separable rectangular spatial-frequency limits based on the band-limited ASM [2] to suppress spectral aliasing.
    linear_conv : bool, optional
        Zero-pad each spatial dimension to twice its original size to reduce circular-convolution artifacts.
    crop : bool, optional
        Crop the padded result to the original dimensions. This option is effective only when `linear_conv=True`.
    dtype : torch.dtype, optional
        Complex computation type: `torch.complex64` or `torch.complex128`.
    device : torch.device, str, or None, optional
        Computation device. If `None`, a tensor input retains its device and a NumPy input uses the CPU.

    Returns
    -------
    output_field : torch.Tensor
        Propagated complex field. Its shape is `(2H, 2W)` when `linear_conv=True` and `crop=False`; otherwise it is `(H, W)`.

    References
    ----------
    [1] J. W. Goodman, Introduction to Fourier Optics, 4th ed., W. H. Freeman, 2017.
    [2] K. Matsushima and T. Shimobaba, "Band-Limited Angular Spectrum Method for Numerical Simulation of Free-Space Propagation in Far and Near Fields," Optics Express, vol. 17, pp. 19662–19673, 2009.
        """
        if dtype not in (torch.complex64, torch.complex128):
            raise TypeError("dtype must be torch.complex64 or torch.complex128.")
        if not np.isfinite(pixel_pitch) or pixel_pitch <= 0:
            raise ValueError("pixel_pitch must be finite and positive.")
        if device is None:
            device = input_field.device if torch.is_tensor(input_field) else "cpu"
        device = torch.device(device)
        real_type = torch.float32 if dtype == torch.complex64 else torch.float64
        input_field = torch.as_tensor(input_field, dtype=dtype, device=device)
        prop_dist = torch.as_tensor(prop_dist, dtype=real_type, device=device)
        wavelength = torch.as_tensor(wavelength, dtype=real_type, device=device)

        if input_field.ndim != 2:
            raise ValueError("input_field must have shape (H, W).")

        if prop_dist.ndim != 0 or not torch.isfinite(prop_dist).item():
            raise ValueError("prop_dist must be a finite scalar.")

        if wavelength.ndim != 0 or not torch.isfinite(wavelength).item() or wavelength.item() <= 0:
            raise ValueError("wavelength must be a finite positive scalar.")

        input_height, input_width = input_field.shape

        if input_height < 1 or input_width < 1:
            raise ValueError("The spatial dimensions of input_field must be positive.")

        pad_left = pad_right = pad_top = pad_bottom = 0

        if linear_conv:
            pad_left = input_width // 2
            pad_right = input_width - pad_left
            pad_top = input_height // 2
            pad_bottom = input_height - pad_top
            input_field = F.pad(input_field, (pad_left, pad_right, pad_top, pad_bottom))

        height, width = input_field.shape
        sample_freq = 1.0 / pixel_pitch

        fx = torch.linspace(-sample_freq / 2.0, sample_freq / 2.0, width, dtype=real_type, device=device)
        fy = torch.linspace(-sample_freq / 2.0, sample_freq / 2.0, height, dtype=real_type, device=device)
        fx, fy = torch.meshgrid(fx, fy, indexing="xy")

        kz_ratio_sq = 1.0 - wavelength.square() * (fx.square() + fy.square())
        freq_mask = kz_ratio_sq >= 0
        kz_ratio = torch.sqrt(torch.clamp(kz_ratio_sq, min=0))

        k = 2.0 * torch.pi / wavelength
        H = torch.exp(1j * k * prop_dist * kz_ratio)

        if band_limit:
            window_width = width * pixel_pitch
            window_height = height * pixel_pitch
            abs_dist = prop_dist.abs()
            fx_limit = 1.0 / (wavelength * torch.sqrt(1.0 + (2.0 * abs_dist / window_width).square()))
            fy_limit = 1.0 / (wavelength * torch.sqrt(1.0 + (2.0 * abs_dist / window_height).square()))
            freq_mask = freq_mask & (fx.abs() < fx_limit) & (fy.abs() < fy_limit)

        H = torch.where(freq_mask, H, torch.zeros_like(H))
        U_in = torch.fft.fftshift(torch.fft.fft2(input_field, dim=(-2, -1)), dim=(-2, -1))
        output_field = torch.fft.ifft2(torch.fft.ifftshift(U_in * H, dim=(-2, -1)), dim=(-2, -1))

        if linear_conv and crop:
            output_field = output_field[pad_top:pad_top + input_height, pad_left:pad_left + input_width]

        return output_field
