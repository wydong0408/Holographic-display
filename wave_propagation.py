"""
Wave propagation utilities for holographic display.

Provides angular spectrum method (ASM) for wave propagation
in homogeneous medium, with support for:
- Forward / backward propagation
- Linear and circular convolution
- Band-limited ASM for large propagation distances
- Fresnel diffraction (optional)
"""

import numpy as np


# ============================================================================
# Main propagation functions
# ============================================================================

def propagation_ASM(U_in, wavelength, dx, dz, dx_in=None, linear_conv=True, band_limit=False, param=None):
    """
    Propagate field using Angular Spectrum Method.

    Parameters
    ----------
    U_in : ndarray
        Input field (complex), shape (H, W).
    wavelength : float
        Wavelength in meters.
    dx : float or tuple
        Pixel pitch in meters. If scalar, assumes dx == dy.
        If tuple, (dx, dy).
    dz : float
        Propagation distance in meters. Positive = forward.
    dx_in : float or tuple, optional
        Input pixel pitch if different from output. Default: same as dx.
    linear_conv : bool
        If True, zero-pad to achieve linear convolution (avoids wrap-around).
    band_limit : bool
        If True, apply band-limiting to transfer function (Matsushima et al.).
    param : float, optional
        Band-limit parameter. If None, auto-computed.

    Returns
    -------
    U_out : ndarray
        Propagated field, same shape as U_in (or padded shape cropped back).
    """
    if np.isscalar(dx):
        dx_out = dy_out = dx
    else:
        dx_out, dy_out = dx
    if dx_in is None:
        dx_in_ = dx_out
        dy_in_ = dy_out
    elif np.isscalar(dx_in):
        dx_in_ = dy_in_ = dx_in
    else:
        dx_in_, dy_in_ = dx_in

    # Band-limited ASM requires same input/output sampling
    if band_limit:
        # Use output sampling for simplicity; assume dx_in == dx_out
        H = band_limit_ASM(U_in, wavelength, dx_out, dz, param=param)
        return H

    if linear_conv:
        # Zero-pad input to double size for linear convolution
        H_in, W_in = U_in.shape
        H_pad, W_pad = 2 * H_in, 2 * W_in
        U_pad = np.zeros((H_pad, W_pad), dtype=complex)
        U_pad[:H_in, :W_in] = U_in
        # Transfer function on padded grid with output sampling
        # (input sampling assumed equal for padded region)
        U_fft = np.fft.fft2(U_pad)
        fx = np.fft.fftfreq(W_pad, d=dx_out)
        fy = np.fft.fftfreq(H_pad, d=dy_out)
        FX, FY = np.meshgrid(fx, fy)
        f2 = FX**2 + FY**2
        k = 2 * np.pi / wavelength
        arg = 1.0 - (wavelength**2) * f2
        # Handle evanescent waves: arg < 0 -> imaginary propagation (decaying)
        H_tf = np.exp(1j * k * dz * np.sqrt(arg.astype(complex)))
        U_out_pad = np.fft.ifft2(U_fft * H_tf)
        return U_out_pad[:H_in, :W_in]
    else:
        # Circular convolution (no padding)
        H_in, W_in = U_in.shape
        U_fft = np.fft.fft2(U_in)
        fx = np.fft.fftfreq(W_in, d=dx_out)
        fy = np.fft.fftfreq(H_in, d=dy_out)
        FX, FY = np.meshgrid(fx, fy)
        f2 = FX**2 + FY**2
        k = 2 * np.pi / wavelength
        arg = 1.0 - (wavelength**2) * f2
        H_tf = np.exp(1j * k * dz * np.sqrt(arg.astype(complex)))
        return np.fft.ifft2(U_fft * H_tf)


def band_limit_ASM(U_in, wavelength, dx, dz, param=None):
    """
    Band-limited Angular Spectrum Method (Matsushima et al., 2009).

    Prevents aliasing for large propagation distances by limiting
    the spatial frequency bandwidth of the transfer function.

    Parameters
    ----------
    U_in : ndarray
        Input field (H, W).
    wavelength : float
        Wavelength in meters.
    dx : float
        Pixel pitch (assumed square).
    dz : float
        Propagation distance in meters.
    param : float, optional
        Band-limit factor. Default auto: min(1, ... ) based on geometry.

    Returns
    -------
    U_out : ndarray
    """
    if np.isscalar(dx):
        dx_ = dy_ = dx
    else:
        dx_, dy_ = dx
    H_in, W_in = U_in.shape
    # Frequency grids
    fx = np.fft.fftfreq(W_in, d=dx_)
    fy = np.fft.fftfreq(H_in, d=dy_)
    FX, FY = np.meshgrid(fx, fy)
    f2 = FX**2 + FY**2
    # Band limit: fx_max = 1 / (wavelength * sqrt((dz/(W*dx))^2 + 1)) etc.
    # Simplified Matsushima criterion:
    #   fx_limit = 1 / (lam * sqrt(1 + (dz/(W*dx))^2))
    #   fy_limit = 1 / (lam * sqrt(1 + (dz/(H*dy))^2))
    if param is None:
        fx_lim = 1.0 / (wavelength * np.sqrt(1 + (dz / (W_in * dx_))**2))
        fy_lim = 1.0 / (wavelength * np.sqrt(1 + (dz / (H_in * dy_))**2))
    else:
        fx_lim = fy_lim = param
    # Band-limit mask (rectangular)
    mask = (np.abs(FX) <= fx_lim) & (np.abs(FY) <= fy_lim)
    k = 2 * np.pi / wavelength
    arg = 1.0 - (wavelength**2) * f2
    H_tf = np.exp(1j * k * dz * np.sqrt(arg.astype(complex)))
    H_tf = H_tf * mask
    U_fft = np.fft.fft2(U_in)
    return np.fft.ifft2(U_fft * H_tf)


def propagation_Fresnel(U_in, wavelength, dx, dz, dx_out=None):
    """
    Propagate field using Fresnel diffraction integral (single FFT).

    Parameters
    ----------
    U_in : ndarray (H, W)
    wavelength : float
    dx : float or (dx, dy)
    dz : float
    dx_out : float or (dx, dy), optional
        Output pixel pitch. Default: same as input.

    Returns
    -------
    U_out : ndarray
    """
    if np.isscalar(dx):
        dx_in = dy_in = dx
    else:
        dx_in, dy_in = dx
    if dx_out is None:
        dx_out_ = dy_out_ = dx_in
        dy_out_ = dy_in
    elif np.isscalar(dx_out):
        dx_out_ = dy_out_ = dx_out
    else:
        dx_out_, dy_out_ = dx_out

    H_in, W_in = U_in.shape
    k = 2 * np.pi / wavelength
    # Input chirp
    x_in = (np.arange(W_in) - W_in // 2) * dx_in
    y_in = (np.arange(H_in) - H_in // 2) * dy_in
    X_in, Y_in = np.meshgrid(x_in, y_in)
    chirp_in = np.exp(1j * k / (2 * dz) * (X_in**2 + Y_in**2))
    # Output chirp
    # Output size: determined by dx_out and desired FOV; keep same HxW for simplicity
    H_out, W_out = H_in, W_in
    x_out = (np.arange(W_out) - W_out // 2) * dx_out_
    y_out = (np.arange(H_out) - H_out // 2) * dy_out_
    X_out, Y_out = np.meshgrid(x_out, y_out)
    chirp_out = np.exp(1j * k / (2 * dz) * (X_out**2 + Y_out**2))
    # FFT of input * chirp_in
    U_fft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(U_in * chirp_in)))
    # Scale factor
    prefactor = np.exp(1j * k * dz) / (1j * wavelength * dz)
    # Frequency scaling: fx = X_out / (lam * dz) etc. handled implicitly via FFT sampling
    # For simplicity, assume dx_out chosen so that sampling matches.
    U_out = prefactor * dx_in * dy_in * chirp_out * U_fft
    return np.fft.ifftshift(U_out)


# ============================================================================
# Convenience wrappers
# ============================================================================

def conv2_same(signal, kernel):
    """2D convolution with 'same' output size (via FFT)."""
    H_s, W_s = signal.shape
    H_k, W_k = kernel.shape
    H_pad = H_s + H_k - 1
    W_pad = W_s + W_k - 1
    S_fft = np.fft.fft2(signal, s=(H_pad, W_pad))
    K_fft = np.fft.fft2(kernel, s=(H_pad, W_pad))
    conv = np.fft.ifft2(S_fft * K_fft)
    # Crop to 'same'
    h_start = H_k // 2
    w_start = W_k // 2
    return conv[h_start:h_start + H_s, w_start:w_start + W_s]
