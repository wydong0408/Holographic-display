import torch
import torch.nn.functional as F

from wave_propagation import propagation_ASM

def stochastic_gradient_descent(illu_field,
                                target_amp,
                                num_iters,
                                prop_dist,
                                wavelength,
                                pixel_pitch: float,
                                *,
                                linear_conv: bool = True,
                                random_init: bool = True,
                                lr: float = 0.1,
                                analytic_scale: bool = True,
                                dtype: torch.dtype = torch.complex64,
                                device=None):

    """Optimize a phase-only hologram for a target amplitude using Adam.

    Parameters
    ----------
    illu_field : torch.Tensor
        Illumination field at the SLM plane, with shape `(H_slm, W_slm)`.
    target_amp : torch.Tensor
        Target amplitude in the reconstruction ROI, with shape `(H_target, W_target)`.
    num_iters : int
        Number of optimization iterations.
    prop_dist : float or scalar torch.Tensor
        Propagation distance in millimetres.
    wavelength : float or scalar torch.Tensor
        Wavelength in millimetres.
    pixel_pitch : float
        Spatial sampling interval in millimetres per pixel.
    linear_conv : bool, optional
        Zero-pad each spatial dimension to twice its original size to reduce circular-convolution artifacts.
    random_init : bool, optional
        Use random phase initialization; otherwise use a spatially uniform phase.
    lr : float, optional
        Learning rate for Adam.
    analytic_scale : bool, optional
        Use the least-squares amplitude scale; otherwise optimize the scale with Adam.
    dtype : torch.dtype, optional
        Complex computation type: `torch.complex64` or `torch.complex128`.
    device : torch.device, str, or None, optional
        Computation device. If `None`, the device of `illu_field` is retained.

    Returns
    -------
    wrapped_phase : torch.Tensor
        Optimized SLM phase pattern in radians, wrapped to `[-pi, pi]` and returned on the CPU.

    """

    if not torch.is_tensor(illu_field):
        raise TypeError("illu_field must be a torch.Tensor.")

    if illu_field.ndim != 2:
        raise ValueError("illu_field must have shape (H_slm, W_slm).")

    if dtype not in (torch.complex64, torch.complex128):
        raise TypeError("dtype must be torch.complex64 or torch.complex128.")

    if device is None:
        device = illu_field.device

    device = torch.device(device)
    real_type = torch.float32 if dtype == torch.complex64 else torch.float64
    eps = torch.finfo(real_type).eps

    illu_field = illu_field.to(device=device, dtype=dtype).detach()
    target_amp = torch.as_tensor(target_amp, dtype=real_type, device=device).detach()

    if target_amp.ndim != 2:
        raise ValueError("target_amp must have shape (H_target, W_target).")

    slm_height, slm_width = illu_field.shape
    target_height, target_width = target_amp.shape

    recon_height = 2 * slm_height if linear_conv else slm_height
    recon_width = 2 * slm_width if linear_conv else slm_width

    if target_height > recon_height or target_width > recon_width:
        raise ValueError("The target ROI cannot exceed the propagated field dimensions.")

    top = (recon_height - target_height) // 2
    left = (recon_width - target_width) // 2

    if random_init:
        slm_phase = torch.rand(slm_height, slm_width, dtype=real_type, device=device)
    else:
        slm_phase = torch.ones(slm_height, slm_width, dtype=real_type, device=device)

    slm_phase.requires_grad_(True)
    params = [{"params": [slm_phase], "lr": lr}]

    if analytic_scale:
        scale_param = None
    else:
        scale_param = torch.tensor(1.0, dtype=real_type, device=device, requires_grad=True)
        params.append({"params": [scale_param], "lr": lr})

    optimizer = torch.optim.Adam(params)

    for _ in range(num_iters):
        optimizer.zero_grad()

        slm_field = torch.exp(1j * slm_phase * 2.0 * torch.pi) * illu_field
        recon_field = propagation_ASM(slm_field, prop_dist, wavelength, pixel_pitch, linear_conv=linear_conv, crop=False, dtype=dtype, device=device)
        recon_amp = recon_field.abs()[top:top + target_height, left:left + target_width]

        if analytic_scale:
            with torch.no_grad():
                scale = torch.sum(recon_amp * target_amp) / torch.sum(recon_amp.square()).clamp_min(eps)
        else:
            scale = scale_param

        loss = torch.mean((scale * recon_amp - target_amp) ** 2)
        loss.backward()
        optimizer.step()

    raw_phase = slm_phase.detach() * 2.0 * torch.pi
    wrapped_phase = torch.angle(torch.exp(1j * raw_phase))

    return wrapped_phase.cpu()


def gerchberg_saxton(illu_field,
                     target_amp,
                     num_iters,
                     prop_dist,
                     wavelength,
                     pixel_pitch: float,
                     *,
                     linear_conv: bool = True,
                     random_init: bool = True,
                     dtype: torch.dtype = torch.complex64,
                     device=None):
    """Retrieve a phase-only SLM modulation using Gerchberg-Saxton iterations.

    Parameters
    ----------
    illu_field : torch.Tensor
        Illumination field at the SLM plane, with shape `(H_slm, W_slm)`.
    target_amp : torch.Tensor
        Target amplitude in the reconstruction ROI, with shape `(H_target, W_target)`.
    num_iters : int
        Number of alternating-projection iterations.
    prop_dist : float or scalar torch.Tensor
        Propagation distance in millimetres.
    wavelength : float or scalar torch.Tensor
        Wavelength in millimetres.
    pixel_pitch : float
        Spatial sampling interval in millimetres per pixel.
    linear_conv : bool, optional
        Zero-pad each spatial dimension to twice its original size to reduce circular-convolution artifacts.
    random_init : bool, optional
        Use random phase initialization; otherwise use a spatially uniform phase.
    dtype : torch.dtype, optional
        Complex computation type: `torch.complex64` or `torch.complex128`.
    device : torch.device, str, or None, optional
        Computation device. If `None`, the device of `illu_field` is retained.

    Returns
    -------
    slm_field : torch.Tensor
        Unit-magnitude complex SLM modulation returned on the CPU.

    """

    if not torch.is_tensor(illu_field):
        raise TypeError("illu_field must be a torch.Tensor.")

    if illu_field.ndim != 2:
        raise ValueError("illu_field must have shape (H_slm, W_slm).")

    if dtype not in (torch.complex64, torch.complex128):
        raise TypeError("dtype must be torch.complex64 or torch.complex128.")

    if device is None:
        device = illu_field.device

    device = torch.device(device)
    real_type = torch.float32 if dtype == torch.complex64 else torch.float64
    eps = torch.finfo(real_type).eps

    illu_field = illu_field.to(device=device, dtype=dtype).detach()
    target_amp = torch.as_tensor(target_amp, dtype=real_type, device=device).detach()

    if target_amp.ndim != 2:
        raise ValueError("target_amp must have shape (H_target, W_target).")

    slm_height, slm_width = illu_field.shape
    target_height, target_width = target_amp.shape

    recon_height = 2 * slm_height if linear_conv else slm_height
    recon_width = 2 * slm_width if linear_conv else slm_width

    if target_height > recon_height or target_width > recon_width:
        raise ValueError("The target ROI cannot exceed the propagated field dimensions.")

    top = (recon_height - target_height) // 2
    left = (recon_width - target_width) // 2

    if random_init:
        slm_phase = torch.rand(slm_height, slm_width, dtype=real_type, device=device)
    else:
        slm_phase = torch.ones(slm_height, slm_width, dtype=real_type, device=device)

    slm_field = torch.exp(1j * slm_phase * 2.0 * torch.pi)

    with torch.no_grad():
        for _ in range(num_iters):
            input_field = slm_field * illu_field
            recon_field = propagation_ASM(input_field, prop_dist, wavelength, pixel_pitch, linear_conv=linear_conv, crop=False, dtype=dtype, device=device)

            recon_amp = recon_field.abs()
            recon_phase = recon_field.angle()
            roi_amp = recon_amp[top:top + target_height, left:left + target_width]

            scale = roi_amp.mean() / target_amp.mean().clamp_min(eps)
            recon_amp[top:top + target_height, left:left + target_width] = scale * target_amp
            constrained_field = recon_amp * torch.exp(1j * recon_phase)

            backprop_field = propagation_ASM(constrained_field, -prop_dist, wavelength, pixel_pitch, linear_conv=False, crop=False, dtype=dtype, device=device)

            slm_top = (backprop_field.shape[0] - slm_height) // 2
            slm_left = (backprop_field.shape[1] - slm_width) // 2
            slm_field = backprop_field[slm_top:slm_top + slm_height, slm_left:slm_left + slm_width]

            slm_field = slm_field * torch.conj(illu_field)
            slm_field = torch.exp(1j * torch.angle(slm_field))

    return slm_field.cpu()


def SGD_cplx(illu_field,
             target_amp,
             target_phase,
             num_iters,
             prop_dist,
             wavelength,
             pixel_pitch,
             lr_scale,
             lr_amp,
             lr_phase,
             *,
             linear_conv=True,
             random_init=True,
             dtype=torch.complex64,
             device=None):
    """Optimize a complex SLM modulation for a target complex field using Adam.

    Parameters
    ----------
    illu_field : torch.Tensor
        Illumination field at the SLM plane, with shape `(H_slm, W_slm)`.
    target_amp : torch.Tensor
        Target amplitude in the reconstruction ROI, with shape `(H_target, W_target)`.
    target_phase : torch.Tensor
        Target phase in radians, with the same shape as `target_amp`.
    num_iters : int
        Number of optimization iterations.
    prop_dist : float or scalar torch.Tensor
        Propagation distance in millimetres.
    wavelength : float or scalar torch.Tensor
        Wavelength in millimetres.
    pixel_pitch : float
        Spatial sampling interval in millimetres per pixel.
    lr_scale : float
        Learning rate for the global input-field scale.
    lr_amp : float
        Learning rate for the SLM amplitude.
    lr_phase : float
        Learning rate for the SLM phase.
    linear_conv : bool, optional
        Zero-pad each spatial dimension to twice its original size to reduce circular-convolution artifacts.
    random_init : bool, optional
        Use random phase initialization; otherwise use a spatially uniform phase.
    dtype : torch.dtype, optional
        Complex computation type: `torch.complex64` or `torch.complex128`.
    device : torch.device, str, or None, optional
        Computation device. If `None`, the device of `illu_field` is retained.

    Returns
    -------
    wrapped_phase : torch.Tensor
        Optimized SLM phase in radians, wrapped to `[-pi, pi]` and returned on the CPU.
    slm_amp : torch.Tensor
        Non-negative SLM amplitude parameter returned on the CPU.
    scale : torch.Tensor
        Positive global input-field scale returned on the CPU.

    """

    if not torch.is_tensor(illu_field):
        raise TypeError("illu_field must be a torch.Tensor.")

    if illu_field.ndim != 2:
        raise ValueError("illu_field must have shape (H_slm, W_slm).")

    if dtype not in (torch.complex64, torch.complex128):
        raise TypeError("dtype must be torch.complex64 or torch.complex128.")

    if device is None:
        device = illu_field.device

    device = torch.device(device)
    real_type = torch.float32 if dtype == torch.complex64 else torch.float64
    min_scale = torch.finfo(real_type).eps

    illu_field = illu_field.to(device=device, dtype=dtype).detach()
    target_amp = torch.as_tensor(target_amp, dtype=real_type, device=device).detach()
    target_phase = torch.as_tensor(target_phase, dtype=real_type, device=device).detach()

    if target_amp.ndim != 2 or target_phase.shape != target_amp.shape:
        raise ValueError("target_amp and target_phase must have the same two-dimensional shape.")

    slm_height, slm_width = illu_field.shape
    target_height, target_width = target_amp.shape

    recon_height = 2 * slm_height if linear_conv else slm_height
    recon_width = 2 * slm_width if linear_conv else slm_width

    if target_height > recon_height or target_width > recon_width:
        raise ValueError("The target ROI cannot exceed the propagated field dimensions.")

    top = (recon_height - target_height) // 2
    left = (recon_width - target_width) // 2

    if random_init:
        slm_phase = torch.rand(slm_height, slm_width, dtype=real_type, device=device)
    else:
        slm_phase = torch.ones(slm_height, slm_width, dtype=real_type, device=device)

    slm_phase.requires_grad_(True)
    slm_amp = torch.ones(slm_height, slm_width, dtype=real_type, device=device, requires_grad=True)
    scale = torch.tensor(1.0, dtype=real_type, device=device, requires_grad=True)
    target_field = target_amp * torch.exp(1j * target_phase)

    params = [
        {"params": [slm_phase], "lr": lr_phase},
        {"params": [slm_amp], "lr": lr_amp},
        {"params": [scale], "lr": lr_scale},
    ]

    optimizer = torch.optim.Adam(params)

    for _ in range(num_iters):
        optimizer.zero_grad()

        slm_field = slm_amp * torch.exp(1j * 2.0 * torch.pi * slm_phase)
        input_field = scale * slm_field * illu_field

        recon_field = propagation_ASM(input_field, prop_dist, wavelength, pixel_pitch, linear_conv=linear_conv, crop=False, dtype=dtype, device=device)
        recon_roi = recon_field[top:top + target_height, left:left + target_width]

        loss = torch.mean(torch.abs(recon_roi - target_field) ** 2)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            slm_amp.clamp_(min=0.0)
            scale.clamp_(min=min_scale)

    raw_phase = slm_phase.detach() * 2.0 * torch.pi
    wrapped_phase = torch.angle(torch.exp(1j * raw_phase))

    return wrapped_phase.cpu(), slm_amp.detach().cpu(), scale.detach().cpu()


def Hybrid_GS_SGD(illu_field,
                       target_amp,
                       target_phase,
                       num_iters,
                       prop_dist,
                       wavelength,
                       pixel_pitch,
                       lr_phase,
                       *,
                       linear_conv=True,
                       target_phase_init=True,
                       random_init=True,
                       dtype=torch.complex64,
                       device=None):

    """Optimize a target-plane trial phase under a finite-aperture complex-field constraint.

    Parameters
    ----------
    illu_field : torch.Tensor
        Illumination field with shape `(H_slm, W_slm)`.
    target_amp : torch.Tensor
        Target-plane amplitude with shape `(H_target, W_target)`.
    target_phase : torch.Tensor
        Target-plane phase in radians, with the same shape as `target_amp`.
    num_iters : int
        Number of optimization iterations.
    prop_dist : float or scalar torch.Tensor
        Propagation distance in millimetres.
    wavelength : float or scalar torch.Tensor
        Wavelength in millimetres.
    pixel_pitch : float
        Spatial sampling interval in millimetres per pixel.
    lr_phase : float
        Learning rate for the target-plane trial phase.
    linear_conv : bool, optional
        Zero-pad each spatial dimension to twice its original size to reduce circular-convolution artifacts.
    target_phase_init : bool, optional
        Initialize the trial phase from `target_phase`.
    random_init : bool, optional
        Use random initialization when `target_phase_init=False`; otherwise use a spatially uniform phase.
    dtype : torch.dtype, optional
        Complex computation type: `torch.complex64` or `torch.complex128`.
    device : torch.device, str, or None, optional
        Computation device. If `None`, the device of `illu_field` is retained.

    Returns
    -------
    slm_field : torch.Tensor
        Complex SLM modulation derived from the optimized trial phase and returned on the CPU.

    """

    if not torch.is_tensor(illu_field):
        raise TypeError("illu_field must be a torch.Tensor.")

    if illu_field.ndim != 2:
        raise ValueError("illu_field must have shape (H_slm, W_slm).")

    if dtype not in (torch.complex64, torch.complex128):
        raise TypeError("dtype must be torch.complex64 or torch.complex128.")

    if device is None:
        device = illu_field.device

    device = torch.device(device)
    real_type = torch.float32 if dtype == torch.complex64 else torch.float64

    illu_field = illu_field.to(device=device, dtype=dtype).detach()
    target_amp = torch.as_tensor(target_amp, dtype=real_type, device=device).detach()
    target_phase = torch.as_tensor(target_phase, dtype=real_type, device=device).detach()

    if target_amp.ndim != 2 or target_phase.shape != target_amp.shape:
        raise ValueError("target_amp and target_phase must have the same two-dimensional shape.")

    slm_height, slm_width = illu_field.shape
    target_height, target_width = target_amp.shape
    target_field = target_amp * torch.exp(1j * target_phase)

    backprop_height = 2 * target_height if linear_conv else target_height
    backprop_width = 2 * target_width if linear_conv else target_width

    if slm_height > backprop_height or slm_width > backprop_width:
        raise ValueError("The SLM aperture cannot exceed the back-propagated field dimensions.")

    crop_top = (backprop_height - slm_height) // 2
    crop_left = (backprop_width - slm_width) // 2
    crop_bottom = backprop_height - slm_height - crop_top
    crop_right = backprop_width - slm_width - crop_left

    if target_phase_init:
        trial_phase = target_phase.clone()
    elif random_init:
        trial_phase = torch.rand(target_height, target_width, dtype=real_type, device=device) * 2.0 * torch.pi
    else:
        trial_phase = torch.ones(target_height, target_width, dtype=real_type, device=device) * 2.0 * torch.pi

    trial_phase.requires_grad_(True)
    optimizer = torch.optim.Adam([trial_phase], lr=lr_phase)

    for _ in range(num_iters):
        optimizer.zero_grad()

        trial_field = target_amp * torch.exp(1j * trial_phase)
        backprop_field = propagation_ASM(trial_field, -prop_dist, wavelength, pixel_pitch, linear_conv=linear_conv, crop=False, dtype=dtype, device=device)

        slm_output_field = backprop_field[crop_top:crop_top + slm_height, crop_left:crop_left + slm_width]
        padded_slm_field = F.pad(slm_output_field, (crop_left, crop_right, crop_top, crop_bottom))

        recon_field = propagation_ASM(padded_slm_field, prop_dist, wavelength, pixel_pitch, linear_conv=False, crop=False, dtype=dtype, device=device)

        recon_top = (recon_field.shape[0] - target_height) // 2
        recon_left = (recon_field.shape[1] - target_width) // 2
        recon_roi = recon_field[recon_top:recon_top + target_height, recon_left:recon_left + target_width]

        loss = torch.mean(torch.abs(recon_roi - target_field) ** 2)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        trial_field = target_amp * torch.exp(1j * trial_phase)
        backprop_field = propagation_ASM(trial_field, -prop_dist, wavelength, pixel_pitch, linear_conv=linear_conv, crop=False, dtype=dtype, device=device)
        slm_output_field = backprop_field[crop_top:crop_top + slm_height, crop_left:crop_left + slm_width]
        slm_field = slm_output_field/illu_field

    return slm_field.cpu()