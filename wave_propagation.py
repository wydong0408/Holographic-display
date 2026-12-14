import torch
import numpy as np

def propagation_ASM(input_field, prop_dist, wavelength, pixel_size, device='cpu', linear_conv=True):
    """Propagate the input field using angular spectrum method.

    Args:
        input_field: Input complex field, shape (..., H, W) or (H, W)
        prop_dist: Propagation distance (m)
        wavelength: Wavelength (m)
        pixel_size: Pixel size (m)
        device: Device to use ('cpu' or 'cuda')
        linear_conv: Whether to use linear convolution (zero-padding)

    Returns:
        torch.Tensor: Propagated field with same shape as input
        """
        # Move to device
        field = input_field.to(device)
        if field.dim() == 2:
            field = field.unsqueeze(0).unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        # Get dimensions
        batch, channel, H_in, W_in = field.shape

        # Determine padding
        if linear_conv:
            H_pad = 2 * H_in
            W_pad = 2 * W_in
        else:
            H_pad, W_pad = H_in, W_in

        # Pad input field (zero padding at end)
        if linear_conv:
            padded_field = torch.zeros(batch, channel, H_pad, W_pad, dtype=field.dtype, device=device)
            padded_field[:, :, :H_in, :W_in] = field
        else:
            padded_field = field

        # FFT
        field_fft = torch.fft.fft2(padded_field)

        # Frequency coordinates
        fx = torch.fft.fftfreq(W_pad, d=pixel_size, device=device)
        fy = torch.fft.fftfreq(H_pad, d=pixel_size, device=device)
        FX, FY = torch.meshgrid(fx, fy, indexing='xy')

        # Transfer function
        k = 2 * np.pi / wavelength
        arg = 1.0 - (wavelength ** 2) * (FX ** 2 + FY ** 2)
        # Handle evanescent waves: arg < 0 gives imaginary part
        H = torch.exp(1j * k * prop_dist * torch.sqrt(arg.to(torch.complex64)))

        # IFFT
        output_fft = field_fft * H
        output = torch.fft.ifft2(output_fft)

        # Crop to original size if linear convolution was used
        if linear_conv:
            output = output[:, :, :H_in, :W_in]
        else:
            output = output

        if squeeze_output:
            output = output.squeeze(0).squeeze(0)

        return output


def propagation_ASM_3d(input_field, prop_dist, wavelength, pixel_size, device='cpu', linear_conv=True):
    """Propagate 3D field using angular spectrum method.

    Args:
        input_field: Input complex field, shape (D, H, W) or (H, W)
        prop_dist: Propagation distance (m)
        wavelength: Wavelength (m)
        pixel_size: Pixel size (m)
        device: Device to use
        linear_conv: Whether to use linear convolution

    Returns:
        torch.Tensor: Propagated field
        """
        # Treat as 2D propagation for each depth plane
        if input_field.dim() == 3:
            D, H, W = input_field.shape
            outputs = []
            for d in range(D):
                out = propagation_ASM(input_field[d], prop_dist, wavelength, pixel_size, device, linear_conv)
                outputs.append(out)
            return torch.stack(outputs, dim=0)
        else:
            return propagation_ASM(input_field, prop_dist, wavelength, pixel_size, device, linear_conv)
