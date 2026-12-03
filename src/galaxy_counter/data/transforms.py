"""Small image transforms shared by the datasets (crop, mask, Legacy zoom)."""

import torch
import torch.nn.functional as F


def center_crop(image, crop_size: int=30):
    _, _, height, width = image.shape
    start_x = (width - crop_size) // 2
    start_y = (height - crop_size) // 2
    return image[
        :, :, start_y : start_y + crop_size, start_x : start_x + crop_size
    ]


def center_mask(image, mask_size: int=32):
    """
    Masks the center region of an image by setting pixels to 0.

    Args:
        image: torch.Tensor, shape (C, H, W) or (N, C, H, W)
        mask_size: int, size of the square mask (default: 32)

    Returns:
        torch.Tensor with same shape as input, with center region masked (set to 0)
    """
    # Handle both 3D (C, H, W) and 4D (N, C, H, W) inputs
    is_3d = len(image.shape) == 3
    if is_3d:
        image = image.unsqueeze(0)  # Add batch dimension

    _, _, height, width = image.shape
    start_x = (width - mask_size) // 2
    start_y = (height - mask_size) // 2

    # Create a copy to avoid modifying the original
    masked_image = image.clone()
    masked_image[:, :, start_y : start_y + mask_size, start_x : start_x + mask_size] = 0

    if is_3d:
        masked_image = masked_image.squeeze(0)  # Remove batch dimension

    return masked_image

def zoom_legacy_image(leg_im: torch.Tensor, factor = 0.64) -> torch.Tensor:
    """
    Zoom in the legacy images to have the same FoV as HSC

    Args:
        leg_im: torch.Tensor, shape (C, H, W) or (N, C, H, W)
        factor: zoom factor (default: 0.64)

    Returns:
        torch.Tensor with same shape as input, zoomed to match HSC FoV
    
    Note: ``round(0.64 * 48) = 31`` pixels are cut from a 48 px stamp, so the crop starts at
    pixel 8 and is centred on pixel 23 rather than 23.5. The zoomed view is therefore shifted by
    half an input pixel relative to the HSC stamp. The published models were trained with this
    behaviour, so it is kept; for new data pick crop sizes with an even margin.
    """
    # Handle both 3D (C, H, W) and 4D (N, C, H, W) inputs
    is_3d = len(leg_im.shape) == 3
    if is_3d:
        leg_im = leg_im.unsqueeze(0)  # Add batch dimension

    im_size = leg_im.shape[-1]
    new_size = round(factor * im_size)

    cropped_im = center_crop(leg_im, new_size)

    y = F.interpolate(
        cropped_im, size=(im_size, im_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,   # great for downsampling
    )

    if is_3d:
        y = y.squeeze(0)  # Remove batch dimension

    return y


