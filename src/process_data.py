"""Image preprocessing (Appendix B.1): centre crop along the width, resize with padding to a fixed
square size while preserving the aspect ratio, then min-max colour normalisation."""
import os

import cv2
from hydra.utils import instantiate
import numpy as np


class PreProcessor:
    def __init__(self, color_norm_config=None, crop_scheme=None, ab_crop_width_fraction=0.9, ad_crop_width_fraction=0.7,
                 target_size=224, fixed_aspect_ratio=True):
        """
        Args:
            color_norm_config (dict): hydra config for the colour normalisation transform (or None).
            crop_scheme (str): "center" to centre-crop along the width, None for no cropping.
            ab_crop_width_fraction (float): fraction of the image width kept for abducted images.
            ad_crop_width_fraction (float): fraction of the image width kept for adducted images
                (the paper uses adducted images only, i.e. 0.7).
            target_size (int): output size (target_size x target_size).
            fixed_aspect_ratio (bool): rescale so the longest side equals target_size and pad the rest
                (True in the paper) instead of a plain resize.
        """
        self.color_norm_config = color_norm_config
        self.color_norm = None
        if self.color_norm_config is not None:
            self.color_norm = instantiate(self.color_norm_config)
        self.crop_scheme = crop_scheme
        self.ab_crop_width_fraction = ab_crop_width_fraction
        self.ad_crop_width_fraction = ad_crop_width_fraction
        self.target_size = target_size
        self.fixed_aspect_ratio = fixed_aspect_ratio

    def preprocess_image(self, image, image_path, color_norm=True):
        """
        Preprocess the image.
        """
        is_single_channel = image.ndim == 2
        # if single channel, add a channel dimension
        if is_single_channel:
            image = image[..., np.newaxis]

        # crop the image
        if self.crop_scheme is not None:
            image = self.crop_image(image, image_path)

        # resize the image
        if self.fixed_aspect_ratio:
            image = self.resize_image_fixed_aspect_ratio(image)
        else:
            image = self.resize_image(image)

        # apply color normalization
        if color_norm and self.color_norm is not None:
            image = self.color_norm(image=image)["image"]

        if is_single_channel: # remove channel dimension if it was added
            image = image[..., 0]
        return image

    def resize_image(self, image):
        """
        Resizes the image to target_size x target_size.
        """
        image = cv2.resize(image, (self.target_size, self.target_size))
        return image

    def resize_image_fixed_aspect_ratio(self, image):
        """
        Rescales the image fit in target_size x target_size, preserving the aspect ratio. Then pads the image so that it's target_size x target_size.
        """
        # rescale the image so that it's max dimension is target_size
        max_dim = max(image.shape)
        scale_factor = self.target_size / max_dim
        image = cv2.resize(image, None, fx=scale_factor, fy=scale_factor)
        # if image doesn't have a channel dimension, add it
        if image.ndim == 2:
            image = image[..., np.newaxis]

        # pad the image so that it's target_size x target_size
        width_gap = self.target_size - image.shape[0]
        height_gap = self.target_size - image.shape[1]
        pad_width1 = width_gap // 2
        pad_height1 = height_gap // 2
        pad_width2 = pad_width1 if width_gap % 2 == 0 else pad_width1 + 1
        pad_height2 = pad_height1 if height_gap % 2 == 0 else pad_height1 + 1
        image = np.pad(image, ((pad_width1, pad_width2), (pad_height1, pad_height2), (0, 0)), mode='constant', constant_values=0)
        return image

    def crop_image(self, image, image_path):
        position = "abducted" if "Ab" in os.path.basename(image_path) else "adducted"
        if self.crop_scheme == "center":
            image = self.center_crop(image, position)
        else:
            raise ValueError(f"Invalid crop scheme: {self.crop_scheme}")
        return image

    def center_crop(self, image, position):
        """
        Center crop the image, keeping the height the same.

        Args:
            image (np.ndarray): The image to crop.
            position (str): The position of the image (abducted or adducted).
        """
        width_fraction = self.ab_crop_width_fraction if position == "abducted" else self.ad_crop_width_fraction
        _, w = image.shape[:2]
        new_width = int(w * width_fraction)
        start_x = (w - new_width) // 2
        cropped_image = image[:, start_x:start_x+new_width, :]
        return cropped_image
