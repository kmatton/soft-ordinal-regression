"""Custom image transforms.

``ColorNormalization01`` is applied once during preprocessing (min-max scaling of pixel intensities,
Appendix B.1). ``CircularViewTransform`` is a training-time augmentation that simulates the black
circular border present in some endoscope images (Appendix B.2).
"""
import numpy as np
from albumentations.core.transforms_interface import DualTransform
from albumentations.core.transforms_interface import ImageOnlyTransform


class ColorNormalization01(ImageOnlyTransform):
    def __init__(self, p=1.0, pct=0.999):
        super().__init__(p=p)
        self.pct = pct

    def get_params_dependent_on_data(self, params, data):
        img = data['image']
        # get all pixels excluding white and black pixels
        img_dp = img[img != 255]
        img_dp = img_dp[img_dp != 0]
        # get upper percentile (excluding black and white pixels)
        img_max = np.quantile(img_dp, self.pct)
        # get min
        img_min = np.min(img)
        return {"img_max": img_max, "img_min": img_min}

    def apply(self, img, img_max, img_min, **params):
        # normalize the image
        img = img.astype(np.float32)
        img_norm = (img - img_min) / (img_max - img_min)
        clipped_img = np.clip(img_norm, 0, 1)
        return clipped_img


class CircularViewTransform(DualTransform):
    def __init__(self, p=0.5, circle_size_mean=1.2, circle_size_std=0.1):
        super().__init__(p=p)
        self.circle_size_mean = circle_size_mean
        self.circle_size_std = circle_size_std

    @staticmethod
    def _create_circular_mask(height, width, circle_size):
        # Calculate circle dimensions
        circle_diameter = int(min(width, height) * circle_size)
        circle_radius = circle_diameter // 2

        # Calculate circle center
        center_x = width // 2
        center_y = height // 2

        # Create coordinate grids
        y, x = np.ogrid[:height, :width]

        # Create circular mask
        circle_mask = (x - center_x)**2 + (y - center_y)**2 <= circle_radius**2
        return circle_mask

    @staticmethod
    def _apply_circular_mask(img, circle_mask):
        img[circle_mask == 0] = 0
        return img

    def get_params_dependent_on_data(self, params, data):
        height, width = data['image'].shape[:2]
        circle_size = np.random.normal(self.circle_size_mean, self.circle_size_std)
        circle_mask = CircularViewTransform._create_circular_mask(height, width, circle_size)
        return {"circle_mask": circle_mask}

    def apply(self, img, circle_mask, **params):
        return CircularViewTransform._apply_circular_mask(img, circle_mask)

    def apply_to_mask(self, mask, circle_mask, **params):
        return CircularViewTransform._apply_circular_mask(mask, circle_mask)
