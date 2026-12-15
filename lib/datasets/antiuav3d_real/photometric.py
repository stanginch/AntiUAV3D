"""Photometric augmentation for training images."""

import cv2
from numpy import random


class PhotometricDistort:
    def __call__(self, image):
        """Apply the training pipeline for brightness, contrast, saturation, hue, and channel shuffling."""
        image = image.copy()
        if random.randint(2):
            image += random.uniform(-32, 32)

        contrast_first = random.randint(2)
        if contrast_first:
            self._adjust_contrast(image)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        if random.randint(2):
            image[:, :, 1] *= random.uniform(0.5, 1.5)
        if random.randint(2):
            hue = image[:, :, 0]
            hue += random.uniform(-18.0, 18.0)
            hue[hue > 360.0] -= 360.0
            hue[hue < 0.0] += 360.0
        image = cv2.cvtColor(image, cv2.COLOR_HSV2BGR)

        if not contrast_first:
            self._adjust_contrast(image)
        if random.randint(2):
            channel_orders = ((0, 1, 2), (0, 2, 1), (1, 0, 2),
                              (1, 2, 0), (2, 0, 1), (2, 1, 0))
            image = image[:, :, channel_orders[random.randint(len(channel_orders))]]
        return image

    @staticmethod
    def _adjust_contrast(image):
        if random.randint(2):
            image *= random.uniform(0.5, 1.5)
