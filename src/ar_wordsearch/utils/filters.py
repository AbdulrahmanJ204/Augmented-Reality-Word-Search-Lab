import math

import cv2 as cv
import numpy as np


DENOISE_METHODS = ["none", "avg", "gaussian", "median", "bilateral"]


def motion_blur(gray: np.ndarray, length: int, angle_degrees: float) -> np.ndarray:
    """Apply a directional motion-blur kernel to a grayscale image."""
    length = max(3, int(length) | 1)
    scale = 4
    kernel_size = length * scale
    kernel = np.zeros((kernel_size, kernel_size), np.float32)
    center = (kernel_size - 1) / 2
    radius = (length - 1) * scale / 2
    angle = math.radians(angle_degrees)
    dx = radius * math.cos(angle)
    dy = radius * math.sin(angle)
    start = (round(center - dx), round(center - dy))
    end = (round(center + dx), round(center + dy))
    cv.line(kernel, start, end, 1.0, scale)
    kernel = cv.resize(kernel, (length, length), interpolation=cv.INTER_AREA)
    kernel /= kernel.sum()
    return cv.filter2D(gray, -1, kernel, borderType=cv.BORDER_REFLECT101)


def denoise(gray: np.ndarray, method: str, ksize: int, **k_args) -> np.ndarray:
    """Remove noise from a grayscale image.

    Input/output: uint8 gray image, same size.
    method: one of DENOISE_METHODS. ksize: odd kernel size.
    """
    result = gray
    ksize = max(3, ksize | 1)
    kernel = (ksize,ksize)
    if method == 'avg':
        result = cv.blur(result,kernel)
    elif method == 'gaussian':
        result = cv.GaussianBlur(result,kernel, 0)
    elif method == 'median':
        result = cv.medianBlur(result,ksize)
    elif method == 'bilateral':
        sigma_color = k_args.get("bilateral_sigma_color", 75)
        sigma_space = k_args.get("bilateral_sigma_space", 75)
        result =  cv.bilateralFilter(result, min(ksize, 9), sigma_color, sigma_space)   # diameter above 9 is too slow for 15 FPS
    return result   