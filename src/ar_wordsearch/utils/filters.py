import numpy as np
import cv2 as cv
DENOISE_METHODS = ["none", "avg", "gaussian", "median", "bilateral"]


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