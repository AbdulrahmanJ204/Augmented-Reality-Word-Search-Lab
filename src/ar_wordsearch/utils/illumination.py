import cv2
import numpy as np

ILLUMINATION_METHODS = ["none", "clahe", "background"]


def correct_illumination(gray: np.ndarray,**kwargs) -> np.ndarray:
    """Even out uneven lighting and shadows.

    Input/output: uint8 gray image, same size. Dark ink on light paper.
    """
    method = kwargs.get("illumination_method", "none")
    if method == "clahe":
        clahe_clip = kwargs.get("clahe_clip", 2.0)
        grid = kwargs.get("clahe_tile_grid_size", 8)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(grid, grid))
        return clahe.apply(gray)
    
    if method == "background":
        ksize = kwargs.get("background_ksize", 41)
        ksize = max(3, ksize | 1)
        background = cv2.GaussianBlur(gray, (ksize, ksize), 0)
        return cv2.divide(gray, background, scale=255)
    return gray   # STUB