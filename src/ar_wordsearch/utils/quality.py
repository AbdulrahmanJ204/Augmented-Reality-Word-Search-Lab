import cv2
import numpy as np


def sharpness(gray: np.ndarray) -> float:
    """How sharp the image is. Higher = sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def psnr(reference: np.ndarray, image: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB between equally sized grayscale images."""
    if reference.shape != image.shape or reference.size == 0:
        raise ValueError("PSNR requires non-empty images with matching shapes")
    difference = reference.astype(np.float32) - image.astype(np.float32)
    mse = float(np.mean(difference * difference))
    return float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))


def motion_score(previous: np.ndarray | None, current: np.ndarray) -> float:
    """How much the image changed since the previous one. 0 = identical.

    Returns 0.0 when there is no previous image or the sizes differ.
    """
    if previous is None or previous.shape != current.shape:
        return 0.0
    return float(cv2.absdiff(previous, current).mean())