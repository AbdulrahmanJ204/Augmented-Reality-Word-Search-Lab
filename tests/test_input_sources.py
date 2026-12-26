import cv2
import numpy as np

from ar_wordsearch.input_source import open_source
from ar_wordsearch.input_source.base import Source


def test_image_folder_source_supports_the_shared_source_interface(tmp_path):
    for index, color in enumerate(((20, 40, 60), (90, 110, 130))):
        image = np.full((48, 80, 3), color, np.uint8)
        assert cv2.imwrite(str(tmp_path / f"{index:02}.png"), image)

    source = open_source(str(tmp_path), max_width=40)
    try:
        assert isinstance(source, Source)
        info = source.info()
        assert (info.width, info.height, info.length) == (40, 24, 2)

        first = source.read()
        assert first is not None
        assert first.frame_id == 0
        assert first.image.shape == (24, 40, 3)

        source.seek(1)
        second = source.read()
        assert second is not None and second.frame_id == 1
        assert source.read() is None

        source.reset()
        assert source.read().frame_id == 0
    finally:
        source.release()
