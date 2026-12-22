from dataclasses import dataclass

import cv2

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.models import RenderInput, RenderOutput


@dataclass
class RenderConfig:
    mirror: bool = param(False, group="Drawing", help="For webcams that mirror the image")
    line_thickness: int = param(16, group="Drawing", minimum=2, maximum=40)
    alpha: float = param(0.5, group="Drawing", minimum=0.1, maximum=1.0, step=0.05)
    pose_smoothing: float = param(0.5, group="Drawing", minimum=0.0, maximum=0.95, step=0.05, help="0 = no smoothing")


@register
class Renderer(Stage[RenderInput, RenderOutput]):
    """Draws the result on the camera frame itself.

    Overlay canvas the size of the warped grid, one semi-transparent colored thick line per found
    word through its cell centers with round ends (redrawn only when the solution changes);
    projected onto the frame with the inverse homography, with the pose smoothed over time.
    Status bar: found words in their colors, missing words in another color, state, FPS.
    Must not draw over cells covered by a hand or pen.
    """
    role = "render"
    name = "default"
    Config = RenderConfig
    is_stub = True

    def process(self, inp: RenderInput, ctx: StageContext) -> StageResult[RenderOutput]:
        # STUB: no overlay, only the state and FPS text.
        image = inp.frame.image.copy()
        cv2.putText(image, f"{inp.state}  {inp.fps:.0f} FPS  [STUB]", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return StageResult(RenderOutput(image))