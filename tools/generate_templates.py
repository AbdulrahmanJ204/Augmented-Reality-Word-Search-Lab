"""One-time tool: render A-Z in every template font and save the images.

Run:  uv run python tools/generate_templates.py
The output goes to src/ar_wordsearch/assets/templates/ and is committed to git,
so nobody else needs Pillow or the fonts.
"""

import io

from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.assets.fonts import (LETTERS, TEMPLATE_DIR, TEMPLATE_FONTS,
                                        ensure_fonts, read_font_bytes)

FONT_PX = 128  # font size; large, so the Reader can shrink without losing detail
CANVAS = 192  # canvas size; leaves room so no letter is clipped


def render_letter(font_bytes: bytes, letter: str) -> Image.Image:
    font = ImageFont.truetype(io.BytesIO(font_bytes), FONT_PX)
    image = Image.new("L", (CANVAS, CANVAS), 0)  # black background
    ImageDraw.Draw(image).text(
        (CANVAS / 2, CANVAS / 2), letter, fill=255, font=font, anchor="mm"
    )
    return image  # letter = 255, like the binary images


def main() -> None:
   
    ensure_fonts()  
    for font_name in TEMPLATE_FONTS:
        font_bytes = read_font_bytes(font_name)
        folder = TEMPLATE_DIR / font_name
        folder.mkdir(parents=True, exist_ok=True)
        for letter in LETTERS:
            render_letter(font_bytes, letter).save(folder / f"{letter}.png")
        print(f"{font_name}: {len(LETTERS)} letters")


if __name__ == "__main__":
    main()
