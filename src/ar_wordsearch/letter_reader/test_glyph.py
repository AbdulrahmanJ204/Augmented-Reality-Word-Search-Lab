
from ar_wordsearch.utils.glyph import count_holes, normalize_glyph
from ar_wordsearch.assets.fonts import load_templates

templates = load_templates()

for font, letters in templates.items():
    print(f"\nFont: {font}")

    for letter in ["R", "P", "J", "D"]:
        glyph = normalize_glyph(letters[letter])
        holes = count_holes(glyph)

        print(f"{letter}: holes={holes}")
