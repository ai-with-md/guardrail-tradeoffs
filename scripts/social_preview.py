"""Render docs/social-preview.png, the card GitHub shows when the repo is shared.

Same palette as the charts: the finding stated as a number, and where to read the
rest. GitHub has no API for the social preview, so the file is set in the
repository settings. Run with `python scripts/social_preview.py`.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "social-preview.png"

WIDTH, HEIGHT = 1280, 640
MARGIN = 72
SURFACE = "#111116"
INK = "#F4F1EA"
INK_2 = "#B9B5C2"
MUTED = "#85818F"
HIGHLIGHT = "#D4FF3F"
ACCENT = "#F0563F"

SANS = ["Avenir Next", "Avenir", "Helvetica Neue", "DejaVu Sans"]
MONO = ["Menlo", "DejaVu Sans Mono"]


def font(family: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """The first font of the stack that this machine has."""
    props = font_manager.FontProperties(family=family, weight="bold" if bold else "normal")
    try:
        path = font_manager.findfont(props, fallback_to_default=False)
    except ValueError:
        return ImageFont.load_default()
    return ImageFont.truetype(path, size)


def fit(draw, lines, size, family, bold=True, mono=False):
    """Largest size at which every line still fits the card."""
    limit = WIDTH - MARGIN * 2
    stack = MONO if mono else SANS
    while size > 10:
        candidate = font(stack, size, bold=bold)
        if all(draw.textlength(line, font=candidate) <= limit for line in lines):
            return candidate
        size -= 1
    return font(stack, size, bold=bold)


def main() -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), SURFACE)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, 10], fill=HIGHLIGHT)

    eyebrow = font(SANS, 30, bold=True)
    draw.text((MARGIN, 76), "guardrail-tradeoffs", font=eyebrow, fill=HIGHLIGHT)

    headline = ["How many customers does a filter", "turn away to stop one attack?"]
    head = fit(draw, headline, 66, SANS, bold=True)
    y = 140
    for line in headline:
        draw.text((MARGIN, y), line, font=head, fill=INK)
        y += int(head.size * 1.18)

    number = "127 to 721"
    big = font(SANS, 96, bold=True)
    draw.text((MARGIN, 356), number, font=big, fill=ACCENT)

    caption_left = MARGIN + draw.textlength(number, font=big) + 44
    caption = [
        "ordinary chat messages blocked for",
        "every attack the default settings",
        "stop, at one attack in 1,000 messages",
    ]
    note = font(SANS, 27)
    caption_y = 372
    for line in caption:
        draw.text((caption_left, caption_y), line, font=note, fill=INK_2)
        caption_y += int(note.size * 1.42)

    foot = font(MONO, 22)
    footer_y = HEIGHT - 74
    draw.text((MARGIN, footer_y), "github.com/ai-with-md/guardrail-tradeoffs", font=foot, fill=MUTED)
    right = "4 open filters, 21,462 public prompts"
    draw.text((WIDTH - MARGIN - draw.textlength(right, font=foot), footer_y), right, font=foot, fill=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, optimize=True)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
