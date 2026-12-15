"""Slides with text, filmed by a camera from near, from afar or not at all (LLD §13, ADR-0039)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from tools.dataset.lecture import Lecture, Passage

View = Literal["close", "far", "none"]
FRAME = (720, 576)  # PAL, as in typical AVI lecture recordings
PAGE = (1024, 768)  # the slide as the projector shows it
FONTS = Path("/usr/share/fonts/truetype/dejavu")  # dev machine (Linux)
MAX_POINTS = 4


@dataclass(frozen=True)
class Slide:
    lines: tuple[str, ...]  # title, heading, points; empty when no slide is visible
    view: View


def slide_for(lecture: Lecture, passage: Passage, rng: np.random.Generator) -> Slide:
    """The slide of a passage and how the camera shows it. Passages outside the script are
    often filmed without the slide (a digression, a greeting)."""
    if passage.chapter is None:
        view: View = "none" if rng.random() < 0.5 else "far"
    else:
        view = ("close", "far", "none")[int(rng.choice(3, p=[0.5, 0.35, 0.15]))]  # type: ignore[assignment]
    if view == "none":
        return Slide((), "none")
    points = passage.slide if passage.slide is not None else _points(lecture, passage)
    return Slide((lecture.title, passage.heading, *points), view)


def _points(lecture: Lecture, passage: Passage) -> tuple[str, ...]:
    """`term: meaning` for every term of the lecture that the passage mentions."""
    text = " ".join(s.text for s in passage.sentences).lower()
    found = [f"{t}: {m}" for t, m in lecture.terms.items() if _mentioned(t.lower(), text)]
    return tuple(found[:MAX_POINTS])


def _mentioned(term: str, text: str) -> bool:
    """Each word of the term starts a word of the text (inflected endings may differ)."""
    words = re.findall(r"[\w-]+", text)
    stems = [w[: max(len(w) - 2, min(len(w), 5))] for w in term.split()]
    return all(any(word.startswith(stem) for word in words) for stem in stems)


def film(slide: Slide, rng: np.random.Generator) -> Image.Image:
    """One camera picture: a dim room, the projection screen near or far, a lecturer."""
    room = _room(rng)
    if slide.view != "none":
        page = _page(slide.lines).convert("RGBA")
        quad = _quad(slide.view, rng)
        screen = page.transform(
            FRAME, Image.Transform.PERSPECTIVE, _coefficients(quad, PAGE), Image.Resampling.BICUBIC
        )
        blur = 0.5 if slide.view == "close" else float(rng.uniform(0.7, 1.2))
        screen = screen.filter(ImageFilter.GaussianBlur(blur))
        room.alpha_composite(_washed(screen, float(rng.uniform(0.72, 0.9))))
        if slide.view == "far":
            _lecturer(room, quad, rng)
    else:
        _lecturer(room, None, rng)
    pixels = np.asarray(room.convert("RGB"), dtype=np.float32)
    pixels += rng.normal(0, 5.0, pixels.shape[:2])[..., None]
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _page(lines: tuple[str, ...]) -> Image.Image:
    page = Image.new("RGB", PAGE, "white")
    draw = ImageDraw.Draw(page)
    title, heading, *points = lines
    draw.rectangle((0, 0, PAGE[0], 72), fill="#23395b")
    draw.text((32, 20), title, font=_font("DejaVuSans.ttf", 28), fill="white")
    y = 110
    for line in _wrap(heading, _font("DejaVuSans-Bold.ttf", 44), PAGE[0] - 64):
        draw.text((32, y), line, font=_font("DejaVuSans-Bold.ttf", 44), fill="black")
        y += 56
    y += 24
    body = _font("DejaVuSans.ttf", 30)
    for point in points:
        for n, line in enumerate(_wrap(point, body, PAGE[0] - 110)):
            if n == 0:
                draw.text((40, y), "•", font=body, fill="#23395b")
            draw.text((76, y), line, font=body, fill="black")
            y += 40
        y += 16
    return page


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        if lines and font.getlength(f"{lines[-1]} {word}") <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def _quad(view: View, rng: np.random.Generator) -> np.ndarray:
    """Corners of the screen in the frame: top left, top right, bottom right, bottom left."""
    w, h = FRAME
    if view == "close":
        x0, y0, x1, y1 = 18, 28, w - 18, h - 40
        jitter = rng.uniform(-14, 14, (4, 2))
    else:
        width = rng.uniform(330, 470)
        cx, cy = rng.uniform(width / 2 + 20, w - width / 2 - 20), rng.uniform(190, 250)
        x0, x1 = cx - width / 2, cx + width / 2
        y0, y1 = cy - width * 0.375, cy + width * 0.375
        jitter = np.zeros((4, 2))
        side = rng.uniform(0.78, 0.95)  # filmed from the side: one edge looks shorter
        shrink = (y1 - y0) * (1 - side) / 2
        if rng.random() < 0.5:
            jitter[1, 1], jitter[2, 1] = shrink, -shrink
        else:
            jitter[0, 1], jitter[3, 1] = shrink, -shrink
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    return corners + jitter


def _coefficients(quad: np.ndarray, size: tuple[int, int]) -> tuple[float, ...]:
    """PIL perspective coefficients that map frame points of `quad` to the page corners."""
    page = [(0, 0), (size[0], 0), (size[0], size[1]), (0, size[1])]
    rows, values = [], []
    for (x, y), (u, v) in zip(quad, page, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values += [u, v]
    return tuple(float(c) for c in np.linalg.solve(np.array(rows), np.array(values)))


def _washed(screen: Image.Image, contrast: float) -> Image.Image:
    """A projected picture: lower contrast, a little light from the room."""
    pixels = np.asarray(screen, dtype=np.float32)
    pixels[..., :3] = 40 + contrast * pixels[..., :3]
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), "RGBA")


def _room(rng: np.random.Generator) -> Image.Image:
    w, h = FRAME
    shade = rng.uniform(50, 80)
    y = np.linspace(0, 1, h)[:, None, None]
    wall = shade + 25 * y + np.array([8.0, 4.0, 0.0])
    pixels = np.broadcast_to(wall, (h, w, 3)).copy()
    pixels[int(h * 0.82) :] = shade * 0.6  # floor and desks
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGBA")


def _lecturer(room: Image.Image, quad: np.ndarray | None, rng: np.random.Generator) -> None:
    """A dark figure beside the screen, or in the middle when no slide is filmed."""
    w, h = FRAME
    if quad is None:
        x, scale = rng.uniform(0.3, 0.7) * w, 1.6
    else:
        left, right = quad[:, 0].min(), quad[:, 0].max()
        x = left - 40 if left > 120 else right + 40
        scale = 1.0
    draw = ImageDraw.Draw(room)
    head = 22 * scale
    top = h * 0.82 - 230 * scale
    draw.ellipse((x - head, top, x + head, top + 2 * head), fill=(30, 26, 24, 255))
    draw.rounded_rectangle(
        (x - 50 * scale, top + 2.2 * head, x + 50 * scale, h * 0.82),
        radius=int(20 * scale),
        fill=(36, 40, 52, 255),
    )
