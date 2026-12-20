#!/usr/bin/env python3
"""Small, dependency-light chart helpers (Pillow only).

The Raspberry Pi has no matplotlib, so every figure in this project is drawn
with Pillow.  No Chinese characters are used in charts because the report
template requires English-only figures.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

_FONT_FILES = {
    False: [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ],
    True: [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
}


def _font(size: int, bold: bool = False):
    for candidate in _FONT_FILES[bold]:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def _dashed_line(draw, points, fill, width, dash=14, gap=8):
    """Draw a polyline with dashes; preserves gaps between segments."""
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        dx, dy = x1 - x0, y1 - y0
        length = (dx * dx + dy * dy) ** 0.5
        if length == 0:
            continue
        ux, uy = dx / length, dy / length
        pos = 0.0
        while pos < length:
            end = min(pos + dash, length)
            draw.line(
                [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
                fill=fill,
                width=width,
            )
            pos += dash + gap


def line_chart(
    path,
    title: str,
    x_labels: list[str],
    series: list[dict],
    y_label: str = "",
    width: int = 1400,
    height: int = 780,
    y_range: tuple[float, float] | None = None,
    x_tick_count: int = 8,
    footnote: str | None = None,
    legend: bool = True,
):
    """Render a multi-series line chart and save it as PNG.

    Each series is ``{"name": str, "values": [float | None, ...],
    "color": "#rrggbb", "width": int, "dash": bool}``.
    """
    if not series:
        raise ValueError("line_chart needs at least one series")
    n = len(series[0]["values"])
    if any(len(s["values"]) != n for s in series) or len(x_labels) != n:
        raise ValueError("all series and x_labels must have the same length")
    if n < 2:
        raise ValueError("need at least two points to draw a line")

    left, right, top, bottom = 96, 30, 96, 78
    plot_w = width - left - right
    plot_h = height - top - bottom
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    f_title = _font(25, bold=True)
    f_label = _font(16)
    f_tick = _font(13)
    f_legend = _font(14)
    f_foot = _font(12)

    # y range
    if y_range is not None:
        ymin, ymax = map(float, y_range)
    else:
        values = [v for s in series for v in s["values"] if v is not None]
        if not values:
            raise ValueError("no finite values to plot")
        ymin, ymax = min(values), max(values)
        span = ymax - ymin if ymax > ymin else (abs(ymax) or 1.0)
        ymin -= span * 0.10
        ymax += span * 0.10
    if ymax <= ymin:
        ymax = ymin + 1.0

    def X(i: int) -> float:
        return left + i * plot_w / (n - 1)

    def Y(v: float) -> float:
        return top + (ymax - v) * plot_h / (ymax - ymin)

    # title and y label
    tw, _ = _text_size(draw, title, f_title)
    draw.text(((width - tw) / 2, 16), title, fill="#1a1a1a", font=f_title)
    draw.text((left, 54), y_label, fill="#333333", font=f_label)

    # horizontal grid + y ticks
    for k in range(5):
        yv = ymin + (ymax - ymin) * k / 4.0
        py = Y(yv)
        draw.line([(left, py), (left + plot_w, py)], fill="#d9d9d9", width=1)
        label = f"{yv:.1f}" if (ymax - ymin) < 12 else f"{yv:.0f}"
        lw, lh = _text_size(draw, label, f_tick)
        draw.text((left - 10 - lw, py - lh / 2 - 1), label, fill="#444444", font=f_tick)

    # x ticks
    count = min(max(2, x_tick_count), n)
    tick_idx = sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})
    for i in tick_idx:
        px = X(i)
        draw.line([(px, top), (px, top + plot_h)], fill="#eeeeee", width=1)
        label = x_labels[i]
        lw, lh = _text_size(draw, label, f_tick)
        draw.text((px - lw / 2, top + plot_h + 10), label, fill="#444444", font=f_tick)

    draw.rectangle([left, top, left + plot_w, top + plot_h], outline="#888888", width=1)

    # clip lines to plot rectangle by rendering on a layer and masking border
    for idx, s in enumerate(series):
        color = s.get("color", PALETTE[idx % len(PALETTE)])
        lw = int(s.get("width", 2))
        pts = []
        for i, v in enumerate(s["values"]):
            if v is None or v != v:
                if len(pts) > 1:
                    if s.get("dash"):
                        _dashed_line(draw, pts, color, lw)
                    else:
                        draw.line(pts, fill=color, width=lw, joint="curve")
                pts = []
            else:
                vv = min(max(v, ymin), ymax)
                pts.append((X(i), Y(vv)))
        if len(pts) > 1:
            if s.get("dash"):
                _dashed_line(draw, pts, color, lw)
            else:
                draw.line(pts, fill=color, width=lw, joint="curve")

    # legend (inside the plot, top-left)
    if legend:
        x0, y0 = left + 14, top + 12
        pad = 8
        rows = []
        row, row_w = [], 0
        max_w = plot_w - 28
        for idx, s in enumerate(series):
            name = s.get("name", f"series {idx + 1}")
            tw_, th_ = _text_size(draw, name, f_legend)
            item_w = 30 + 6 + tw_ + 18
            if row and row_w + item_w > max_w:
                rows.append(row)
                row, row_w = [], 0
            row.append((idx, s, name, item_w))
            row_w += item_w
        if row:
            rows.append(row)
        box_h = len(rows) * 24 + 10
        box_w = max(sum(item[3] for item in r) for r in rows) + 2 * pad
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=6,
                               fill=(255, 255, 255), outline="#c8c8c8")
        for r_i, r in enumerate(rows):
            cx = x0 + pad
            cy = y0 + 6 + r_i * 24
            for idx, s, name, item_w in r:
                color = s.get("color", PALETTE[idx % len(PALETTE)])
                if s.get("dash"):
                    _dashed_line(draw, [(cx, cy + 9), (cx + 26, cy + 9)], color, 2, 8, 5)
                else:
                    draw.line([(cx, cy + 9), (cx + 26, cy + 9)], fill=color, width=3)
                draw.text((cx + 32, cy), name, fill="#222222", font=f_legend)
                cx += item_w

    if footnote:
        draw.text((left, height - 26), footnote, fill="#666666", font=f_foot)
    img.save(path, "PNG", optimize=True)


def scatter_plot(
    path,
    title: str,
    series: list[dict],
    x_label: str,
    y_label: str,
    width: int = 1180,
    height: int = 860,
    footnote: str | None = None,
):
    """Scatter chart with a 1:1 reference line.

    Each series is ``{"name", "x", "y", "color", "radius"}``.
    """
    left, right, top, bottom = 100, 30, 92, 76
    plot_w = width - left - right
    plot_h = height - top - bottom
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    f_title = _font(24, bold=True)
    f_label = _font(15)
    f_tick = _font(13)
    f_legend = _font(14)
    f_foot = _font(12)

    xs = [v for s in series for v in s["x"]]
    ys = [v for s in series for v in s["y"]]
    lo = min(min(xs), min(ys))
    hi = max(max(xs), max(ys))
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.06
    hi += span * 0.06
    span = hi - lo

    def X(v):
        return left + (v - lo) * plot_w / span

    def Y(v):
        return top + (hi - v) * plot_h / span

    tw, _ = _text_size(draw, title, f_title)
    draw.text(((width - tw) / 2, 16), title, fill="#1a1a1a", font=f_title)
    draw.text((left, 52), y_label, fill="#333333", font=f_label)
    label_w, _ = _text_size(draw, x_label, f_label)
    draw.text((left + plot_w / 2 - label_w / 2, height - 44), x_label, fill="#333333", font=f_label)

    for k in range(5):
        v = lo + span * k / 4.0
        py = Y(v)
        px = X(v)
        draw.line([(left, py), (left + plot_w, py)], fill="#d9d9d9", width=1)
        draw.line([(px, top), (px, top + plot_h)], fill="#d9d9d9", width=1)
        lab = f"{v:.2f}"
        lw, lh = _text_size(draw, lab, f_tick)
        draw.text((left - 10 - lw, py - lh / 2 - 1), lab, fill="#444444", font=f_tick)
        draw.text((px - lw / 2, top + plot_h + 10), lab, fill="#444444", font=f_tick)

    # reference 1:1 line
    draw.line([(X(lo), Y(lo)), (X(hi), Y(hi))], fill="#777777", width=2)
    tw1, _ = _text_size(draw, "ideal (y = x)", f_foot)
    draw.text((X(hi) - tw1 - 8, Y(hi) + 6), "ideal (y = x)", fill="#666666", font=f_foot)

    for s in series:
        color = s.get("color", "#1f77b4")
        radius = int(s.get("radius", 4))
        for x, y in zip(s["x"], s["y"]):
            cx, cy = X(x), Y(y)
            draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius],
                         fill=color, outline="white")
    draw.rectangle([left, top, left + plot_w, top + plot_h], outline="#888888", width=1)

    # legend top-left
    x0, y0 = left + 14, top + 12
    box_w, box_h = 280, 12 + 24 * len(series)
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=6,
                           fill=(255, 255, 255), outline="#c8c8c8")
    for i, s in enumerate(series):
        cy = y0 + 8 + i * 24
        color = s.get("color", "#1f77b4")
        draw.ellipse([x0 + 10, cy + 3, x0 + 20, cy + 13], fill=color)
        draw.text((x0 + 30, cy), s.getName() if hasattr(s, "getName") else s["name"],
                  fill="#222222", font=f_legend)

    if footnote:
        draw.text((left, height - 24), footnote, fill="#666666", font=f_foot)
    img.save(path, "PNG", optimize=True)
