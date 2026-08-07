#!/usr/bin/env python3
"""Rasterize this repository's simple chart SVGs with system libcairo."""

from __future__ import annotations

import argparse
import ctypes
from ctypes import c_char_p, c_double, c_int, c_void_p
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET


class TextExtents(ctypes.Structure):
    _fields_ = [
        ("x_bearing", c_double),
        ("y_bearing", c_double),
        ("width", c_double),
        ("height", c_double),
        ("x_advance", c_double),
        ("y_advance", c_double),
    ]


CAIRO = ctypes.CDLL("libcairo.so.2")
CAIRO.cairo_image_surface_create.argtypes = [c_int, c_int, c_int]
CAIRO.cairo_image_surface_create.restype = c_void_p
CAIRO.cairo_create.argtypes = [c_void_p]
CAIRO.cairo_create.restype = c_void_p
CAIRO.cairo_set_source_rgba.argtypes = [c_void_p, c_double, c_double, c_double, c_double]
CAIRO.cairo_rectangle.argtypes = [c_void_p, c_double, c_double, c_double, c_double]
CAIRO.cairo_arc.argtypes = [c_void_p, c_double, c_double, c_double, c_double, c_double]
CAIRO.cairo_move_to.argtypes = [c_void_p, c_double, c_double]
CAIRO.cairo_line_to.argtypes = [c_void_p, c_double, c_double]
CAIRO.cairo_set_line_width.argtypes = [c_void_p, c_double]
CAIRO.cairo_fill.argtypes = [c_void_p]
CAIRO.cairo_fill_preserve.argtypes = [c_void_p]
CAIRO.cairo_stroke.argtypes = [c_void_p]
CAIRO.cairo_save.argtypes = [c_void_p]
CAIRO.cairo_restore.argtypes = [c_void_p]
CAIRO.cairo_translate.argtypes = [c_void_p, c_double, c_double]
CAIRO.cairo_rotate.argtypes = [c_void_p, c_double]
CAIRO.cairo_select_font_face.argtypes = [c_void_p, c_char_p, c_int, c_int]
CAIRO.cairo_set_font_size.argtypes = [c_void_p, c_double]
CAIRO.cairo_text_extents.argtypes = [c_void_p, c_char_p, ctypes.POINTER(TextExtents)]
CAIRO.cairo_show_text.argtypes = [c_void_p, c_char_p]
CAIRO.cairo_surface_write_to_png.argtypes = [c_void_p, c_char_p]
CAIRO.cairo_surface_write_to_png.restype = c_int
CAIRO.cairo_destroy.argtypes = [c_void_p]
CAIRO.cairo_surface_destroy.argtypes = [c_void_p]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    return parser.parse_args()


def _number(value: str, total: float | None = None) -> float:
    if value.endswith("%"):
        if total is None:
            raise ValueError(f"percentage without total: {value}")
        return total * float(value[:-1]) / 100
    return float(value.removesuffix("px"))


def _color(value: str, opacity: float = 1.0) -> tuple[float, float, float, float]:
    if value.startswith("#") and len(value) == 4:
        value = "#" + "".join(character * 2 for character in value[1:])
    if not (value.startswith("#") and len(value) == 7):
        raise ValueError(f"unsupported color: {value}")
    return (
        int(value[1:3], 16) / 255,
        int(value[3:5], 16) / 255,
        int(value[5:7], 16) / 255,
        opacity,
    )


def _parse_declarations(value: str) -> dict[str, str]:
    declarations: dict[str, str] = {}
    for part in value.split(";"):
        if ":" not in part:
            continue
        key, item = part.split(":", 1)
        declarations[key.strip()] = item.strip()
    return declarations


def _stylesheet(root: ET.Element) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    classes: dict[str, dict[str, str]] = {}
    text_defaults = {"fill": "#222", "font-family": "Arial"}
    style = next((child for child in root if child.tag.endswith("style")), None)
    if style is None or not style.text:
        return classes, text_defaults
    for selector, body in re.findall(r"([^{}]+)\{([^{}]+)\}", style.text):
        declarations = _parse_declarations(body)
        for item in selector.split(","):
            item = item.strip()
            if item == "text":
                text_defaults.update(declarations)
            elif item.startswith("."):
                classes[item[1:]] = declarations
    return classes, text_defaults


def _settings(
    element: ET.Element,
    classes: dict[str, dict[str, str]],
    defaults: dict[str, str] | None = None,
) -> dict[str, str]:
    values = dict(defaults or {})
    for class_name in element.attrib.get("class", "").split():
        values.update(classes.get(class_name, {}))
    values.update(element.attrib)
    if "style" in element.attrib:
        values.update(_parse_declarations(element.attrib["style"]))
    return values


def _source(context: int, value: str, opacity: float = 1.0) -> None:
    CAIRO.cairo_set_source_rgba(context, *_color(value, opacity))


def _fill_and_stroke(context: int, settings: dict[str, str]) -> None:
    fill = settings.get("fill", "none")
    stroke = settings.get("stroke", "none")
    if fill != "none":
        _source(context, fill, float(settings.get("fill-opacity", "1")))
        if stroke != "none":
            CAIRO.cairo_fill_preserve(context)
        else:
            CAIRO.cairo_fill(context)
    if stroke != "none":
        _source(context, stroke, float(settings.get("stroke-opacity", "1")))
        CAIRO.cairo_set_line_width(context, float(settings.get("stroke-width", "1")))
        CAIRO.cairo_stroke(context)


def _render(input_path: Path) -> Path:
    tree = ET.parse(input_path)
    root = tree.getroot()
    width = round(_number(root.attrib["width"]))
    height = round(_number(root.attrib["height"]))
    classes, text_defaults = _stylesheet(root)
    surface = CAIRO.cairo_image_surface_create(0, width, height)
    context = CAIRO.cairo_create(surface)
    try:
        for element in root:
            tag = element.tag.rsplit("}", 1)[-1]
            if tag in {"style", "title", "desc"}:
                continue
            settings = _settings(
                element, classes, text_defaults if tag == "text" else None
            )
            if tag == "rect":
                CAIRO.cairo_rectangle(
                    context,
                    _number(settings.get("x", "0"), width),
                    _number(settings.get("y", "0"), height),
                    _number(settings["width"], width),
                    _number(settings["height"], height),
                )
                _fill_and_stroke(context, settings)
            elif tag == "line":
                CAIRO.cairo_move_to(context, float(settings["x1"]), float(settings["y1"]))
                CAIRO.cairo_line_to(context, float(settings["x2"]), float(settings["y2"]))
                _fill_and_stroke(context, settings)
            elif tag == "circle":
                CAIRO.cairo_arc(
                    context,
                    float(settings["cx"]),
                    float(settings["cy"]),
                    float(settings["r"]),
                    0,
                    2 * math.pi,
                )
                _fill_and_stroke(context, settings)
            elif tag == "text":
                content = "".join(element.itertext())
                encoded = content.encode("utf-8")
                CAIRO.cairo_save(context)
                transform = settings.get("transform", "")
                match = re.fullmatch(
                    r"rotate\(([-+0-9.]+) ([-+0-9.]+) ([-+0-9.]+)\)",
                    transform,
                )
                if match:
                    angle, center_x, center_y = map(float, match.groups())
                    CAIRO.cairo_translate(context, center_x, center_y)
                    CAIRO.cairo_rotate(context, math.radians(angle))
                    CAIRO.cairo_translate(context, -center_x, -center_y)
                family = settings.get("font-family", "Arial").split(",")[0]
                weight = 1 if float(settings.get("font-weight", "400")) >= 600 else 0
                CAIRO.cairo_select_font_face(context, family.encode(), 0, weight)
                CAIRO.cairo_set_font_size(context, float(settings.get("font-size", "12")))
                extents = TextExtents()
                CAIRO.cairo_text_extents(context, encoded, ctypes.byref(extents))
                x = float(settings["x"])
                anchor = settings.get("text-anchor", "start")
                if anchor == "middle":
                    x -= extents.x_advance / 2
                elif anchor == "end":
                    x -= extents.x_advance
                _source(
                    context,
                    settings.get("fill", "#222"),
                    float(settings.get("fill-opacity", "1")),
                )
                CAIRO.cairo_move_to(context, x, float(settings["y"]))
                CAIRO.cairo_show_text(context, encoded)
                CAIRO.cairo_restore(context)
            else:
                raise ValueError(f"unsupported SVG element: {tag}")
        output = input_path.with_suffix(".png")
        status = CAIRO.cairo_surface_write_to_png(surface, str(output).encode())
        if status != 0:
            raise RuntimeError(f"cairo PNG status {status}: {output}")
        return output
    finally:
        CAIRO.cairo_destroy(context)
        CAIRO.cairo_surface_destroy(surface)


def main() -> None:
    for input_path in _parse_args().inputs:
        output = _render(input_path)
        print(output)


if __name__ == "__main__":
    main()
