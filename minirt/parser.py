from math import isfinite
from pathlib import Path

import numpy as np

from .errors import SceneFormatError
from .scene import Ambient, Camera, Cylinder, Light, Plane, Scene, Shape, Sphere
from .vec import Vec, normalize


def number(value: str) -> float:
    n = float(value)
    if not isfinite(n):
        raise ValueError("число должно быть конечным")
    return n


def vector(value: str) -> Vec:
    x, y, z = (number(v) for v in value.split(","))
    return np.array([x, y, z], dtype=np.float64)


def direction(value: str) -> Vec:
    v = vector(value)
    if np.any(np.abs(v) > 1) or not np.any(v):
        raise ValueError("направление должно быть ненулевым, компоненты в [-1, 1]")
    return normalize(v)


def color(value: str) -> Vec:
    x, y, z = (int(v) for v in value.split(","))
    if not all(0 <= v <= 255 for v in (x, y, z)):
        raise ValueError("цвет должен быть в диапазоне 0..255")
    return np.array([x, y, z], dtype=np.float64) / 255


def ratio(value: str) -> float:
    n = number(value)
    if not 0 <= n <= 1:
        raise ValueError("яркость должна быть в диапазоне 0..1")
    return n


def positive(value: str) -> float:
    n = number(value)
    if n <= 0:
        raise ValueError("размер должен быть положительным")
    return n


def parse_scene_text(text: str) -> Scene:
    ambient = None
    camera = None
    lights: list[Light] = []
    objects: list[Shape] = []
    counts = {"A": 2, "C": 3, "L": 3, "sp": 3, "pl": 3, "cy": 5}
    for i, raw in enumerate(text.splitlines(), 1):
        fields = raw.split("#", 1)[0].split()
        if not fields:
            continue
        key, *p = fields
        try:
            if key not in counts:
                raise ValueError(f"неизвестный элемент {key}")
            if len(p) != counts[key]:
                raise ValueError(
                    f"у элемента {key} ожидается {counts[key]} полей, получено {len(p)}"
                )
            if key == "A":
                if ambient is not None:
                    raise ValueError("повтор элемента A")
                ambient = Ambient(ratio(p[0]), color(p[1]))
            elif key == "C":
                if camera is not None:
                    raise ValueError("повтор элемента C")
                fov = number(p[2])
                if not 0 < fov < 180:
                    raise ValueError("угол обзора должен быть в диапазоне (0, 180)")
                camera = Camera(vector(p[0]), direction(p[1]), fov)
            elif key == "L":
                lights.append(Light(vector(p[0]), ratio(p[1]), color(p[2])))
            elif key == "sp":
                objects.append(Sphere(vector(p[0]), positive(p[1]) / 2, color(p[2])))
            elif key == "pl":
                objects.append(Plane(vector(p[0]), direction(p[1]), color(p[2])))
            elif key == "cy":
                objects.append(
                    Cylinder(
                        vector(p[0]),
                        direction(p[1]),
                        positive(p[2]) / 2,
                        positive(p[3]),
                        color(p[4]),
                    )
                )
        except ValueError as exc:
            raise SceneFormatError(f"строка {i}: {exc}") from exc
    if ambient is None or camera is None or not lights:
        raise SceneFormatError("обязательны A, C и хотя бы один L")
    return Scene(ambient, camera, lights, objects)


def parse_scene(path: str | Path) -> Scene:
    path = Path(path)
    if path.suffix != ".rt":
        raise SceneFormatError("ожидается файл .rt")
    return parse_scene_text(path.read_text(encoding="utf-8"))
