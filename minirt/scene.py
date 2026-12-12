from dataclasses import dataclass

from .vec import Vec


@dataclass
class Ambient:
    ratio: float
    color: Vec


@dataclass
class Camera:
    position: Vec
    direction: Vec
    fov: float


@dataclass
class Light:
    position: Vec
    ratio: float
    color: Vec


@dataclass
class Sphere:
    center: Vec
    radius: float
    color: Vec


@dataclass
class Plane:
    point: Vec
    normal: Vec
    color: Vec


@dataclass
class Cylinder:
    center: Vec
    axis: Vec
    radius: float
    height: float
    color: Vec


Shape = Sphere | Plane | Cylinder


@dataclass
class Scene:
    ambient: Ambient
    camera: Camera
    lights: list[Light]
    objects: list[Shape]
