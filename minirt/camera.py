from math import radians, tan

import numpy as np

from .scene import Camera
from .vec import Vec, normalize


def camera_basis(camera: Camera) -> tuple[Vec, Vec, Vec]:
    forward = normalize(camera.direction)
    world_up = np.array([0.0, 1.0, 0.0])
    if abs(forward[1]) > 0.999999:
        world_up = np.array([0.0, 0.0, 1.0])
    right = normalize(np.cross(world_up, forward))
    up = np.cross(forward, right)
    return forward, right, up


def primary_rays(camera: Camera, width: int, height: int) -> Vec:
    forward, right, up = camera_basis(camera)
    half = tan(radians(camera.fov) / 2)
    u = (2 * (np.arange(width) + 0.5) / width - 1) * half
    v = (1 - 2 * (np.arange(height) + 0.5) / height) * half * height / width
    rays = forward + u[None, :, None] * right + v[:, None, None] * up
    return normalize(rays)
