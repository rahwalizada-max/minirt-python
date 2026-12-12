import numpy as np
from numpy.typing import NDArray

from .camera import primary_rays
from .scene import Scene
from .shapes import intersect, normal_at
from .vec import EPS, Vec, dot, normalize

Pixels = NDArray[np.uint8]


def trace(scene: Scene, rays: Vec, specular: bool = False) -> Vec:
    origin = scene.camera.position
    best = np.full(len(rays), np.inf)
    index = np.full(len(rays), -1, dtype=int)
    for i, obj in enumerate(scene.objects):
        t = intersect(obj, origin, rays)
        closer = t < best
        best[closer] = t[closer]
        index[closer] = i
    result = np.zeros_like(rays)
    # Обрабатываем только лучи, которые попали в объект.
    for i, obj in enumerate(scene.objects):
        mask = index == i
        if not np.any(mask):
            continue
        d = rays[mask]
        points = origin + best[mask, None] * d
        normals = normal_at(obj, points)
        normals = np.where((dot(normals, d) > 0)[:, None], -normals, normals)
        ambient = scene.ambient.ratio * scene.ambient.color * obj.color
        colors = np.broadcast_to(ambient, points.shape).copy()
        for light in scene.lights:
            to_light = light.position - points
            dist = np.sqrt(dot(to_light, to_light))
            l = normalize(to_light)
            cosine = np.maximum(0.0, dot(normals, l))
            active = (cosine > 0) & (dist > EPS)
            # Теневой луч начинается чуть выше поверхности.
            shadow_origin = points[active] + normals[active] * 0.001
            shadow_vector = light.position - shadow_origin
            shadow_dist = np.sqrt(dot(shadow_vector, shadow_vector))
            shadow_dir = normalize(shadow_vector)
            blocked = np.zeros(len(shadow_origin), dtype=bool)
            for other in scene.objects:
                t = intersect(other, shadow_origin, shadow_dir)
                blocked |= t < shadow_dist - EPS
            visible = active.copy()
            visible[active] = ~blocked
            diffuse = (cosine * visible * light.ratio)[:, None] * light.color * obj.color
            colors += diffuse
            if specular:
                h = normalize(l - d)
                shine = 0.5 * np.maximum(0, dot(normals, h)) ** 32 * visible * light.ratio
                colors += shine[:, None] * light.color
        result[mask] = colors
    return np.clip(result, 0.0, 1.0)


def render(scene: Scene, width: int = 800, height: int = 600, specular: bool = False) -> Pixels:
    rays = primary_rays(scene.camera, width, height).reshape(-1, 3)
    image = trace(scene, rays, specular)
    return (image.reshape(height, width, 3) * 255).astype(np.uint8)
