import numpy as np

from .scene import Cylinder, Plane, Shape, Sphere
from .vec import EPS, Vec, dot, normalize


def roots(a: Vec, b: Vec, c: Vec) -> tuple[Vec, Vec]:
    # Уравнение a*t^2 + 2*b*t + c = 0.
    disc = b * b - a * c
    valid = (disc >= 0) & (np.abs(a) > 1e-12)
    safe = np.where(valid, a, 1.0)
    q = np.sqrt(np.maximum(disc, 0.0))
    return np.where(valid, (-b - q) / safe, -1.0), np.where(valid, (-b + q) / safe, -1.0)


def intersect_sphere(shape: Sphere, origins: Vec, directions: Vec) -> Vec:
    v = origins - shape.center
    t1, t2 = roots(dot(directions, directions), dot(v, directions), dot(v, v) - shape.radius**2)
    return np.minimum(np.where(t1 > EPS, t1, np.inf), np.where(t2 > EPS, t2, np.inf))


def intersect_plane(shape: Plane, origins: Vec, directions: Vec) -> Vec:
    den = dot(directions, shape.normal)
    valid = np.abs(den) > 1e-12
    t = dot(shape.point - origins, shape.normal) / np.where(valid, den, 1.0)
    return np.where(valid & (t > EPS), t, np.inf)


def intersect_cylinder(shape: Cylinder, origins: Vec, directions: Vec) -> Vec:
    v = origins - shape.center
    da, va = dot(directions, shape.axis), dot(v, shape.axis)
    dp = directions - da[..., None] * shape.axis
    vp = v - va[..., None] * shape.axis
    t1, t2 = roots(dot(dp, dp), dot(dp, vp), dot(vp, vp) - shape.radius**2)
    half = shape.height / 2
    best = np.full(directions.shape[:-1], np.inf)
    for t in (t1, t2):
        m = va + t * da
        best = np.minimum(best, np.where((t > EPS) & (np.abs(m) <= half), t, np.inf))
    valid = np.abs(da) > 1e-12
    for cap in (-half, half):
        t = (cap - va) / np.where(valid, da, 1.0)
        p = vp + t[..., None] * dp
        ok = valid & (t > EPS) & (dot(p, p) <= shape.radius**2 + 1e-10)
        best = np.minimum(best, np.where(ok, t, np.inf))
    return best


def intersect(shape: Shape, origins: Vec, directions: Vec) -> Vec:
    if isinstance(shape, Sphere):
        return intersect_sphere(shape, origins, directions)
    if isinstance(shape, Plane):
        return intersect_plane(shape, origins, directions)
    return intersect_cylinder(shape, origins, directions)


def normal_at(shape: Shape, points: Vec) -> Vec:
    if isinstance(shape, Sphere):
        return normalize(points - shape.center)
    if isinstance(shape, Plane):
        return np.broadcast_to(shape.normal, points.shape).copy()
    v = points - shape.center
    m = dot(v, shape.axis)
    side = normalize(v - m[..., None] * shape.axis)
    cap = np.abs(np.abs(m) - shape.height / 2) < EPS
    return np.where(cap[..., None], np.sign(m)[..., None] * shape.axis, side)
