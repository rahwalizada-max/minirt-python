from pathlib import Path

import numpy as np
import pytest

from minirt.camera import camera_basis, primary_rays
from minirt.errors import SceneFormatError
from minirt.parser import parse_scene, parse_scene_text
from minirt.render import render, trace
from minirt.scene import Camera, Cylinder, Plane, Sphere
from minirt.shapes import intersect, normal_at
from minirt.vec import dot, normalize


def v(x, y, z):
    return np.array([x, y, z], dtype=float)


@pytest.mark.parametrize("path", sorted(Path("scenes/bad").glob("*.rt")))
def test_bad_scenes(path):
    with pytest.raises(SceneFormatError) as error:
        parse_scene(path)
    assert str(error.value)
    if path.stem != "missing_light":
        assert "строка" in str(error.value)


def test_parse():
    s = parse_scene("scenes/three.rt")
    assert len(s.objects) == 4
    assert len(s.lights) == 1
    assert np.isclose(np.linalg.norm(s.camera.direction), 1)
    assert isinstance(s.objects[1], Sphere)
    assert s.objects[1].radius == 1.5


def test_vec():
    assert np.isclose(dot(v(1, 2, 3), v(4, 5, 6)), 32)
    assert np.allclose(normalize(v(0, 3, 4)), v(0, 0.6, 0.8))


@pytest.mark.parametrize("direction", [v(0, 0, 1), v(0, -1, 0), v(1, 0, 0)])
def test_camera(direction):
    c = Camera(v(0, 0, 0), direction, 70)
    f, r, u = camera_basis(c)
    basis = np.stack([f, r, u])
    assert np.allclose(basis @ basis.T, np.eye(3))
    assert np.allclose(primary_rays(c, 5, 5)[2, 2], direction)


def test_fov():
    c = Camera(v(0, 0, 0), v(0, 0, 1), 70)
    ray = primary_rays(c, 1001, 1)[0, 0]
    angle = np.degrees(np.arccos(ray[2]))
    assert abs(angle - 35) < 0.1


def test_sphere():
    s = Sphere(v(0, 0, 5), 1, v(1, 1, 1))
    assert intersect(s, v(0, 0, 0), v(0, 0, 1)[None])[0] == 4
    assert intersect(s, v(0, 0, 5), v(0, 0, 1)[None])[0] == 1
    assert np.isinf(intersect(s, v(0, 0, 0), v(0, 1, 0)[None])[0])
    assert np.isinf(intersect(s, v(0, 0, 0), v(0, 0, -1)[None])[0])


def test_plane():
    p = Plane(v(0, -1, 0), v(0, 1, 0), v(1, 1, 1))
    assert intersect(p, v(0, 0, 0), v(0, -1, 0)[None])[0] == 1
    assert np.isinf(intersect(p, v(0, 0, 0), v(1, 0, 0)[None])[0])
    assert np.isinf(intersect(p, v(0, 0, 0), v(0, 1, 0)[None])[0])


def test_cylinder():
    c = Cylinder(v(0, 0, 5), v(0, 1, 0), 1, 2, v(1, 1, 1))
    assert intersect(c, v(0, 0, 0), v(0, 0, 1)[None])[0] == 4
    assert intersect(c, v(0, 3, 5), v(0, -1, 0)[None])[0] == 2
    assert np.isinf(intersect(c, v(0, 2, 0), v(0, 0, 1)[None])[0])
    assert np.isinf(intersect(c, v(2, 3, 5), v(0, -1, 0)[None])[0])
    assert np.allclose(normal_at(c, v(0, 0, 4)[None]), [v(0, 0, -1)])
    assert np.allclose(normal_at(c, v(0, 1, 5)[None]), [v(0, 1, 0)])


@pytest.mark.parametrize("light, expected", [("0,0,0", 1.0), ("0,0,8", 0.2), ("5,0,4", 0.2)])
def test_lighting(light, expected):
    s = parse_scene_text(
        f"A 0.2 255,255,255\nC 0,0,0 0,0,1 70\nL {light} 0.8 255,255,255\nsp 0,0,5 2 255,255,255"
    )
    assert np.allclose(trace(s, v(0, 0, 1)[None])[0], expected)


def test_shadow():
    common = "A 0.2 255,255,255\nC 0,3,-4 0,-1,0 70\nL 0,4,0 0.8 255,255,255\npl 0,0,0 0,1,0 255,255,255\n"
    ray = normalize(v(0, -3, 4))[None]
    clear = trace(parse_scene_text(common), ray)[0]
    dark = trace(parse_scene_text(common + "sp 0,2,0 1 255,255,255"), ray)[0]
    assert np.allclose(clear, 1)
    assert np.allclose(dark, 0.2)


def test_image():
    image = render(parse_scene("scenes/three.rt"), 160, 120)
    assert image.shape == (120, 160, 3)
    assert image.dtype == np.uint8
    assert np.all(image[0, 0] == 0)
    assert np.any(image[-1, 80] > 0)


def test_bonus():
    s = parse_scene("scenes/colored.rt")
    assert len(s.lights) == 2
    plain = render(s, 80, 60)
    shiny = render(s, 80, 60, True)
    assert np.any(shiny > plain)
