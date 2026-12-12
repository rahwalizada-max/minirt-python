import argparse
import sys
from time import perf_counter

from PIL import Image

from minirt.errors import RtError
from minirt.parser import parse_scene
from minirt.render import render


def main() -> int:
    parser = argparse.ArgumentParser(description="miniRT — трассировка лучей")
    parser.add_argument("scene")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--out")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--specular", action="store_true")
    args = parser.parse_args()
    if min(args.width, args.height) <= 0:
        parser.error("размеры должны быть положительными")
    try:
        scene = parse_scene(args.scene)
        start = perf_counter()
        pixels = render(scene, args.width, args.height, args.specular)
        elapsed = perf_counter() - start
        print(f"Время построения: {elapsed:.3f} с", file=sys.stderr)
        if args.out:
            Image.fromarray(pixels).save(args.out, format="PNG")
        if not args.no_window:
            from minirt.app import show_image

            show_image(pixels, f"miniRT | {args.width}x{args.height} | {elapsed:.3f} с")
    except (RtError, OSError, ValueError, RuntimeError) as exc:
        print(f"Error\n{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
