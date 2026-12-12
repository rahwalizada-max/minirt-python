import tkinter as tk

from PIL import Image, ImageTk

from .render import Pixels


def show_image(pixels: Pixels, title: str) -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"не удалось открыть окно: {exc}") from exc
    root.title(title)
    photo = ImageTk.PhotoImage(Image.fromarray(pixels))
    label = tk.Label(root, image=photo, borderwidth=0)
    label.pack()
    root.bind("<Escape>", lambda event: root.destroy())
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
