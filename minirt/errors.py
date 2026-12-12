class RtError(Exception):
    """Базовая ошибка программы."""


class SceneFormatError(RtError):
    """Некорректное описание сцены."""
