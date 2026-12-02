"""Pixel-only research environment; no live game integration."""
__all__ = ["ValorantNavigationEnv"]


def __getattr__(name):
    # Bootstrap/storage utilities work before optional game/ML dependencies exist.
    if name == 'ValorantNavigationEnv':
        from .env import ValorantNavigationEnv
        return ValorantNavigationEnv
    raise AttributeError(name)
