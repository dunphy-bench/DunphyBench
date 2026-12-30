"""
Thin wrapper over local utils for image rendering.
"""
from __future__ import annotations

from .utils import (
    get_egocentric_frame,
    get_depth_frame,
    get_segmentation_frame,
    draw_minimap,
)
from PIL import Image


def render_ego(controller, view_mode: str = "RGB") -> Image.Image:
    """Return the agent's egocentric view as a PIL Image."""
    if view_mode == "Depth":
        return get_depth_frame(controller)
    if view_mode == "Segmentation":
        return get_segmentation_frame(controller)
    return get_egocentric_frame(controller)


def render_minimap(controller, house: dict) -> Image.Image:
    """Return the minimap as a PIL Image."""
    meta  = controller.last_event.metadata
    apos  = meta["agent"]["position"]
    aroty = meta["agent"]["rotation"]["y"]
    return draw_minimap(house, apos, aroty)
