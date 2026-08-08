"""Rendering for the Morpion environment."""

import enum
from typing import Optional, Tuple

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import screeninfo
from matplotlib import patches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from morpion import lines
from morpion.types import Direction


class RenderMode(enum.Enum):
    """Enumeration for rendering modes."""
    INTERACTIVE = "interactive"
    RGB = "rgb"
    ASCII = "ascii"
    DISABLED = "disabled"


# Cell size in pixels for RGB rendering. Fixed rather than derived from the
# display, so a frame has the same resolution on every host and headless
# callers need no display at all.
RGB_CELL_PIXELS = 32


class MorpionViewer:

    def __init__(self,
                 grid_size: int,
                 circle_radius: float = 0.25,
                 render_mode: RenderMode = RenderMode.INTERACTIVE):
        self.grid_size = grid_size
        self.circle_radius = circle_radius
        self.render_mode = render_mode

        self._fig: Optional[matplotlib.figure.Figure] = None
        self._ax: Optional[matplotlib.axes.Axes] = None

    def _maybe_create_canvas(self) -> None:
        if self._fig is not None:
            return

        if self.render_mode == RenderMode.INTERACTIVE:
            plt.ion()

        dpi = plt.rcParams["figure.dpi"]

        if self.render_mode == RenderMode.RGB:
            # No window to fit, so the display is not consulted.
            cell_size = RGB_CELL_PIXELS
        else:
            monitor = screeninfo.get_monitors()[0]
            margin_px = 200  # margin to avoid overflowing screen
            usable_w = monitor.width - margin_px
            usable_h = monitor.height - margin_px

            # Keep square aspect ratio while fitting grid into screen
            max_cell_size_w = usable_w / (self.grid_size + 1)
            max_cell_size_h = usable_h / (self.grid_size + 1)
            cell_size = min(max_cell_size_w, max_cell_size_h)

        fig_w_in = cell_size * (self.grid_size + 1) / dpi
        fig_h_in = cell_size * (self.grid_size + 1) / dpi

        if self.render_mode == RenderMode.RGB:
            fig = Figure(figsize=(fig_w_in, fig_h_in), dpi=dpi)
            FigureCanvasAgg(fig)  # attach Agg canvas so buffer_rgba exists
            ax = fig.add_subplot(111)
            self._fig, self._ax = fig, ax
        else:
            self._fig, self._ax = plt.subplots(figsize=(fig_w_in, fig_h_in), dpi=dpi)
            self._fig.show()

        self._fig.subplots_adjust(left=0, right=1, top=1, bottom=0)  # use full canvas

    def _prepare_canvas(self) -> None:
        """Clears the canvas for a fresh render."""
        self._maybe_create_canvas()
        assert self._ax is not None, "Axes must be initialized before painting."
        self._ax.clear()
        self._ax.set_aspect("equal", adjustable="box")
        self._ax.set_xlim(-1, self.grid_size + 1)
        self._ax.set_ylim(self.grid_size + 1, -1)
        self._ax.axis("off")

    def _paint_background_grid(self) -> None:
        assert self._ax is not None, "Axes must be initialized before painting."
        for i in range(self.grid_size + 1):
            self._ax.plot([i, i], [0, self.grid_size], color="lightblue", lw=1, zorder=0)
            self._ax.plot([0, self.grid_size], [i, i], color="lightblue", lw=1, zorder=0)

    def _paint_point(self, loc: Tuple[int, int], value: int) -> None:
        """Paints a point on the grid.

        Args:
            loc: The location of the point.
            value: The value of the point, where
                0 => empty,
                255 => starting point,
                N => point occupied on move N
        """
        assert self._ax is not None, "Axes must be initialized before painting."
        if value == 0:
            return  # No point to paint
        elif value == 255:
            label = ""
            facecolor = "black"
        else:
            label = str(value)
            facecolor = "lightgray"
        self._ax.add_patch(
            patches.Circle(loc,
                           radius=self.circle_radius,
                           facecolor=facecolor,
                           edgecolor="black",
                           zorder=2))
        if label:
            self._ax.text(loc[0], loc[1], label, ha="center", va="center", fontsize=8, zorder=3)

    def _paint_segment(self, pt: Tuple[int, int], direction: Direction) -> None:
        """Paints a line segment.

        Draws a segment from the center of point `pt` to where it would meet the corresponding
        segment in the specified direction.
        
        Args:
            pt: The starting point of the segment.
            direction: The direction of the segment.
        """
        assert self._ax is not None, "Axes must be initialized before painting."
        dx, dy = lines.DIR_VEC[direction.value]
        x0, y0 = pt
        x1, y1 = x0 + 0.5 * dx, y0 + 0.5 * dy
        self._ax.plot([x0, x1], [y0, y1], color="black", lw=2, zorder=1)

    def _paint_state(self, dense_points: 'NDArray', dense_segments: 'NDArray') -> None:
        self._paint_background_grid()

        for (y, x, direction), value in np.ndenumerate(dense_segments):
            if value:
                self._paint_segment((x, y), Direction(direction))

        for (y, x), value in np.ndenumerate(dense_points):
            self._paint_point((x, y), int(value))

    def render(self, dense_points: 'NDArray', dense_segments: 'NDArray') -> Optional[NDArray]:
        self._prepare_canvas()
        self._paint_state(dense_points, dense_segments)
        assert self._fig is not None, "Figure must be initialized before anything can be drawn."

        if self.render_mode == RenderMode.INTERACTIVE:
            self._fig.canvas.draw_idle()
            self._fig.canvas.flush_events()
            plt.show()
            return None
        elif self.render_mode == RenderMode.RGB:
            self._fig.canvas.draw()
            canvas = self._fig.canvas
            if not isinstance(canvas, FigureCanvasAgg):
                raise RuntimeError("RGB rendering requires an Agg canvas")
            return np.asarray(canvas.buffer_rgba())
        else:
            raise ValueError(f"Unsupported render mode: {self.render_mode}")
