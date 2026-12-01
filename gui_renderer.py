import tkinter as tk
from typing import Optional

from board_representation.board import Board, Piece, PieceType, PlayerColor
from game_rules.rules import DIRECTIONS
from move_generator.move import Move, MoveType

# Premium walnut, maple, espresso, and antique-brass tabletop design system.
THEME: dict[str, str] = {
    # Window and sidebar surfaces
    "app_bg": "#171310",
    "panel_bg": "#211b17",
    "card_bg": "#2a231e",
    "card_border": "#3f352d",
    "input_bg": "#1b1613",
    "hover_bg": "#362d26",
    # Typography
    "text_main": "#f4ede2",
    "text_secondary": "#cbbba7",
    "text_muted": "#968572",
    # Tabletop accents
    "gold": "#d4a853",
    "gold_soft": "#b68c3c",
    "teal": "#2f8f83",
    "teal_hover": "#3aa698",
    "teal_bright": "#55c7b8",
    "coral": "#c95f44",
    "coral_hover": "#dc7054",
    "slate_btn": "#463c35",
    "slate_btn_hover": "#594d44",
    # Wooden board frame and inlays
    "frame_outer": "#2d1d13",
    "frame_mid": "#462e1e",
    "frame_bevel_light": "#694830",
    "frame_bevel_dark": "#1f130c",
    "frame_inlay": "#c59b49",
    "grid_grout": "#6d5034",
    # Light and dark wooden board tiles
    "tile_light_base": "#dfc39a",
    "tile_light_alt": "#d9bc92",
    "tile_light_grain": "#cfa97c",
    "tile_light_highlight": "#ebd5b3",
    "tile_light_shadow": "#9b7b55",
    "tile_dark_base": "#c39c6d",
    "tile_dark_alt": "#bc9465",
    "tile_dark_grain": "#ad8354",
    "tile_dark_highlight": "#d4b186",
    "tile_dark_shadow": "#7e5e3a",
    # Piece palettes: Ivory Birch (WHITE) and Smoked Ebony (BLACK)
    "white_top": "#f6efe2",
    "white_hi": "#ffffff",
    "white_side": "#cbbca3",
    "white_dark": "#9e8d73",
    "white_outline": "#766651",
    "white_wall_front": "#e8decb",
    "white_wall_side": "#bfb097",
    "white_wall_top": "#fdfaf4",
    "black_top": "#3a3430",
    "black_hi": "#5f554f",
    "black_side": "#231f1c",
    "black_dark": "#151210",
    "black_outline": "#0c0a09",
    "black_wall_front": "#322c28",
    "black_wall_side": "#1e1a18",
    "black_wall_top": "#524943",
    # Interaction feedback overlays
    "hover_ring": "#f7ebd2",
    "selected_ring": "#e27353",
    "last_move_ring": "#d9ad54",
    "legal_dest_ring": "#45b39d",
    "legal_dest_fill": "#2d6e63",
    "preview_ring": "#52d1c1",
    "preview_badge_bg": "#1b5e57",
}


# Draws a smooth rounded rectangle on a Tkinter Canvas.
def draw_rounded_rect(
    canvas: tk.Canvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    **kwargs: object,
) -> int:
    r = max(0.0, min(radius, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    points = [
        x0 + r, y0,
        x0 + r, y0,
        x1 - r, y0,
        x1 - r, y0,
        x1, y0,
        x1, y0 + r,
        x1, y0 + r,
        x1, y1 - r,
        x1, y1 - r,
        x1, y1,
        x1 - r, y1,
        x1 - r, y1,
        x0 + r, y1,
        x0 + r, y1,
        x0, y1,
        x0, y1 - r,
        x0, y1 - r,
        x0, y0 + r,
        x0, y0 + r,
        x0, y0,
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)


# Returns palette shades for a given PlayerColor.
def _piece_palette(color: PlayerColor) -> dict[str, str]:
    if color == PlayerColor.WHITE:
        return {
            "top": THEME["white_top"],
            "hi": THEME["white_hi"],
            "side": THEME["white_side"],
            "dark": THEME["white_dark"],
            "outline": THEME["white_outline"],
            "wall_front": THEME["white_wall_front"],
            "wall_side": THEME["white_wall_side"],
            "wall_top": THEME["white_wall_top"],
            "band": THEME["gold"],
            "band_dark": THEME["gold_soft"],
        }
    return {
        "top": THEME["black_top"],
        "hi": THEME["black_hi"],
        "side": THEME["black_side"],
        "dark": THEME["black_dark"],
        "outline": THEME["black_outline"],
        "wall_front": THEME["black_wall_front"],
        "wall_side": THEME["black_wall_side"],
        "wall_top": THEME["black_wall_top"],
        "band": THEME["gold"],
        "band_dark": THEME["gold_soft"],
    }


# Renders a realistic 3D flat stone (turned wooden disc) centered at (cx, cy).
def draw_flat_stone(
    canvas: tk.Canvas,
    cx: float,
    cy: float,
    scale: float,
    color: PlayerColor,
    shadow_color: Optional[str] = None,
    tags: tuple[str, ...] = ("pieces",),
    is_buried: bool = False,
) -> None:
    pal = _piece_palette(color)
    rx = scale * 0.31
    ry = scale * (0.215 if is_buried else 0.235)
    thickness = scale * (0.075 if is_buried else 0.095)

    # Soft cast shadow beneath the token.
    if shadow_color:
        canvas.create_oval(
            cx - rx * 1.03 + scale * 0.03,
            cy - ry * 0.92 + thickness + scale * 0.045,
            cx + rx * 1.06 + scale * 0.03,
            cy + ry * 0.96 + thickness + scale * 0.045,
            fill=shadow_color,
            outline="",
            tags=tags,
        )

    # Lower cylinder skirt creating physical 3D thickness.
    canvas.create_oval(
        cx - rx,
        cy - ry + thickness,
        cx + rx,
        cy + ry + thickness,
        fill=pal["dark"],
        outline=pal["outline"],
        width=1.2,
        tags=tags,
    )
    canvas.create_rectangle(
        cx - rx,
        cy,
        cx + rx,
        cy + thickness,
        fill=pal["side"],
        outline="",
        tags=tags,
    )
    # Left/right vertical side contours.
    canvas.create_line(
        cx - rx, cy, cx - rx, cy + thickness, fill=pal["outline"], width=1.2, tags=tags
    )
    canvas.create_line(
        cx + rx, cy, cx + rx, cy + thickness, fill=pal["outline"], width=1.2, tags=tags
    )

    # Top face of the turned wooden token.
    canvas.create_oval(
        cx - rx,
        cy - ry,
        cx + rx,
        cy + ry,
        fill=pal["top"],
        outline=pal["outline"],
        width=1.2,
        tags=tags,
    )

    if not is_buried:
        # Inner lathe-turned ring and subtle upper-left specular arc.
        inner_rx = rx * 0.72
        inner_ry = ry * 0.70
        canvas.create_oval(
            cx - inner_rx,
            cy - inner_ry,
            cx + inner_rx,
            cy + inner_ry,
            fill="",
            outline=pal["side"],
            width=1.1,
            tags=tags,
        )
        canvas.create_arc(
            cx - rx * 0.84,
            cy - ry * 0.84,
            cx + rx * 0.84,
            cy + ry * 0.84,
            start=105,
            extent=95,
            style=tk.ARC,
            outline=pal["hi"],
            width=1.6,
            tags=tags,
        )
        # Subtle wood grain chord across the top surface.
        canvas.create_line(
            cx - rx * 0.45,
            cy + ry * 0.16,
            cx + rx * 0.42,
            cy + ry * 0.08,
            fill=pal["side"],
            width=1.0,
            tags=tags,
        )


# Renders a 3D upright standing stone (wall) with front, side, and lit top faces.
def draw_standing_stone(
    canvas: tk.Canvas,
    cx: float,
    cy: float,
    scale: float,
    color: PlayerColor,
    shadow_color: Optional[str] = None,
    tags: tuple[str, ...] = ("pieces",),
) -> None:
    pal = _piece_palette(color)

    fw = scale * 0.23
    fh = scale * 0.46
    side_dx = scale * 0.12
    side_dy = -scale * 0.095

    x_left = cx - fw * 0.5 - side_dx * 0.35
    x_right = x_left + fw
    y_bot = cy + fh * 0.34
    y_top = y_bot - fh

    # Ground/stack directional shadow falling down-right.
    if shadow_color:
        shadow_pts = [
            x_left + scale * 0.03, y_bot + scale * 0.01,
            x_right + side_dx + scale * 0.11, y_bot + side_dy + scale * 0.09,
            x_right + side_dx + scale * 0.15, y_bot + scale * 0.10,
            x_left + scale * 0.08, y_bot + scale * 0.09,
        ]
        canvas.create_polygon(
            shadow_pts, fill=shadow_color, outline="", smooth=True, tags=tags
        )

    # Right angled side face (darker for depth).
    side_pts = [
        x_right, y_top,
        x_right + side_dx, y_top + side_dy,
        x_right + side_dx, y_bot + side_dy,
        x_right, y_bot,
    ]
    canvas.create_polygon(
        side_pts,
        fill=pal["wall_side"],
        outline=pal["outline"],
        width=1.2,
        tags=tags,
    )

    # Lit top ridge face.
    top_pts = [
        x_left, y_top,
        x_left + side_dx, y_top + side_dy,
        x_right + side_dx, y_top + side_dy,
        x_right, y_top,
    ]
    canvas.create_polygon(
        top_pts,
        fill=pal["wall_top"],
        outline=pal["outline"],
        width=1.2,
        tags=tags,
    )

    # Upright front face.
    front_pts = [
        x_left, y_top,
        x_right, y_top,
        x_right, y_bot,
        x_left, y_bot,
    ]
    canvas.create_polygon(
        front_pts,
        fill=pal["wall_front"],
        outline=pal["outline"],
        width=1.3,
        tags=tags,
    )

    # Vertical chamfer highlight and subtle wood-grain detail on front face.
    canvas.create_line(
        x_left + 2,
        y_top + 2,
        x_left + 2,
        y_bot - 2,
        fill=pal["hi"],
        width=1.4,
        tags=tags,
    )
    canvas.create_line(
        x_left + 2,
        y_top + 1.5,
        x_right - 1.5,
        y_top + 1.5,
        fill=pal["hi"],
        width=1.3,
        tags=tags,
    )
    canvas.create_line(
        x_left + fw * 0.52,
        y_top + fh * 0.18,
        x_left + fw * 0.48,
        y_bot - fh * 0.16,
        fill=pal["side"],
        width=1.0,
        tags=tags,
    )


# Renders a distinctive, premium domed wooden Capstone with weighted base and brass collar.
def draw_capstone(
    canvas: tk.Canvas,
    cx: float,
    cy: float,
    scale: float,
    color: PlayerColor,
    shadow_color: Optional[str] = None,
    tags: tuple[str, ...] = ("pieces",),
) -> None:
    pal = _piece_palette(color)

    base_rx = scale * 0.27
    base_ry = scale * 0.18
    base_y = cy + scale * 0.10
    base_h = scale * 0.065

    body_bot_rx = scale * 0.22
    body_top_rx = scale * 0.165
    neck_y = base_y - scale * 0.25
    dome_r = scale * 0.18

    # Soft ground shadow.
    if shadow_color:
        canvas.create_oval(
            cx - base_rx * 1.05 + scale * 0.04,
            base_y - base_ry * 0.85 + base_h + scale * 0.04,
            cx + base_rx * 1.08 + scale * 0.04,
            base_y + base_ry * 0.95 + base_h + scale * 0.04,
            fill=shadow_color,
            outline="",
            tags=tags,
        )

    # Pedestal base rim.
    canvas.create_oval(
        cx - base_rx,
        base_y - base_ry + base_h,
        cx + base_rx,
        base_y + base_ry + base_h,
        fill=pal["dark"],
        outline=pal["outline"],
        width=1.2,
        tags=tags,
    )
    canvas.create_oval(
        cx - base_rx,
        base_y - base_ry,
        cx + base_rx,
        base_y + base_ry,
        fill=pal["side"],
        outline=pal["outline"],
        width=1.2,
        tags=tags,
    )

    # Tapered cylindrical pillar body.
    body_pts = [
        cx - body_bot_rx, base_y + scale * 0.01,
        cx - body_top_rx, neck_y,
        cx + body_top_rx, neck_y,
        cx + body_bot_rx, base_y + scale * 0.01,
    ]
    canvas.create_polygon(
        body_pts,
        fill=pal["top"],
        outline=pal["outline"],
        width=1.2,
        tags=tags,
    )
    # Shaded right flank of the pillar body for cylindrical curvature.
    shade_pts = [
        cx + body_top_rx * 0.15, neck_y + 1,
        cx + body_top_rx, neck_y + 1,
        cx + body_bot_rx, base_y,
        cx + body_bot_rx * 0.25, base_y,
    ]
    canvas.create_polygon(shade_pts, fill=pal["side"], outline="", tags=tags)
    # Left highlight streak on the pillar body.
    canvas.create_line(
        cx - body_bot_rx * 0.62,
        base_y - scale * 0.02,
        cx - body_top_rx * 0.58,
        neck_y + scale * 0.03,
        fill=pal["hi"],
        width=1.8,
        tags=tags,
    )

    # Decorative antique-brass collar ring around the base/neck.
    collar_ry = scale * 0.065
    canvas.create_oval(
        cx - body_top_rx * 1.08,
        neck_y - collar_ry + scale * 0.025,
        cx + body_top_rx * 1.08,
        neck_y + collar_ry + scale * 0.025,
        fill=pal["band_dark"],
        outline=pal["outline"],
        width=1.0,
        tags=tags,
    )
    canvas.create_oval(
        cx - body_top_rx * 1.06,
        neck_y - collar_ry,
        cx + body_top_rx * 1.06,
        neck_y + collar_ry,
        fill=pal["band"],
        outline=pal["outline"],
        width=1.0,
        tags=tags,
    )

    # Rounded dome crown.
    dome_cy = neck_y - scale * 0.05
    canvas.create_oval(
        cx - dome_r,
        dome_cy - dome_r * 0.92,
        cx + dome_r,
        dome_cy + dome_r * 0.88,
        fill=pal["top"],
        outline=pal["outline"],
        width=1.3,
        tags=tags,
    )
    # Right-lower crescent shadow inside the dome.
    canvas.create_arc(
        cx - dome_r * 0.88,
        dome_cy - dome_r * 0.80,
        cx + dome_r * 0.88,
        dome_cy + dome_r * 0.78,
        start=275,
        extent=105,
        style=tk.ARC,
        outline=pal["side"],
        width=2.5,
        tags=tags,
    )
    # Upper-left specular highlight on the dome.
    canvas.create_arc(
        cx - dome_r * 0.72,
        dome_cy - dome_r * 0.68,
        cx + dome_r * 0.72,
        dome_cy + dome_r * 0.64,
        start=108,
        extent=75,
        style=tk.ARC,
        outline=pal["hi"],
        width=2.0,
        tags=tags,
    )
    # Small crisp glint dot on top-left of the dome.
    glint_r = max(1.8, scale * 0.032)
    canvas.create_oval(
        cx - dome_r * 0.42 - glint_r,
        dome_cy - dome_r * 0.38 - glint_r,
        cx - dome_r * 0.42 + glint_r,
        dome_cy - dome_r * 0.38 + glint_r,
        fill=pal["hi"],
        outline="",
        tags=tags,
    )


# Renders a miniature preview of any PieceType on a small Canvas (used in piece selector & player cards).
def draw_piece_icon(
    canvas: tk.Canvas,
    piece_type: PieceType,
    color: PlayerColor,
    size: int = 44,
) -> None:
    canvas.delete("all")
    cx = size / 2.0
    if piece_type == PieceType.FLAT:
        draw_flat_stone(canvas, cx, size * 0.50, size * 1.15, color, shadow_color=None, tags=("icon",))
    elif piece_type == PieceType.STANDING:
        draw_standing_stone(canvas, cx, size * 0.57, size * 1.05, color, shadow_color=None, tags=("icon",))
    else:
        draw_capstone(canvas, cx, size * 0.56, size * 1.15, color, shadow_color=None, tags=("icon",))


# Manages layered Canvas rendering for the wooden Tak board, 3D stacks, and interactive overlays.
class TakBoardRenderer:
    # Initializes scalable geometry parameters for the board renderer.
    def __init__(
        self,
        canvas: tk.Canvas,
        board_size: int = 5,
        cell_size: int = 92,
        margin: int = 40,
    ) -> None:
        self.canvas = canvas
        self.board_size = board_size
        self.cell_size = cell_size
        self.margin = margin
        self._base_drawn = False

    # Computes the pixel bounding box (x0, y0, x1, y1) of cell (row, col).
    def cell_bounds(self, row: int, col: int) -> tuple[float, float, float, float]:
        x0 = self.margin + col * self.cell_size
        y0 = self.margin + row * self.cell_size
        return x0, y0, x0 + self.cell_size, y0 + self.cell_size

    # Converts a Canvas pixel position (x, y) into (row, col), or None if outside the grid.
    def pixel_to_cell(self, x: float, y: float) -> Optional[tuple[int, int]]:
        col = int((x - self.margin) // self.cell_size)
        row = int((y - self.margin) // self.cell_size)
        if 0 <= row < self.board_size and 0 <= col < self.board_size:
            return row, col
        return None

    # Draws the static wooden frame, brass inlay, coordinates, and textured tiles once.
    def ensure_board_base(self) -> None:
        if self._base_drawn and self.canvas.find_withtag("board_base"):
            return

        self.canvas.delete("board_base")
        total = self.board_size * self.cell_size + self.margin * 2
        grid_x0 = self.margin
        grid_y0 = self.margin
        grid_x1 = self.margin + self.board_size * self.cell_size
        grid_y1 = self.margin + self.board_size * self.cell_size

        # Outer dark walnut tabletop frame with layered bevels.
        self.canvas.create_rectangle(
            0, 0, total, total, fill=THEME["frame_outer"], outline="", tags=("board_base",)
        )
        self.canvas.create_rectangle(
            4, 4, total - 4, total - 4,
            fill=THEME["frame_mid"],
            outline=THEME["frame_bevel_light"],
            width=2,
            tags=("board_base",),
        )
        # Subtle decorative wood grain lines along the walnut frame.
        for offset in range(10, total - 8, 18):
            self.canvas.create_line(
                6, offset, total - 6, offset + 2,
                fill="#3c2618",
                width=1,
                tags=("board_base",),
            )

        # Antique brass inlay trim framing the playable grid.
        inlay_pad = 8
        self.canvas.create_rectangle(
            grid_x0 - inlay_pad,
            grid_y0 - inlay_pad,
            grid_x1 + inlay_pad,
            grid_y1 + inlay_pad,
            fill=THEME["frame_bevel_dark"],
            outline=THEME["frame_inlay"],
            width=2,
            tags=("board_base",),
        )
        # Recessed board tray shadow around the 5x5 wooden tiles.
        self.canvas.create_rectangle(
            grid_x0 - 3,
            grid_y0 - 3,
            grid_x1 + 3,
            grid_y1 + 3,
            fill=THEME["grid_grout"],
            outline=THEME["frame_bevel_dark"],
            width=2,
            tags=("board_base",),
        )

        # Engraved brass row and column coordinates on all four borders.
        coord_font = ("Georgia", 10, "bold")
        for i in range(self.board_size):
            cx = grid_x0 + i * self.cell_size + self.cell_size / 2.0
            cy = grid_y0 + i * self.cell_size + self.cell_size / 2.0
            self.canvas.create_text(
                cx, self.margin * 0.44, text=f"C{i}", fill=THEME["gold"], font=coord_font, tags=("board_base",)
            )
            self.canvas.create_text(
                cx, total - self.margin * 0.44, text=f"C{i}", fill=THEME["gold_soft"], font=coord_font, tags=("board_base",)
            )
            self.canvas.create_text(
                self.margin * 0.46, cy, text=f"R{i}", fill=THEME["gold"], font=coord_font, tags=("board_base",)
            )
            self.canvas.create_text(
                total - self.margin * 0.46, cy, text=f"R{i}", fill=THEME["gold_soft"], font=coord_font, tags=("board_base",)
            )

        # Draw all 25 wooden tiles with subtle per-tile tonal variation and wood grain.
        for r in range(self.board_size):
            for c in range(self.board_size):
                self._draw_wood_tile(r, c)

        self._base_drawn = True

    # Draws a single polished wooden board tile with subtle bevels and deterministic grain.
    def _draw_wood_tile(self, row: int, col: int) -> None:
        x0, y0, x1, y1 = self.cell_bounds(row, col)
        is_light = (row + col) % 2 == 0
        seed = (row * 7 + col * 13) % 5

        if is_light:
            fill = THEME["tile_light_base"] if seed % 2 == 0 else THEME["tile_light_alt"]
            grain = THEME["tile_light_grain"]
            hi = THEME["tile_light_highlight"]
        else:
            fill = THEME["tile_dark_base"] if seed % 2 == 0 else THEME["tile_dark_alt"]
            grain = THEME["tile_dark_grain"]
            hi = THEME["tile_dark_highlight"]

        self.canvas.create_rectangle(
            x0, y0, x1, y1,
            fill=fill,
            outline=THEME["grid_grout"],
            width=1.2,
            tags=("board_base",),
        )

        # Subtle deterministic wood grain streaks (few lightweight smooth lines per tile).
        horizontal_grain = (row + col) % 2 == 0
        for g_idx in range(3):
            frac = 0.22 + g_idx * 0.27 + (seed - 2) * 0.02
            wobble = (seed - 2) * 1.4
            if horizontal_grain:
                gy = y0 + self.cell_size * frac
                self.canvas.create_line(
                    x0 + 4, gy,
                    x0 + self.cell_size * 0.5, gy + wobble,
                    x1 - 4, gy - wobble * 0.5,
                    fill=grain,
                    smooth=True,
                    width=1,
                    tags=("board_base",),
                )
            else:
                gx = x0 + self.cell_size * frac
                self.canvas.create_line(
                    gx, y0 + 4,
                    gx + wobble, y0 + self.cell_size * 0.5,
                    gx - wobble * 0.5, y1 - 4,
                    fill=grain,
                    smooth=True,
                    width=1,
                    tags=("board_base",),
                )

        # Top-left inner chamfer highlight to give each tile a machined wooden feel.
        self.canvas.create_line(
            x0 + 1.5, y1 - 2, x0 + 1.5, y0 + 1.5, x1 - 2, y0 + 1.5,
            fill=hi,
            width=1,
            tags=("board_base",),
        )

    # Returns the appropriate soft wood shadow color for a given board cell.
    def _tile_shadow_color(self, row: int, col: int) -> str:
        return THEME["tile_light_shadow"] if (row + col) % 2 == 0 else THEME["tile_dark_shadow"]

    # Renders all dynamic board layers: cell highlights, 3D stacks, move preview path, and hover ring.
    def render_state(
        self,
        board: Board,
        last_move: Optional[Move] = None,
        selected_cell: Optional[tuple[int, int]] = None,
        legal_destinations: Optional[set[tuple[int, int]]] = None,
        preview_move: Optional[Move] = None,
        hover_cell: Optional[tuple[int, int]] = None,
    ) -> None:
        self.ensure_board_base()
        self.canvas.delete("highlights")
        self.canvas.delete("pieces")
        self.canvas.delete("preview_overlay")

        self._draw_highlights(last_move, selected_cell, legal_destinations or set())

        for r in range(board.size):
            for c in range(board.size):
                stack = board.get_stack(r, c)
                if stack:
                    x0, y0, _, _ = self.cell_bounds(r, c)
                    self.draw_stack(x0, y0, stack, row=r, col=c)

        if preview_move is not None:
            self._draw_move_preview(preview_move)

        self.render_hover(hover_cell)

    # Updates only the lightweight hover highlight without redrawing the board or pieces.
    def render_hover(self, hover_cell: Optional[tuple[int, int]]) -> None:
        self.canvas.delete("hover")
        if hover_cell is None:
            return
        r, c = hover_cell
        if not (0 <= r < self.board_size and 0 <= c < self.board_size):
            return
        x0, y0, x1, y1 = self.cell_bounds(r, c)
        pad = 3
        self.canvas.create_rectangle(
            x0 + pad, y0 + pad, x1 - pad, y1 - pad,
            outline=THEME["hover_ring"],
            width=2,
            tags=("hover",),
        )

    # Draws distinct non-overlapping highlights for last move, legal destinations, and selected cell.
    def _draw_highlights(
        self,
        last_move: Optional[Move],
        selected_cell: Optional[tuple[int, int]],
        legal_destinations: set[tuple[int, int]],
    ) -> None:
        # 1. Last move: subtle antique-gold corner brackets.
        if last_move is not None:
            for r, c in self._extract_move_cells(last_move):
                x0, y0, x1, y1 = self.cell_bounds(r, c)
                self._draw_corner_brackets(
                    x0 + 4, y0 + 4, x1 - 4, y1 - 4,
                    length=14,
                    color=THEME["last_move_ring"],
                    width=3,
                    tags=("highlights",),
                )

        # 2. Legal destinations for the currently selected stack: refined emerald markers.
        for r, c in legal_destinations:
            x0, y0, x1, y1 = self.cell_bounds(r, c)
            self.canvas.create_rectangle(
                x0 + 5, y0 + 5, x1 - 5, y1 - 5,
                outline=THEME["legal_dest_ring"],
                width=2,
                dash=(5, 3),
                tags=("highlights",),
            )
            # Small target pip in bottom-left corner so it never clashes with stack badges.
            px = x0 + 13
            py = y1 - 13
            self.canvas.create_oval(
                px - 4.5, py - 4.5, px + 4.5, py + 4.5,
                fill=THEME["legal_dest_ring"],
                outline=THEME["legal_dest_fill"],
                width=1.2,
                tags=("highlights",),
            )

        # 3. Selected cell: distinct warm terracotta double border.
        if selected_cell is not None:
            r, c = selected_cell
            x0, y0, x1, y1 = self.cell_bounds(r, c)
            self.canvas.create_rectangle(
                x0 + 2, y0 + 2, x1 - 2, y1 - 2,
                outline=THEME["selected_ring"],
                width=3.5,
                tags=("highlights",),
            )

    # Draws a move preview path on top of pieces with source marker, directional arrow, and drop badges.
    def _draw_move_preview(self, move: Move) -> None:
        cells = self._extract_move_cells(move)
        if not cells:
            return

        # Highlight source square distinctly.
        sr, sc = cells[0]
        sx0, sy0, sx1, sy1 = self.cell_bounds(sr, sc)
        self.canvas.create_rectangle(
            sx0 + 6, sy0 + 6, sx1 - 6, sy1 - 6,
            outline=THEME["preview_ring"],
            width=2.5,
            tags=("preview_overlay",),
        )

        if len(cells) < 2 or move.distribution is None:
            return

        # Draw directional path line from source through every destination center.
        centers = []
        for r, c in cells:
            x0, y0, x1, y1 = self.cell_bounds(r, c)
            centers.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0))

        flat_coords = [coord for pt in centers for coord in pt]
        self.canvas.create_line(
            *flat_coords,
            fill=THEME["preview_ring"],
            width=3.2,
            arrow=tk.LAST,
            arrowshape=(11, 13, 5),
            tags=("preview_overlay",),
        )

        # Highlight each destination cell and display a drop-count badge (+N).
        for step_idx, (r, c) in enumerate(cells[1:]):
            x0, y0, x1, y1 = self.cell_bounds(r, c)
            self.canvas.create_rectangle(
                x0 + 5, y0 + 5, x1 - 5, y1 - 5,
                outline=THEME["preview_ring"],
                width=3,
                tags=("preview_overlay",),
            )
            drop_count = move.distribution[step_idx]
            bx = x0 + 18
            by = y0 + 16
            draw_rounded_rect(
                self.canvas,
                bx - 12, by - 9, bx + 12, by + 9,
                radius=6,
                fill=THEME["preview_badge_bg"],
                outline=THEME["preview_ring"],
                width=1.4,
                tags=("preview_overlay",),
            )
            self.canvas.create_text(
                bx, by,
                text=f"+{drop_count}",
                fill=THEME["text_main"],
                font=("Segoe UI", 8, "bold"),
                tags=("preview_overlay",),
            )

    # Draws clean corner-bracket indicators inside a rectangle.
    def _draw_corner_brackets(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        length: float,
        color: str,
        width: float,
        tags: tuple[str, ...],
    ) -> None:
        corners = [
            (x0, y0 + length, x0, y0, x0 + length, y0),
            (x1 - length, y0, x1, y0, x1, y0 + length),
            (x0, y1 - length, x0, y1, x0 + length, y1),
            (x1 - length, y1, x1, y1, x1, y1 - length),
        ]
        for pts in corners:
            self.canvas.create_line(
                *pts, fill=color, width=width, capstyle=tk.ROUND, joinstyle=tk.ROUND, tags=tags
            )

    # Returns all (row, col) coordinates involved in a Move (source plus destinations).
    def _extract_move_cells(self, move: Move) -> list[tuple[int, int]]:
        cells = [(move.row, move.col)]
        if (
            move.move_type == MoveType.MOVE
            and move.direction is not None
            and move.distribution is not None
        ):
            dr, dc = DIRECTIONS[move.direction]
            for step in range(1, len(move.distribution) + 1):
                cells.append((move.row + dr * step, move.col + dc * step))
        return cells

    # Renders a physical 3D stack of Tak pieces centered cleanly inside its cell.
    def draw_stack(
        self,
        x0: float,
        y0: float,
        stack: list[Piece],
        row: Optional[int] = None,
        col: Optional[int] = None,
    ) -> None:
        if not stack:
            return

        s = float(self.cell_size)
        cx = x0 + s * 0.50

        if row is not None and col is not None:
            shadow_color = self._tile_shadow_color(row, col)
        else:
            shadow_color = THEME["tile_dark_shadow"]

        # Display up to 6 physical layers to keep tall stacks legible and strictly within cell bounds.
        max_visible = 6
        visible = stack[-max_visible:]
        num_below = len(visible) - 1
        top = visible[-1]

        # Adapt base anchor and vertical spacing smoothly based on stack height and top piece geometry.
        base_cy = y0 + s * (0.54 + min(num_below, 4) * 0.032)
        if top.piece_type == PieceType.FLAT:
            max_rise = s * 0.31
        else:
            max_rise = s * 0.24
        step_offset = min(s * 0.082, max_rise / max(1, num_below))

        # Draw buried pieces from bottom to top as layered circular wooden discs.
        for idx, piece in enumerate(visible[:-1]):
            cy = base_cy - idx * step_offset
            layer_shadow = shadow_color if idx == 0 else None
            draw_flat_stone(
                self.canvas,
                cx,
                cy,
                s,
                piece.color,
                shadow_color=layer_shadow,
                tags=("pieces",),
                is_buried=True,
            )

        # Draw the controlling top piece prominently.
        top_cy = base_cy - num_below * step_offset
        top_shadow = shadow_color if num_below == 0 else "#4a3b2c"

        if top.piece_type == PieceType.FLAT:
            draw_flat_stone(
                self.canvas,
                cx,
                top_cy,
                s,
                top.color,
                shadow_color=top_shadow if num_below == 0 else None,
                tags=("pieces",),
                is_buried=False,
            )
        elif top.piece_type == PieceType.STANDING:
            draw_standing_stone(
                self.canvas,
                cx,
                top_cy,
                s,
                top.color,
                shadow_color=top_shadow,
                tags=("pieces",),
            )
        else:
            draw_capstone(
                self.canvas,
                cx,
                top_cy,
                s,
                top.color,
                shadow_color=top_shadow,
                tags=("pieces",),
            )

        # Draw a crisp height badge in the upper-right corner whenever height > 1.
        if len(stack) > 1:
            bx = x0 + s - 15
            by = y0 + 14
            badge_r = 10.5 if len(stack) < 10 else 12.0
            self.canvas.create_oval(
                bx - badge_r,
                by - 10,
                bx + badge_r,
                by + 10,
                fill="#221913",
                outline=THEME["gold"],
                width=1.5,
                tags=("pieces",),
            )
            self.canvas.create_text(
                bx,
                by,
                text=str(len(stack)),
                fill=THEME["text_main"],
                font=("Segoe UI", 8, "bold"),
                tags=("pieces",),
            )