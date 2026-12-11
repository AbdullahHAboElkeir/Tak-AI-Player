import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional

from ai_player.heuristic import TakHeuristic
from ai_player.minimax import MinimaxAI
from board_representation.board import (
    GameState,
    Piece,
    PieceType,
    PlayerColor,
)
from game_rules.rules import DIRECTIONS
from game_rules.win_condition import WinCondition
from gui_renderer import THEME, TakBoardRenderer, draw_piece_icon
from move_generator.generator import MoveGenerator
from move_generator.move import Move, MoveType

try:
    from ai_player.heuristic import Heuristic1, Heuristic2
except ImportError:
    class Heuristic1(TakHeuristic):  # type: ignore[no-redef]
        def __init__(self, win_condition: Optional[WinCondition] = None) -> None:
            super().__init__(win_condition=win_condition)

    class Heuristic2(TakHeuristic):  # type: ignore[no-redef]
        def __init__(self, win_condition: Optional[WinCondition] = None) -> None:
            super().__init__(
                win_condition=win_condition,
                weights={"road_distance": 0.0, "tak_threat": 0.0},
            )

# Board layout constants (scalable via TakBoardRenderer).
CELL_SIZE = 92
BOARD_MARGIN = 40
BOARD_PIXELS = CELL_SIZE * 5 + BOARD_MARGIN * 2

DIRECTION_ARROWS: dict[str, str] = {
    "UP": "↑ UP",
    "DOWN": "↓ DOWN",
    "LEFT": "← LEFT",
    "RIGHT": "→ RIGHT",
}

HEURISTIC_CHOICES: list[str] = [
    "Heuristic 1 (A* + Features)",
    "Heuristic 2 (Features Only)",
]


# Interactive desktop GUI for playing and demonstrating the Tak AI Player.
class TakGUI:
    # Initializes the Tkinter window, game engine components, UI variables, and initial board state.
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Tak AI Player — Tabletop Edition")
        self.root.configure(bg=THEME["app_bg"])
        self.root.resizable(False, False)

        self.win_condition = WinCondition()
        self.generator = MoveGenerator(win_condition=self.win_condition)
        self.heuristic = Heuristic1(win_condition=self.win_condition)

        self.game = GameState()
        self.session_id: int = 0
        self.ai_thinking: bool = False
        self.ai_paused: bool = False
        self.selected_cell: Optional[tuple[int, int]] = None
        self.selected_cell_moves: list[Move] = []
        self.legal_destinations: set[tuple[int, int]] = set()
        self.hover_cell: Optional[tuple[int, int]] = None
        self.preview_move: Optional[Move] = None
        self.last_move: Optional[Move] = None
        self.last_ai_stats: Optional[dict[str, object]] = None
        self.game_over_announced: bool = False
        self._feedback_message: Optional[str] = None
        self._feedback_after_id: Optional[str] = None
        self._is_closing: bool = False

        # Control variables bound to sidebar widgets.
        self.mode_var = tk.StringVar(value="Human (W) vs AI (B)")
        self.depth_var = tk.IntVar(value=2)
        self.time_limit_var = tk.DoubleVar(value=1.5)
        self.alpha_beta_var = tk.BooleanVar(value=True)
        self.white_heuristic_var = tk.StringVar(value=HEURISTIC_CHOICES[0])
        self.black_heuristic_var = tk.StringVar(value=HEURISTIC_CHOICES[0])
        self.piece_type_var = tk.StringVar(value="FLAT")

        self._piece_selector_tiles: dict[str, dict[str, object]] = {}
        self._stat_value_labels: dict[str, tk.Label] = {}

        self._configure_ttk_styles()
        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._refresh_all()

    # Builds the requested heuristic instance from a UI label.
    def _create_evaluator(self, label: str) -> TakHeuristic:
        if "Heuristic 2" in label:
            return Heuristic2(win_condition=self.win_condition)
        return Heuristic1(win_condition=self.win_condition)

    # Returns short tag for telemetry and move history display.
    def _short_heuristic_tag(self, label: str) -> str:
        return "H2" if "Heuristic 2" in label else "H1"

    # Selects which heuristic label applies to the upcoming AI turn.
    def _get_active_ai_heuristic_label(self, ai_color: PlayerColor) -> str:
        mode = self.mode_var.get()
        if mode == "AI vs AI":
            if ai_color == PlayerColor.WHITE:
                return self.white_heuristic_var.get()
            return self.black_heuristic_var.get()
        if mode == "AI (W) vs Human (B)":
            return self.white_heuristic_var.get()
        if mode == "Human (W) vs AI (B)":
            return self.black_heuristic_var.get()
        return self.white_heuristic_var.get()

    # Configures ttk widget styles to blend seamlessly with the dark walnut theme.
    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Tak.TCombobox",
            fieldbackground=THEME["input_bg"],
            background=THEME["card_bg"],
            foreground=THEME["text_main"],
            arrowcolor=THEME["gold"],
            bordercolor=THEME["card_border"],
            lightcolor=THEME["card_border"],
            darkcolor=THEME["card_border"],
            padding=4,
        )
        style.map(
            "Tak.TCombobox",
            fieldbackground=[("readonly", THEME["input_bg"])],
            foreground=[("readonly", THEME["text_main"])],
            selectbackground=[("readonly", THEME["teal"])],
            selectforeground=[("readonly", THEME["text_main"])],
        )
        style.configure(
            "Tak.TSpinbox",
            fieldbackground=THEME["input_bg"],
            background=THEME["card_bg"],
            foreground=THEME["text_main"],
            arrowcolor=THEME["gold"],
            bordercolor=THEME["card_border"],
            padding=3,
        )
        self.root.option_add("*TCombobox*Listbox.background", THEME["card_bg"])
        self.root.option_add("*TCombobox*Listbox.foreground", THEME["text_main"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", THEME["teal"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", THEME["text_main"])

    # Builds the main horizontal layout: wooden board centerpiece on the left and tabletop sidebar on the right.
    def _build_layout(self) -> None:
        main_frame = tk.Frame(self.root, bg=THEME["app_bg"], padx=16, pady=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left column: title bar, wooden 5x5 canvas, and status/road-distance console.
        left_col = tk.Frame(main_frame, bg=THEME["app_bg"])
        left_col.pack(side=tk.LEFT, anchor=tk.N)

        header = tk.Frame(left_col, bg=THEME["app_bg"])
        header.pack(fill=tk.X, pady=(0, 8))

        title_wrap = tk.Frame(header, bg=THEME["app_bg"])
        title_wrap.pack(side=tk.LEFT)
        tk.Label(
            title_wrap,
            text="TAK",
            font=("Georgia", 20, "bold"),
            fg=THEME["gold"],
            bg=THEME["app_bg"],
        ).pack(side=tk.LEFT)
        tk.Label(
            title_wrap,
            text="  STRATEGY AI",
            font=("Segoe UI", 10, "bold"),
            fg=THEME["text_muted"],
            bg=THEME["app_bg"],
        ).pack(side=tk.LEFT, pady=(6, 0))

        self.turn_badge = tk.Label(
            header,
            text="TURN 0  •  WHITE TO PLAY",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["teal"],
            padx=12,
            pady=5,
        )
        self.turn_badge.pack(side=tk.RIGHT, pady=(2, 0))

        # Board container with subtle raised rim.
        board_shell = tk.Frame(
            left_col,
            bg=THEME["frame_bevel_dark"],
            padx=2,
            pady=2,
        )
        board_shell.pack()

        self.canvas = tk.Canvas(
            board_shell,
            width=BOARD_PIXELS,
            height=BOARD_PIXELS,
            bg=THEME["frame_outer"],
            highlightthickness=0,
            cursor="hand2",
        )
        self.canvas.pack()
        self.renderer = TakBoardRenderer(
            self.canvas,
            board_size=self.game.board.size,
            cell_size=CELL_SIZE,
            margin=BOARD_MARGIN,
        )
        self.canvas.bind("<Button-1>", self._on_board_click)
        self.canvas.bind("<Motion>", self._on_board_hover)
        self.canvas.bind("<Leave>", self._on_board_leave)

        # Status and A* Road Proximity card directly beneath the board.
        status_card = tk.Frame(
            left_col,
            bg=THEME["card_bg"],
            highlightbackground=THEME["card_border"],
            highlightthickness=1,
            padx=12,
            pady=8,
        )
        status_card.pack(fill=tk.X, pady=(10, 0))

        self.status_label = tk.Label(
            status_card,
            text="Opening Phase: WHITE places a BLACK flat stone on any empty square.",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["card_bg"],
            anchor=tk.W,
            wraplength=BOARD_PIXELS - 28,
            justify=tk.LEFT,
        )
        self.status_label.pack(fill=tk.X)

        road_row = tk.Frame(status_card, bg=THEME["card_bg"])
        road_row.pack(fill=tk.X, pady=(6, 0))

        tk.Label(
            road_row,
            text="A* ROAD DISTANCE",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_muted"],
            bg=THEME["card_bg"],
        ).pack(side=tk.LEFT)

        self.white_dist_badge = tk.Label(
            road_row,
            text="WHITE: 5",
            font=("Consolas", 9, "bold"),
            fg="#1c1714",
            bg=THEME["white_top"],
            padx=8,
            pady=1,
        )
        self.white_dist_badge.pack(side=tk.LEFT, padx=(10, 6))

        self.black_dist_badge = tk.Label(
            road_row,
            text="BLACK: 5",
            font=("Consolas", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["black_top"],
            highlightbackground=THEME["card_border"],
            highlightthickness=1,
            padx=8,
            pady=1,
        )
        self.black_dist_badge.pack(side=tk.LEFT)

        self.heuristic_label = tk.Label(
            road_row,
            text="Lower = closer to road",
            font=("Segoe UI", 8),
            fg=THEME["text_muted"],
            bg=THEME["card_bg"],
        )
        self.heuristic_label.pack(side=tk.RIGHT)

        # Right column: styled sidebar housing all controls, reserves, inspector, stats, and history.
        right_col = tk.Frame(
            main_frame,
            bg=THEME["panel_bg"],
            highlightbackground=THEME["card_border"],
            highlightthickness=1,
            padx=12,
            pady=10,
            width=372,
        )
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, padx=(16, 0))
        right_col.pack_propagate(False)

        self._build_reserves_section(right_col)
        self._build_piece_selector_section(right_col)
        self._build_stack_section(right_col)
        self._build_settings_section(right_col)
        self._build_stats_and_log_section(right_col)

    # Creates a consistently styled sidebar section card with a subtle header.
    def _create_card(
        self, parent: tk.Frame, title: Optional[str] = None, expand: bool = False
    ) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=THEME["card_bg"],
            highlightbackground=THEME["card_border"],
            highlightthickness=1,
            padx=10,
            pady=7,
        )
        if expand:
            card.pack(fill=tk.BOTH, expand=True, pady=(0, 0))
        else:
            card.pack(fill=tk.X, pady=(0, 7))

        if title:
            tk.Label(
                card,
                text=title,
                font=("Segoe UI", 8, "bold"),
                fg=THEME["gold"],
                bg=THEME["card_bg"],
            ).pack(anchor=tk.W, pady=(0, 4))
        return card

    # Attaches smooth hover color feedback to flat custom Tkinter buttons.
    def _bind_button_hover(
        self, button: tk.Button, normal_bg: str, hover_bg: str
    ) -> None:
        def on_enter(_e: tk.Event) -> None:
            if str(button["state"]) != tk.DISABLED:
                button.config(bg=hover_bg)

        def on_leave(_e: tk.Event) -> None:
            button.config(bg=normal_bg)

        button.bind("<Enter>", on_enter)
        button.bind("<Leave>", on_leave)

    # Builds side-by-side player reserve cards with active-turn highlights and miniature piece icons.
    def _build_reserves_section(self, parent: tk.Frame) -> None:
        wrapper = tk.Frame(parent, bg=THEME["panel_bg"])
        wrapper.pack(fill=tk.X, pady=(0, 7))

        self.white_card = tk.Frame(
            wrapper,
            bg=THEME["card_bg"],
            highlightbackground=THEME["gold"],
            highlightthickness=2,
            padx=8,
            pady=6,
        )
        self.white_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))

        w_head = tk.Frame(self.white_card, bg=THEME["card_bg"])
        w_head.pack(fill=tk.X)
        w_icon = tk.Canvas(
            w_head, width=24, height=24, bg=THEME["card_bg"], highlightthickness=0
        )
        w_icon.pack(side=tk.LEFT, padx=(0, 5))
        draw_piece_icon(w_icon, PieceType.FLAT, PlayerColor.WHITE, size=24)
        tk.Label(
            w_head,
            text="WHITE",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["card_bg"],
        ).pack(side=tk.LEFT)

        self.white_reserve_label = tk.Label(
            self.white_card,
            text="Stones: 20  •  Cap: 1",
            font=("Consolas", 8),
            fg=THEME["text_secondary"],
            bg=THEME["card_bg"],
            anchor=tk.W,
        )
        self.white_reserve_label.pack(fill=tk.X, pady=(3, 0))

        self.black_card = tk.Frame(
            wrapper,
            bg=THEME["card_bg"],
            highlightbackground=THEME["card_border"],
            highlightthickness=1,
            padx=8,
            pady=6,
        )
        self.black_card.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(4, 0))

        b_head = tk.Frame(self.black_card, bg=THEME["card_bg"])
        b_head.pack(fill=tk.X)
        b_icon = tk.Canvas(
            b_head, width=24, height=24, bg=THEME["card_bg"], highlightthickness=0
        )
        b_icon.pack(side=tk.LEFT, padx=(0, 5))
        draw_piece_icon(b_icon, PieceType.FLAT, PlayerColor.BLACK, size=24)
        tk.Label(
            b_head,
            text="BLACK",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["card_bg"],
        ).pack(side=tk.LEFT)

        self.black_reserve_label = tk.Label(
            self.black_card,
            text="Stones: 20  •  Cap: 1",
            font=("Consolas", 8),
            fg=THEME["text_secondary"],
            bg=THEME["card_bg"],
            anchor=tk.W,
        )
        self.black_reserve_label.pack(fill=tk.X, pady=(3, 0))

    # Builds visual 3D piece-selector cards for choosing Flat, Standing (Wall), or Capstone placements.
    def _build_piece_selector_section(self, parent: tk.Frame) -> None:
        card = self._create_card(parent, "PIECE TO PLACE  (CLICK EMPTY SQUARE)")
        row = tk.Frame(card, bg=THEME["card_bg"])
        row.pack(fill=tk.X)

        items = [
            ("FLAT", "Flat Stone", PieceType.FLAT),
            ("STANDING", "Standing Wall", PieceType.STANDING),
            ("CAPSTONE", "Capstone", PieceType.CAPSTONE),
        ]

        for idx, (value, caption, ptype) in enumerate(items):
            pad_left = 0 if idx == 0 else 4
            pad_right = 0 if idx == len(items) - 1 else 4
            tile = tk.Frame(
                row,
                bg=THEME["input_bg"],
                highlightbackground=THEME["card_border"],
                highlightthickness=2,
                padx=4,
                pady=4,
                cursor="hand2",
            )
            tile.pack(
                side=tk.LEFT, fill=tk.X, expand=True, padx=(pad_left, pad_right)
            )

            icon_canvas = tk.Canvas(
                tile,
                width=42,
                height=38,
                bg=THEME["input_bg"],
                highlightthickness=0,
                cursor="hand2",
            )
            icon_canvas.pack()

            lbl = tk.Label(
                tile,
                text=caption,
                font=("Segoe UI", 8, "bold"),
                fg=THEME["text_secondary"],
                bg=THEME["input_bg"],
                cursor="hand2",
            )
            lbl.pack()

            for widget in (tile, icon_canvas, lbl):
                widget.bind(
                    "<Button-1>",
                    lambda _e, v=value: self._select_piece_type(v),
                )

            self._piece_selector_tiles[value] = {
                "frame": tile,
                "canvas": icon_canvas,
                "label": lbl,
                "piece_type": ptype,
            }

        self._refresh_piece_selector_visuals()

    # Updates the selected piece type variable and refreshes visual highlights on the piece tiles.
    def _select_piece_type(self, piece_value: str) -> None:
        self.piece_type_var.set(piece_value)
        self._refresh_piece_selector_visuals()

    # Redraws the piece selector icons in the active player's color and highlights the selected card.
    def _refresh_piece_selector_visuals(self) -> None:
        selected = self.piece_type_var.get()
        display_color = self.game.current_player
        for value, parts in self._piece_selector_tiles.items():
            is_active = value == selected
            bg = THEME["hover_bg"] if is_active else THEME["input_bg"]
            border = THEME["gold"] if is_active else THEME["card_border"]
            fg = THEME["text_main"] if is_active else THEME["text_muted"]

            frame = parts["frame"]
            icon_canvas = parts["canvas"]
            label = parts["label"]
            ptype = parts["piece_type"]
            assert isinstance(frame, tk.Frame)
            assert isinstance(icon_canvas, tk.Canvas)
            assert isinstance(label, tk.Label)
            assert isinstance(ptype, PieceType)

            frame.config(bg=bg, highlightbackground=border)
            icon_canvas.config(bg=bg)
            label.config(bg=bg, fg=fg)
            draw_piece_icon(icon_canvas, ptype, display_color, size=38)

    # Builds the visual stack inspector and clickable list of legal stack movements for the selected cell.
    def _build_stack_section(self, parent: tk.Frame) -> None:
        card = self._create_card(parent, "STACK INSPECTOR & LEGAL MOVES")

        self.stack_info_label = tk.Label(
            card,
            text="Click any occupied square to inspect its stack layers.",
            font=("Segoe UI", 8),
            fg=THEME["text_muted"],
            bg=THEME["card_bg"],
            anchor=tk.W,
            wraplength=325,
            justify=tk.LEFT,
        )
        self.stack_info_label.pack(fill=tk.X)

        self.stack_strip_canvas = tk.Canvas(
            card,
            height=26,
            bg=THEME["input_bg"],
            highlightbackground=THEME["card_border"],
            highlightthickness=1,
        )
        self.stack_strip_canvas.pack(fill=tk.X, pady=(4, 5))

        list_frame = tk.Frame(card, bg=THEME["card_bg"])
        list_frame.pack(fill=tk.X)
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.moves_listbox = tk.Listbox(
            list_frame,
            height=4,
            bg=THEME["input_bg"],
            fg=THEME["text_main"],
            selectbackground=THEME["teal"],
            selectforeground=THEME["text_main"],
            font=("Consolas", 8),
            yscrollcommand=scrollbar.set,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=THEME["card_border"],
            activestyle="none",
        )
        self.moves_listbox.pack(side=tk.LEFT, fill=tk.X, expand=True)
        scrollbar.config(command=self.moves_listbox.yview)
        self.moves_listbox.bind("<<ListboxSelect>>", self._on_stack_move_select)
        self.moves_listbox.bind(
            "<Double-Button-1>", self._execute_selected_stack_move
        )

        self.exec_stack_btn = tk.Button(
            card,
            text="Execute Stack Move",
            command=self._execute_selected_stack_move,
            bg=THEME["coral"],
            fg=THEME["text_main"],
            activebackground=THEME["coral_hover"],
            activeforeground=THEME["text_main"],
            disabledforeground="#7d6e63",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            pady=4,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self.exec_stack_btn.pack(fill=tk.X, pady=(5, 0))
        self._bind_button_hover(
            self.exec_stack_btn, THEME["coral"], THEME["coral_hover"]
        )

    # Builds game mode, heuristic selectors (H1 / H2), depth, time limit, Alpha-Beta toggle, and action buttons.
    def _build_settings_section(self, parent: tk.Frame) -> None:
        card = self._create_card(parent, "MATCH & AI CONTROLS")

        mode_row = tk.Frame(card, bg=THEME["card_bg"])
        mode_row.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            mode_row,
            text="Mode",
            fg=THEME["text_secondary"],
            bg=THEME["card_bg"],
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        mode_box = ttk.Combobox(
            mode_row,
            textvariable=self.mode_var,
            state="readonly",
            style="Tak.TCombobox",
            width=24,
            values=[
                "Human (W) vs AI (B)",
                "AI (W) vs Human (B)",
                "Human vs Human",
                "AI vs AI",
            ],
        )
        mode_box.pack(side=tk.RIGHT)
        mode_box.bind("<<ComboboxSelected>>", lambda _e: self._on_mode_changed())

        h_row = tk.Frame(card, bg=THEME["card_bg"])
        h_row.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            h_row,
            text="W / B Heur.",
            fg=THEME["text_secondary"],
            bg=THEME["card_bg"],
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        self.white_h_box = ttk.Combobox(
            h_row,
            textvariable=self.white_heuristic_var,
            state="readonly",
            style="Tak.TCombobox",
            width=14,
            values=HEURISTIC_CHOICES,
        )
        self.white_h_box.pack(side=tk.LEFT, padx=(4, 4))

        self.black_h_box = ttk.Combobox(
            h_row,
            textvariable=self.black_heuristic_var,
            state="readonly",
            style="Tak.TCombobox",
            width=14,
            values=HEURISTIC_CHOICES,
        )
        self.black_h_box.pack(side=tk.RIGHT)

        params_row = tk.Frame(card, bg=THEME["card_bg"])
        params_row.pack(fill=tk.X, pady=(0, 4))

        tk.Label(
            params_row,
            text="Depth",
            fg=THEME["text_secondary"],
            bg=THEME["card_bg"],
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        ttk.Spinbox(
            params_row,
            from_=1,
            to=3,
            width=3,
            textvariable=self.depth_var,
            style="Tak.TSpinbox",
        ).pack(side=tk.LEFT, padx=(5, 10))

        tk.Label(
            params_row,
            text="Limit(s)",
            fg=THEME["text_secondary"],
            bg=THEME["card_bg"],
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        ttk.Spinbox(
            params_row,
            from_=0.2,
            to=5.0,
            increment=0.2,
            width=4,
            textvariable=self.time_limit_var,
            style="Tak.TSpinbox",
        ).pack(side=tk.LEFT, padx=(5, 10))

        ab_check = tk.Checkbutton(
            params_row,
            text="Alpha-Beta",
            variable=self.alpha_beta_var,
            fg=THEME["text_main"],
            bg=THEME["card_bg"],
            selectcolor=THEME["input_bg"],
            activebackground=THEME["card_bg"],
            activeforeground=THEME["gold"],
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        )
        ab_check.pack(side=tk.RIGHT)

        btn_row = tk.Frame(card, bg=THEME["card_bg"])
        btn_row.pack(fill=tk.X, pady=(2, 0))

        new_btn = tk.Button(
            btn_row,
            text="New Game",
            command=self._start_new_game,
            bg=THEME["teal"],
            fg=THEME["text_main"],
            activebackground=THEME["teal_hover"],
            activeforeground=THEME["text_main"],
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            pady=4,
            cursor="hand2",
        )
        new_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._bind_button_hover(new_btn, THEME["teal"], THEME["teal_hover"])

        self.pause_btn = tk.Button(
            btn_row,
            text="Pause AI",
            command=self._toggle_pause,
            bg=THEME["slate_btn"],
            fg=THEME["text_main"],
            activebackground=THEME["slate_btn_hover"],
            activeforeground=THEME["text_main"],
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            pady=4,
            cursor="hand2",
        )
        self.pause_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))
        self._bind_button_hover(
            self.pause_btn, THEME["slate_btn"], THEME["slate_btn_hover"]
        )

    # Builds the compact AI telemetry metric grid and scrollable move history card.
    def _build_stats_and_log_section(self, parent: tk.Frame) -> None:
        stats_card = self._create_card(parent, "AI SEARCH TELEMETRY")

        grid = tk.Frame(stats_card, bg=THEME["card_bg"])
        grid.pack(fill=tk.X)

        metrics = [
            ("depth", "DEPTH", "—"),
            ("nodes", "NODES", "—"),
            ("pruned", "PRUNED", "—"),
            ("time", "TIME", "—"),
            ("score", "EVAL", "—"),
        ]
        for idx, (key, label_text, initial) in enumerate(metrics):
            cell = tk.Frame(
                grid,
                bg=THEME["input_bg"],
                highlightbackground=THEME["card_border"],
                highlightthickness=1,
                padx=4,
                pady=3,
            )
            cell.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 3, 0))
            grid.columnconfigure(idx, weight=1)

            tk.Label(
                cell,
                text=label_text,
                font=("Segoe UI", 7, "bold"),
                fg=THEME["text_muted"],
                bg=THEME["input_bg"],
            ).pack()
            val_lbl = tk.Label(
                cell,
                text=initial,
                font=("Consolas", 8, "bold"),
                fg=THEME["text_main"],
                bg=THEME["input_bg"],
            )
            val_lbl.pack()
            self._stat_value_labels[key] = val_lbl

        # Retained summary label for compatibility and crisp status phrasing.
        self.ai_stats_label = tk.Label(
            stats_card,
            text="Awaiting AI move...",
            font=("Segoe UI", 7),
            fg=THEME["text_muted"],
            bg=THEME["card_bg"],
            anchor=tk.W,
        )
        self.ai_stats_label.pack(fill=tk.X, pady=(4, 0))

        log_card = self._create_card(parent, "MOVE HISTORY", expand=True)
        log_frame = tk.Frame(log_card, bg=THEME["card_bg"])
        log_frame.pack(fill=tk.BOTH, expand=True)

        log_scroll = tk.Scrollbar(log_frame)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.history_listbox = tk.Listbox(
            log_frame,
            height=4,
            bg=THEME["input_bg"],
            fg=THEME["text_secondary"],
            selectbackground=THEME["hover_bg"],
            selectforeground=THEME["text_main"],
            font=("Consolas", 8),
            yscrollcommand=log_scroll.set,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=THEME["card_border"],
            activestyle="none",
        )
        self.history_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.config(command=self.history_listbox.yview)

    # Marks window closure so background threads avoid scheduling updates onto a destroyed Tk root.
    def _on_close(self) -> None:
        self._is_closing = True
        self.session_id += 1
        self.root.destroy()

    # Refreshes UI and schedules AI immediately if the user switches mode mid-game onto an AI turn.
    def _on_mode_changed(self) -> None:
        self._refresh_all()
        self._maybe_schedule_ai()

    # Returns True if the current turn belongs to an AI player under the selected game mode.
    def _is_ai_turn(self) -> bool:
        mode = self.mode_var.get()
        if mode == "Human (W) vs AI (B)":
            return self.game.current_player == PlayerColor.BLACK
        if mode == "AI (W) vs Human (B)":
            return self.game.current_player == PlayerColor.WHITE
        if mode == "AI vs AI":
            return True
        return False

    # Resets the game state, clears UI selections and logs, and triggers AI if AI starts first.
    def _start_new_game(self) -> None:
        self.session_id += 1
        self.game = GameState()
        self.ai_thinking = False
        self.ai_paused = False
        self.pause_btn.config(text="Pause AI")
        self.selected_cell = None
        self.selected_cell_moves = []
        self.legal_destinations = set()
        self.preview_move = None
        self.last_move = None
        self.last_ai_stats = None
        self.game_over_announced = False
        self._clear_inline_feedback()
        self.history_listbox.delete(0, tk.END)
        self._clear_stack_listbox()
        self._draw_stack_strip([])
        self.stack_info_label.config(
            text="Click any occupied square to inspect its stack layers.",
            fg=THEME["text_muted"],
        )
        self._refresh_all()
        self._maybe_schedule_ai()

    # Toggles pause state for AI turns (especially useful during AI vs AI demonstrations).
    def _toggle_pause(self) -> None:
        self.ai_paused = not self.ai_paused
        self.pause_btn.config(
            text="Resume AI" if self.ai_paused else "Pause AI"
        )
        self._refresh_all()
        if not self.ai_paused:
            self._maybe_schedule_ai()

    # Displays a non-intrusive temporary warning message in the status bar for invalid actions.
    def _show_inline_feedback(self, message: str, duration_ms: int = 2600) -> None:
        self._clear_inline_feedback()
        self._feedback_message = message
        self.status_label.config(text=message, fg=THEME["coral_hover"])
        self._feedback_after_id = self.root.after(
            duration_ms, self._clear_inline_feedback_and_refresh
        )

    # Clears any pending inline warning timer.
    def _clear_inline_feedback(self) -> None:
        if self._feedback_after_id is not None:
            try:
                self.root.after_cancel(self._feedback_after_id)
            except tk.TclError:
                pass
            self._feedback_after_id = None
        self._feedback_message = None

    # Restores normal status messaging after an inline warning expires.
    def _clear_inline_feedback_and_refresh(self) -> None:
        self._feedback_after_id = None
        self._feedback_message = None
        if not self._is_closing:
            self._refresh_status_text()

    # Returns all board coordinates touched by a Move for visual highlighting.
    def _get_move_cells(self, move: Optional[Move]) -> list[tuple[int, int]]:
        if move is None:
            return []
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

    # Redraws the wooden 5x5 board, highlights, 3D piece stacks, preview path, and hover indicator.
    def _draw_board(self) -> None:
        self.renderer.render_state(
            board=self.game.board,
            last_move=self.last_move,
            selected_cell=self.selected_cell,
            legal_destinations=self.legal_destinations,
            preview_move=self.preview_move,
            hover_cell=self.hover_cell,
        )

    # Draws a single cell's stack via the board renderer (preserved for interface compatibility).
    def _draw_stack(self, x0: int, y0: int, stack: list[Piece]) -> None:
        self.renderer.draw_stack(float(x0), float(y0), stack)

    # Renders visual color-coded layer chips from bottom to top inside the stack inspector strip.
    def _draw_stack_strip(self, stack: list[Piece]) -> None:
        c = self.stack_strip_canvas
        c.delete("all")
        if not stack:
            c.create_text(
                10,
                13,
                text="No stack selected",
                anchor=tk.W,
                fill=THEME["text_muted"],
                font=("Segoe UI", 8),
            )
            return

        x = 6
        for idx, piece in enumerate(stack):
            is_white = piece.color == PlayerColor.WHITE
            bg = THEME["white_top"] if is_white else THEME["black_top"]
            fg = "#1c1714" if is_white else THEME["text_main"]
            border = (
                THEME["gold"]
                if piece.piece_type == PieceType.CAPSTONE
                else (
                    THEME["coral"]
                    if piece.piece_type == PieceType.STANDING
                    else THEME["card_border"]
                )
            )
            short = (
                "F"
                if piece.piece_type == PieceType.FLAT
                else ("W" if piece.piece_type == PieceType.STANDING else "C")
            )
            label = f"{'W' if is_white else 'B'}-{short}"
            chip_w = 34
            c.create_rectangle(
                x, 4, x + chip_w, 22, fill=bg, outline=border, width=1.5
            )
            c.create_text(
                x + chip_w / 2.0,
                13,
                text=label,
                fill=fg,
                font=("Consolas", 7, "bold"),
            )
            x += chip_w + 4
            if idx < len(stack) - 1:
                c.create_text(
                    x + 2, 13, text="›", fill=THEME["text_muted"], font=("Segoe UI", 9)
                )
                x += 8

    # Updates the board canvas, reserves, piece selector, A* badges, AI telemetry, and turn status.
    def _refresh_all(self) -> None:
        self._draw_board()
        self._refresh_piece_selector_visuals()

        w = self.game.players[PlayerColor.WHITE]
        b = self.game.players[PlayerColor.BLACK]
        w_open = f" • Open: {w.opening_stone_remaining}" if w.opening_stone_remaining else ""
        b_open = f" • Open: {b.opening_stone_remaining}" if b.opening_stone_remaining else ""
        self.white_reserve_label.config(
            text=f"Stones: {w.stones_remaining:2d} • Cap: {w.capstones_remaining}{w_open}"
        )
        self.black_reserve_label.config(
            text=f"Stones: {b.stones_remaining:2d} • Cap: {b.capstones_remaining}{b_open}"
        )

        # Highlight the active player's reserve card in antique gold.
        game_over = self.generator.is_game_over(self.game)
        if not game_over and self.game.current_player == PlayerColor.WHITE:
            self.white_card.config(highlightbackground=THEME["gold"], highlightthickness=2)
            self.black_card.config(highlightbackground=THEME["card_border"], highlightthickness=1)
        elif not game_over:
            self.white_card.config(highlightbackground=THEME["card_border"], highlightthickness=1)
            self.black_card.config(highlightbackground=THEME["gold"], highlightthickness=2)
        else:
            self.white_card.config(highlightbackground=THEME["card_border"], highlightthickness=1)
            self.black_card.config(highlightbackground=THEME["card_border"], highlightthickness=1)

        # Live A* road distance badges.
        w_dist = self.heuristic.shortest_road_distance(
            self.game.board, PlayerColor.WHITE
        )
        b_dist = self.heuristic.shortest_road_distance(
            self.game.board, PlayerColor.BLACK
        )
        w_str = "∞" if w_dist >= 10**5 else str(w_dist)
        b_str = "∞" if b_dist >= 10**5 else str(b_dist)
        self.white_dist_badge.config(text=f"WHITE: {w_str}")
        self.black_dist_badge.config(text=f"BLACK: {b_str}")

        # Update AI telemetry metric pills.
        if self.last_ai_stats:
            s = self.last_ai_stats
            self._stat_value_labels["depth"].config(text=str(s["depth_completed"]))
            self._stat_value_labels["nodes"].config(text=str(s["nodes_explored"]))
            self._stat_value_labels["pruned"].config(text=str(s["pruned_branches"]))
            self._stat_value_labels["time"].config(text=f"{s['search_time_sec']}s")
            self._stat_value_labels["score"].config(text=str(s["best_score"]))
            ab_mode = "Alpha-Beta ON" if s.get("alpha_beta_enabled", True) else "Plain Minimax"
            h_tag = str(s.get("heuristic_tag", "H1"))
            self.ai_stats_label.config(
                text=f"Last ({h_tag}, {ab_mode}) completed at depth {s['depth_completed']}.",
                fg=THEME["text_secondary"],
            )
        else:
            for lbl in self._stat_value_labels.values():
                lbl.config(text="—")
            self.ai_stats_label.config(
                text="Awaiting AI move...", fg=THEME["text_muted"]
            )

        self._refresh_status_text()

        if game_over and not self.game_over_announced:
            self.game_over_announced = True
            messagebox.showinfo("Game Over", self._describe_result())

    # Updates the turn badge and status line while respecting any active inline warning message.
    def _refresh_status_text(self) -> None:
        if self.generator.is_game_over(self.game):
            result_text = self._describe_result()
            self.turn_badge.config(text="GAME OVER", bg=THEME["coral"])
            self.status_label.config(
                text=f"Game Over — {result_text}", fg=THEME["gold"]
            )
            return

        current = self.game.current_player.value.upper()
        badge_bg = THEME["teal"] if current == "WHITE" else "#493e36"
        self.turn_badge.config(
            text=f"TURN {self.game.move_number}  •  {current}",
            bg=badge_bg,
        )

        if self._feedback_message:
            self.status_label.config(
                text=self._feedback_message, fg=THEME["coral_hover"]
            )
            return

        self.status_label.config(fg=THEME["text_main"])
        if self.ai_thinking:
            h_tag = self._short_heuristic_tag(
                self._get_active_ai_heuristic_label(self.game.current_player)
            )
            self.status_label.config(
                text=f"AI ({current}, {h_tag}) is calculating the best move...",
                fg=THEME["gold"],
            )
        elif self.game.move_number < 2:
            opp = "BLACK" if current == "WHITE" else "WHITE"
            self.status_label.config(
                text=f"Opening Phase: {current} places a {opp} flat stone on any empty square."
            )
        elif self._is_ai_turn():
            self.status_label.config(
                text=(
                    f"AI ({current}) is paused. Click Resume AI to continue."
                    if self.ai_paused
                    else f"AI ({current}) turn..."
                )
            )
        else:
            self.status_label.config(
                text=f"{current}'s turn: Click an empty square to place, or select your stack to move."
            )

    # Returns a descriptive message explaining the game's final outcome.
    def _describe_result(self) -> str:
        winner = self.win_condition.check_win_condition(self.game)
        if winner is not None:
            if self.win_condition.has_road(self.game.board, winner):
                return f"{winner.value.upper()} won by ROAD!"
            if self.win_condition.all_stones_win(self.game, winner):
                return f"{winner.value.upper()} won by ALL STONES!"
            return f"{winner.value.upper()} won by FLAT SCORE!"
        if self.win_condition.is_board_full(self.game.board):
            return "DRAW (board full, tied flat score)!"
        return "Game ended."

    # Updates the lightweight hover ring as the pointer moves across board squares.
    def _on_board_hover(self, event: tk.Event) -> None:
        cell = self.renderer.pixel_to_cell(event.x, event.y)
        if cell != self.hover_cell:
            self.hover_cell = cell
            self.renderer.render_hover(self.hover_cell)

    # Clears the hover highlight when the pointer leaves the board canvas.
    def _on_board_leave(self, _event: tk.Event) -> None:
        if self.hover_cell is not None:
            self.hover_cell = None
            self.renderer.render_hover(None)

    # Handles left-clicks on the 5x5 board for opening moves, placements, and stack inspection/selection.
    def _on_board_click(self, event: tk.Event) -> None:
        if self.ai_thinking:
            self._show_inline_feedback("Please wait — AI is currently thinking.")
            return
        if self.generator.is_game_over(self.game):
            return

        cell = self.renderer.pixel_to_cell(event.x, event.y)
        if cell is None:
            return
        row, col = cell

        # Always allow inspecting an occupied cell's stack contents.
        if not self.game.board.is_empty(row, col):
            self._inspect_cell(row, col)
            return

        if self._is_ai_turn():
            self._show_inline_feedback("It is currently the AI's turn.")
            return

        # Empty cell clicked during human turn -> execute OPENING or PLACE move.
        legal_moves = self.generator.get_legal_moves(self.game)
        if self.game.move_number < 2:
            candidate = Move.opening(row, col)
        else:
            chosen_type = PieceType[self.piece_type_var.get()]
            candidate = Move.place(row, col, chosen_type)

        if candidate in legal_moves:
            self._clear_inline_feedback()
            self._commit_move(candidate)
        else:
            self._show_inline_feedback(
                f"Cannot place {self.piece_type_var.get().title()}: none remaining in reserve."
            )

    # Displays the clicked cell's stack (bottom-to-top) and highlights legal destinations if owned by the player.
    def _inspect_cell(self, row: int, col: int) -> None:
        self.selected_cell = (row, col)
        self.preview_move = None
        self.legal_destinations = set()
        stack = self.game.board.get_stack(row, col)

        top_owner = stack[-1].color.value.upper()
        self.stack_info_label.config(
            text=f"Square (R{row}, C{col}) • Height {len(stack)} • Controlled by {top_owner} (bottom → top)",
            fg=THEME["text_main"],
        )
        self._draw_stack_strip(stack)

        self._clear_stack_listbox()
        if self.game.move_number < 2 and not self._is_ai_turn():
            self._show_inline_feedback(
                "Opening phase: place an opponent flat stone on an empty square first."
            )
        elif (
            not self._is_ai_turn()
            and self.game.move_number >= 2
            and stack
            and stack[-1].color == self.game.current_player
        ):
            all_legal = self.generator.get_legal_moves(self.game)
            self.selected_cell_moves = [
                m
                for m in all_legal
                if m.move_type == MoveType.MOVE
                and m.row == row
                and m.col == col
            ]
            for move in self.selected_cell_moves:
                arrow = DIRECTION_ARROWS.get(move.direction or "", str(move.direction))
                self.moves_listbox.insert(
                    tk.END,
                    f" {arrow:<7} | pick {move.count} | drop {move.distribution}",
                )
                for dest in self._get_move_cells(move)[1:]:
                    self.legal_destinations.add(dest)

            if self.selected_cell_moves:
                self.exec_stack_btn.config(state=tk.NORMAL)
            else:
                self._show_inline_feedback(
                    f"No legal stack moves available from (R{row}, C{col})."
                )
        elif not self._is_ai_turn() and stack:
            self._show_inline_feedback(
                f"Inspecting opponent stack at (R{row}, C{col}) — select your own stack to move."
            )

        self._draw_board()

    # Clears the stack-move listbox and disables the execute button.
    def _clear_stack_listbox(self) -> None:
        self.selected_cell_moves = []
        self.preview_move = None
        self.moves_listbox.delete(0, tk.END)
        self.exec_stack_btn.config(state=tk.DISABLED)

    # Previews the complete path and drop counts of the highlighted stack move on the board canvas.
    def _on_stack_move_select(self, _event: tk.Event) -> None:
        selection = self.moves_listbox.curselection()
        if not selection:
            self.preview_move = None
        else:
            self.preview_move = self.selected_cell_moves[selection[0]]
        self._draw_board()

    # Executes the currently selected stack move from the sidebar listbox.
    def _execute_selected_stack_move(
        self, _event: Optional[tk.Event] = None
    ) -> None:
        if self.ai_thinking or self._is_ai_turn():
            return
        selection = self.moves_listbox.curselection()
        if not selection:
            self._show_inline_feedback("Select a stack move from the list first.")
            return
        chosen_move = self.selected_cell_moves[selection[0]]
        self._clear_inline_feedback()
        self._commit_move(chosen_move)

    # Applies a validated move to the live game state, logs it, refreshes the UI, and triggers AI if next.
    def _commit_move(
        self,
        move: Move,
        ai_stats: Optional[dict[str, object]] = None,
    ) -> None:
        mover = self.game.current_player.value.upper()
        turn_num = self.game.move_number
        self.generator.apply_move(self.game, move, clone=False)

        self.last_move = move
        if ai_stats is not None:
            self.last_ai_stats = ai_stats
            h_tag = str(ai_stats.get("heuristic_tag", ""))
            suffix = f" ({h_tag})" if h_tag else ""
            self.history_listbox.insert(
                tk.END, f" T{turn_num:02d} [{mover[0]}{suffix}] {move}"
            )
        else:
            self.history_listbox.insert(
                tk.END, f" T{turn_num:02d} [{mover[0]}] {move}"
            )
        self.history_listbox.see(tk.END)

        self.selected_cell = None
        self.legal_destinations = set()
        self._clear_stack_listbox()
        self._draw_stack_strip([])
        self.stack_info_label.config(
            text="Click any occupied square to inspect its stack layers.",
            fg=THEME["text_muted"],
        )

        self._refresh_all()
        self._maybe_schedule_ai()

    # Schedules an AI move after a brief visual delay if it is currently the AI's turn.
    def _maybe_schedule_ai(self) -> None:
        if (
            self._is_closing
            or self.ai_thinking
            or self.ai_paused
            or self.generator.is_game_over(self.game)
            or not self._is_ai_turn()
        ):
            return

        delay_ms = 350 if self.mode_var.get() == "AI vs AI" else 150
        self.root.after(delay_ms, self._start_ai_thread)

    # Launches MinimaxAI on a background thread using a cloned GameState to keep the GUI responsive.
    def _start_ai_thread(self) -> None:
        if (
            self._is_closing
            or self.ai_thinking
            or self.ai_paused
            or self.generator.is_game_over(self.game)
            or not self._is_ai_turn()
        ):
            return

        # Safely parse Spinbox values in case the user partially edited a numeric input.
        try:
            depth = max(1, min(3, int(self.depth_var.get())))
        except (tk.TclError, ValueError):
            depth = 2
            self.depth_var.set(depth)

        try:
            time_limit = max(0.1, float(self.time_limit_var.get()))
        except (tk.TclError, ValueError):
            time_limit = 1.5
            self.time_limit_var.set(time_limit)

        self.ai_thinking = True
        self._refresh_all()

        session = self.session_id
        snapshot = self.game.clone()
        ai_color = snapshot.current_player
        use_ab = bool(self.alpha_beta_var.get())
        chosen_h_label = self._get_active_ai_heuristic_label(ai_color)
        h_tag = self._short_heuristic_tag(chosen_h_label)

        def worker() -> None:
            evaluator = self._create_evaluator(chosen_h_label)
            ai = MinimaxAI(
                max_depth=depth,
                use_alpha_beta=use_ab,
                time_limit=time_limit,
                evaluator=evaluator,
            )
            chosen_move = ai.choose_move(snapshot, ai_color)
            stats = ai.get_stats()
            stats["heuristic_tag"] = h_tag
            if self._is_closing:
                return
            try:
                self.root.after(
                    0, lambda: self._on_ai_done(session, chosen_move, stats)
                )
            except (tk.TclError, RuntimeError):
                pass

        threading.Thread(target=worker, daemon=True).start()

    # Applies the AI's chosen move on the main UI thread if the game session has not been reset.
    def _on_ai_done(
        self,
        session: int,
        move: Optional[Move],
        stats: dict[str, object],
    ) -> None:
        if self._is_closing or session != self.session_id:
            return
        self.ai_thinking = False
        if move is None:
            self._refresh_all()
            return
        self._commit_move(move, ai_stats=stats)


# Entry point to launch the Tak AI Player desktop GUI.
def main() -> None:
    root = tk.Tk()
    TakGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()