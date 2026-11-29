from collections import deque
from typing import Callable, Optional

from board_representation.board import (
    Board,
    GameState,
    PieceType,
    PlayerColor,
)


# Orthogonal neighbor offsets used for road connectivity (up, down, left, right).
DIRECTIONS: list[tuple[int, int]] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
]


# Evaluates official Tak winning conditions: road wins, double roads, flat wins, and draws.
class WinCondition:
    # Resolves which player acted last so simultaneous double roads award the win to the active mover.
    def _resolve_active_player(
        self,
        game: GameState,
        last_player: Optional[PlayerColor] = None,
    ) -> PlayerColor:
        if last_player is not None:
            return last_player
        if game.move_number > 0:
            return (
                PlayerColor.BLACK
                if game.current_player == PlayerColor.WHITE
                else PlayerColor.WHITE
            )
        return game.current_player

    # Checks if the cell at (row, col) is controlled by color with a road-eligible piece (FLAT or CAPSTONE).
    def is_road_piece(
        self,
        board: Board,
        row: int,
        col: int,
        color: PlayerColor,
    ) -> bool:
        stack = board.get_stack(row, col)
        if not stack:
            return False

        top = stack[-1]
        return top.color == color and top.piece_type != PieceType.STANDING

    # Runs a BFS from starting edge cells to check if color connects to the opposite edge orthogonally.
    def _has_edge_to_edge_road(
        self,
        board: Board,
        color: PlayerColor,
        start_cells: list[tuple[int, int]],
        is_target_edge: Callable[[int, int], bool],
    ) -> bool:
        queue: deque[tuple[int, int]] = deque()
        visited: set[tuple[int, int]] = set()

        for row, col in start_cells:
            if self.is_road_piece(board, row, col, color):
                if is_target_edge(row, col):
                    return True
                queue.append((row, col))
                visited.add((row, col))

        while queue:
            row, col = queue.popleft()
            for row_change, col_change in DIRECTIONS:
                new_row = row + row_change
                new_col = col + col_change

                if not board.is_valid_position(new_row, new_col):
                    continue
                if (new_row, new_col) in visited:
                    continue
                if not self.is_road_piece(board, new_row, new_col, color):
                    continue

                if is_target_edge(new_row, new_col):
                    return True

                visited.add((new_row, new_col))
                queue.append((new_row, new_col))

        return False

    # Checks whether color has completed an orthogonal road connecting TOP-to-BOTTOM or LEFT-to-RIGHT.
    def has_road(self, board: Board, color: PlayerColor) -> bool:
        size = board.size

        # Check vertical road (top edge row == 0 to bottom edge row == size - 1).
        top_edge = [(0, col) for col in range(size)]
        if self._has_edge_to_edge_road(
            board, color, top_edge, lambda r, c: r == size - 1
        ):
            return True

        # Check horizontal road (left edge col == 0 to right edge col == size - 1).
        left_edge = [(row, 0) for row in range(size)]
        if self._has_edge_to_edge_road(
            board, color, left_edge, lambda r, c: c == size - 1
        ):
            return True

        return False

    # Counts all visible flat stones belonging to color (any stack whose top piece is a FLAT stone).
    def count_flat_stones(self, board: Board, color: PlayerColor) -> int:
        count = 0

        for row in range(board.size):
            for col in range(board.size):
                stack = board.get_stack(row, col)
                if (
                    stack
                    and stack[-1].color == color
                    and stack[-1].piece_type == PieceType.FLAT
                ):
                    count += 1

        return count

    # Checks whether every cell on the board contains at least one piece.
    def is_board_full(self, board: Board) -> bool:
        for row in range(board.size):
            for col in range(board.size):
                if board.is_empty(row, col):
                    return False
        return True

    # Checks whether the given player has placed all stones and capstones from their reserve.
    def has_exhausted_pieces(self, game: GameState, color: PlayerColor) -> bool:
        player = game.players[color]
        return (
            player.stones_remaining == 0
            and player.capstones_remaining == 0
            and player.opening_stone_remaining == 0
        )

    # Determines the flat-win winner by comparing visible top flat stones; returns None on a tie (draw).
    def flat_stone_win(self, board: Board) -> Optional[PlayerColor]:
        white_flats = self.count_flat_stones(board, PlayerColor.WHITE)
        black_flats = self.count_flat_stones(board, PlayerColor.BLACK)

        if white_flats > black_flats:
            return PlayerColor.WHITE
        if black_flats > white_flats:
            return PlayerColor.BLACK
        return None

    # Checks whether the game has reached any official terminal state (road, full board, or exhausted reserve).
    def is_game_over(self, game: GameState) -> bool:
        board = game.board
        if (
            self.has_road(board, PlayerColor.WHITE)
            or self.has_road(board, PlayerColor.BLACK)
        ):
            return True

        if self.is_board_full(board):
            return True

        return (
            self.has_exhausted_pieces(game, PlayerColor.WHITE)
            or self.has_exhausted_pieces(game, PlayerColor.BLACK)
        )

    # Returns the terminal reason string ("road_win", "double_road", "flat_win_board_full", "flat_win_no_pieces", "draw") or None if ongoing.
    def get_terminal_reason(
        self,
        game: GameState,
        last_player: Optional[PlayerColor] = None,
    ) -> Optional[str]:
        board = game.board
        white_road = self.has_road(board, PlayerColor.WHITE)
        black_road = self.has_road(board, PlayerColor.BLACK)

        if white_road and black_road:
            return "double_road"
        if white_road or black_road:
            return "road_win"

        board_full = self.is_board_full(board)
        pieces_exhausted = (
            self.has_exhausted_pieces(game, PlayerColor.WHITE)
            or self.has_exhausted_pieces(game, PlayerColor.BLACK)
        )

        if board_full or pieces_exhausted:
            if self.flat_stone_win(board) is None:
                return "draw"
            if board_full:
                return "flat_win_board_full"
            return "flat_win_no_pieces"

        return None

    # Returns the winning PlayerColor if the game has a winner, or None if the game is ongoing or ended in a draw.
    def check_win_condition(
        self,
        game: GameState,
        last_player: Optional[PlayerColor] = None,
    ) -> Optional[PlayerColor]:
        board = game.board
        white_road = self.has_road(board, PlayerColor.WHITE)
        black_road = self.has_road(board, PlayerColor.BLACK)

        # Official Tak rule: on a simultaneous double road, the player who made the move wins.
        if white_road and black_road:
            return self._resolve_active_player(game, last_player)
        if white_road:
            return PlayerColor.WHITE
        if black_road:
            return PlayerColor.BLACK

        # If no road exists, full board or any exhausted reserve ends the game by flat stone count.
        if (
            self.is_board_full(board)
            or self.has_exhausted_pieces(game, PlayerColor.WHITE)
            or self.has_exhausted_pieces(game, PlayerColor.BLACK)
        ):
            return self.flat_stone_win(board)

        return None