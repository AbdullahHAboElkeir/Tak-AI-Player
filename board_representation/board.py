from enum import Enum
from dataclasses import dataclass, field
from typing import Optional


# Represents the two players in a Tak game.
class PlayerColor(Enum):
    WHITE = "white"
    BLACK = "black"


# Represents the three official piece types in Tak.
class PieceType(Enum):
    FLAT = "flat"
    STANDING = "standing"
    CAPSTONE = "capstone"


# Immutable representation of a single Tak piece (color + type).
@dataclass(frozen=True)
class Piece:
    color: PlayerColor
    piece_type: PieceType


# Tracks a player's color and remaining piece inventory (20 regular stones + 1 opening stone + 1 capstone).
@dataclass
class Player:
    color: PlayerColor
    stones_remaining: int = 20
    capstones_remaining: int = 1
    opening_stone_remaining: int = 1

    # Checks if the player still has regular stones (used for flat or standing placements).
    def has_stones(self) -> bool:
        return self.stones_remaining > 0

    # Checks if the player still has a capstone available.
    def has_capstone(self) -> bool:
        return self.capstones_remaining > 0

    # Checks if the player has not yet placed their mandatory opening stone.
    def has_opening_stone(self) -> bool:
        return self.opening_stone_remaining > 0

    # Consumes one regular stone from the player's inventory; returns False if none remain.
    def use_stone(self) -> bool:
        if self.stones_remaining <= 0:
            return False
        self.stones_remaining -= 1
        return True

    # Consumes the player's opening stone; returns False if already used.
    def use_opening_stone(self) -> bool:
        if self.opening_stone_remaining <= 0:
            return False
        self.opening_stone_remaining -= 1
        return True

    # Consumes the player's capstone; returns False if none remain.
    def use_capstone(self) -> bool:
        if self.capstones_remaining <= 0:
            return False
        self.capstones_remaining -= 1
        return True


# Represents the 2D Tak game board where each cell holds a stack of Piece objects (index -1 is the top).
class Board:
    # Initializes an empty size x size board (default 5x5) and validates the board size.
    def __init__(self, size: int = 5):
        if type(size) is not int or size < 3:
            raise ValueError(
                "Board size must be an integer of at least 3."
            )

        self.size = size

        # Each cell contains a stack of pieces ordered bottom-to-top (last element is the top piece).
        self.grid: list[list[list[Piece]]] = [
            [[] for _ in range(size)]
            for _ in range(size)
        ]

    # Checks whether (row, col) lies within the board boundaries.
    def is_valid_position(self, row: int, col: int) -> bool:
        return 0 <= row < self.size and 0 <= col < self.size

    # Returns the list (stack) of pieces at (row, col); raises IndexError if out of bounds.
    def get_stack(self, row: int, col: int) -> list[Piece]:
        if not self.is_valid_position(row, col):
            raise IndexError("Invalid board position.")

        return self.grid[row][col]

    # Returns the top (controlling) piece at (row, col), or None if the cell is empty.
    def get_top_piece(
        self, row: int, col: int
    ) -> Optional[Piece]:
        stack = self.get_stack(row, col)
        return stack[-1] if stack else None

    # Returns the number of pieces stacked at (row, col).
    def get_stack_height(self, row: int, col: int) -> int:
        return len(self.get_stack(row, col))

    # Checks whether the cell at (row, col) has no pieces.
    def is_empty(self, row: int, col: int) -> bool:
        return self.get_stack_height(row, col) == 0

    # Places a single piece on an empty cell; returns False if the position is invalid, occupied, or not a Piece.
    def place_piece(
        self, row: int, col: int, piece: Piece
    ) -> bool:
        if not self.is_valid_position(row, col):
            return False

        if not isinstance(piece, Piece):
            return False

        if not self.is_empty(row, col):
            return False

        self.grid[row][col].append(piece)
        return True

    # Removes and returns the top piece from (row, col), or None if the cell is empty.
    def remove_top_piece(
        self, row: int, col: int
    ) -> Optional[Piece]:
        stack = self.get_stack(row, col)

        if not stack:
            return None

        return stack.pop()

    # Removes and returns the top N pieces in bottom-to-top order, or None if position/count is invalid.
    def remove_top_pieces(
        self, row: int, col: int, count: int
    ) -> Optional[list[Piece]]:
        if not self.is_valid_position(row, col):
            return None

        stack = self.grid[row][col]
        if count <= 0 or count > len(stack):
            return None

        removed = stack[-count:]
        del stack[-count:]
        return removed

    # Appends a validated non-empty list of pieces onto the top of the stack at (row, col).
    def add_to_stack(
        self, row: int, col: int, pieces: list[Piece]
    ) -> bool:
        if not self.is_valid_position(row, col):
            return False

        if not pieces:
            return False

        if not all(isinstance(piece, Piece) for piece in pieces):
            return False

        self.grid[row][col].extend(pieces)
        return True

    # Replaces the entire stack at (row, col) with a shallow copy of the given pieces list (useful for setup/tests).
    def set_stack(
        self, row: int, col: int, pieces: list[Piece]
    ) -> None:
        if not self.is_valid_position(row, col):
            raise IndexError("Invalid board position.")

        self.grid[row][col] = list(pieces)

    # Returns a flat list containing every piece currently on the board.
    def get_all_pieces(self) -> list[Piece]:
        pieces = []

        for row in self.grid:
            for stack in row:
                pieces.extend(stack)

        return pieces

    # Creates an independent copy of the board (safe because Piece instances are immutable).
    def clone(self) -> "Board":
        new_board = Board(self.size)

        for row in range(self.size):
            for col in range(self.size):
                new_board.grid[row][col] = (
                    self.grid[row][col].copy()
                )

        return new_board

    # Prints a readable text representation of the board showing each stack's top piece and height.
    def display(self) -> None:
        print("\n" + "=" * (self.size * 12))

        for row in range(self.size):
            for col in range(self.size):
                stack = self.grid[row][col]

                if not stack:
                    cell = "Empty"
                else:
                    top = stack[-1]
                    cell = (
                        f"{top.color.value[0].upper()}-"
                        f"{top.piece_type.value[0].upper()}"
                        f"({len(stack)})"
                    )

                print(f"{cell:^10}", end=" ")

            print()

        print("=" * (self.size * 12))


# Holds the complete state of a Tak game: board, both players' inventories, active turn, and move counter.
@dataclass
class GameState:
    board: Board = field(default_factory=Board)

    players: dict[PlayerColor, Player] = field(default_factory=lambda: {
        PlayerColor.WHITE: Player(PlayerColor.WHITE),
        PlayerColor.BLACK: Player(PlayerColor.BLACK),
    })

    current_player: PlayerColor = PlayerColor.WHITE
    move_number: int = 0

    # Alternates the active player between WHITE and BLACK and increments the move counter.
    def switch_turn(self) -> None:
        if self.current_player == PlayerColor.WHITE:
            self.current_player = PlayerColor.BLACK
        else:
            self.current_player = PlayerColor.WHITE

        self.move_number += 1

    # Returns an independent deep copy of the game state for safe search-tree exploration.
    def clone(self) -> "GameState":
        return GameState(
            board=self.board.clone(),
            players={
                color: Player(
                    color=player.color,
                    stones_remaining=player.stones_remaining,
                    capstones_remaining=player.capstones_remaining,
                    opening_stone_remaining=player.opening_stone_remaining,
                )
                for color, player in self.players.items()
            },
            current_player=self.current_player,
            move_number=self.move_number,
        )