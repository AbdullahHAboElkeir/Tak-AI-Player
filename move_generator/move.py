from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

from board_representation.board import PieceType


# Represents the three legal action categories in Tak.
class MoveType(Enum):
    OPENING = "OPENING"
    PLACE = "PLACE"
    MOVE = "MOVE"


# Immutable unified representation of any single Tak move (opening, placement, or stack movement).
@dataclass(frozen=True)
class Move:
    move_type: MoveType
    row: int
    col: int
    piece_type: Optional[PieceType] = None
    direction: Optional[str] = None
    count: Optional[int] = None
    distribution: Optional[tuple[int, ...]] = None

    # Creates an opening move that places an opponent's flat stone at (row, col).
    @classmethod
    def opening(cls, row: int, col: int) -> "Move":
        return cls(
            move_type=MoveType.OPENING,
            row=row,
            col=col,
        )

    # Creates a placement move that puts piece_type on the empty cell (row, col).
    @classmethod
    def place(cls, row: int, col: int, piece_type: PieceType) -> "Move":
        return cls(
            move_type=MoveType.PLACE,
            row=row,
            col=col,
            piece_type=piece_type,
        )

    # Creates a stack movement move starting from (row, col) with a tuple distribution of drops.
    @classmethod
    def stack_move(
        cls,
        row: int,
        col: int,
        direction: str,
        count: int,
        distribution: Sequence[int],
    ) -> "Move":
        return cls(
            move_type=MoveType.MOVE,
            row=row,
            col=col,
            direction=direction,
            count=count,
            distribution=tuple(distribution),
        )

    # Returns a clear human-readable string describing the move for debugging and display.
    def __str__(self) -> str:
        if self.move_type == MoveType.OPENING:
            return f"OPENING at ({self.row}, {self.col})"

        if self.move_type == MoveType.PLACE:
            piece_name = self.piece_type.value if self.piece_type else "unknown"
            return f"PLACE {piece_name} at ({self.row}, {self.col})"

        return (
            f"MOVE {self.count} from ({self.row}, {self.col}) "
            f"{self.direction} drop {self.distribution}"
        )