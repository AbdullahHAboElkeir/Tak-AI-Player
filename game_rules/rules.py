from typing import Optional, Sequence
from board_representation.board import (
    GameState,
    Piece,
    PieceType,
    PlayerColor,
)


# Allowed orthogonal movement directions mapped to (row_delta, col_delta).
DIRECTIONS: dict[str, tuple[int, int]] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}


# Enforces official Tak rules for opening moves, piece placements, and stack movements.
class GameRules:
    # Executes one of the two mandatory opening moves by placing an opponent's flat stone on an empty cell.
    def opening_move(self, game: GameState, row: int, col: int) -> None:
        player = game.players[game.current_player]

        if game.move_number >= 2:
            raise ValueError("Opening moves are already finished")
        if not player.has_opening_stone():
            raise ValueError("Opening stone already used")
        if not game.board.is_valid_position(row, col):
            raise ValueError("Position is outside the board")
        if not game.board.is_empty(row, col):
            raise ValueError("Position is not empty")

        opening_color = (
            PlayerColor.BLACK
            if player.color == PlayerColor.WHITE
            else PlayerColor.WHITE
        )
        game.board.place_piece(row, col, Piece(opening_color, PieceType.FLAT))
        player.use_opening_stone()
        game.switch_turn()

    # Places a flat stone, standing stone, or capstone for the current player after the opening phase.
    def place_piece(
        self,
        game: GameState,
        row: int,
        col: int,
        piece_type: PieceType,
    ) -> None:
        player = game.players[game.current_player]

        if game.move_number < 2:
            raise ValueError("Opening move required")
        if not game.board.is_valid_position(row, col):
            raise ValueError("Position is outside the board")
        if not game.board.is_empty(row, col):
            raise ValueError("Position is not empty")

        if not self.is_valid_move(
            game, "PLACE", row, col, piece_type=piece_type
        ):
            if piece_type not in (
                PieceType.FLAT,
                PieceType.STANDING,
                PieceType.CAPSTONE,
            ):
                raise ValueError("Invalid piece type")
            if piece_type == PieceType.CAPSTONE:
                raise ValueError("No capstone remaining")
            raise ValueError("No stones remaining")

        game.board.place_piece(row, col, Piece(player.color, piece_type))
        if piece_type in (PieceType.FLAT, PieceType.STANDING):
            player.use_stone()
        else:
            player.use_capstone()
        game.switch_turn()

    # Checks whether a piece can legally land on destination_stack (a capstone may flatten a wall only when dropped alone).
    def can_stack(
        self,
        destination_stack: list[Piece],
        piece: Piece,
        pieces_to_drop: int = 1,
    ) -> bool:
        if not destination_stack:
            return True

        top = destination_stack[-1]
        if top.piece_type == PieceType.FLAT:
            return True

        # Official Tak rule: a capstone can flatten a standing stone only when moving onto it alone.
        if top.piece_type == PieceType.STANDING:
            return (
                piece.piece_type == PieceType.CAPSTONE
                and pieces_to_drop == 1
            )

        # No piece can ever stack on top of a capstone.
        return False

    # Validates whether an OPENING, PLACE, or MOVE action is legal under official Tak rules.
    def is_valid_move(
        self,
        game: GameState,
        move_type: str,
        row: int,
        col: int,
        piece_type: Optional[PieceType] = None,
        direction: Optional[str] = None,
        count: Optional[int] = None,
        distribution: Optional[Sequence[int]] = None,
    ) -> bool:
        player = game.players[game.current_player]

        if not game.board.is_valid_position(row, col):
            return False

        # Opening phase: only OPENING moves are allowed during the first two turns.
        if move_type == "OPENING":
            return (
                game.move_number < 2
                and player.has_opening_stone()
                and game.board.is_empty(row, col)
            )

        # Regular placements and stack moves are forbidden until both opening moves are completed.
        if game.move_number < 2:
            return False

        if move_type == "PLACE":
            if not game.board.is_empty(row, col):
                return False
            if piece_type in (PieceType.FLAT, PieceType.STANDING):
                return player.has_stones()
            return piece_type == PieceType.CAPSTONE and player.has_capstone()

        if move_type != "MOVE":
            return False

        stack = game.board.get_stack(row, col)
        carry_limit = game.board.size

        if (
            not stack
            or stack[-1].color != player.color
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1
            or count > len(stack)
            or count > carry_limit
            or direction not in DIRECTIONS
            or not distribution
            or any(
                not isinstance(number, int)
                or isinstance(number, bool)
                or number <= 0
                for number in distribution
            )
            or sum(distribution) != count
        ):
            return False

        row_change, col_change = DIRECTIONS[direction]
        # Carried pieces keep their bottom-to-top order so the bottom-most piece drops first.
        carried = stack[-count:]
        piece_index = 0

        for step, pieces_to_drop in enumerate(distribution, start=1):
            new_row = row + row_change * step
            new_col = col + col_change * step
            if not game.board.is_valid_position(new_row, new_col):
                return False

            destination = game.board.get_stack(new_row, new_col).copy()
            for _ in range(pieces_to_drop):
                piece = carried[piece_index]
                if not self.can_stack(destination, piece, pieces_to_drop):
                    return False

                if (
                    destination
                    and destination[-1].piece_type == PieceType.STANDING
                    and piece.piece_type == PieceType.CAPSTONE
                ):
                    standing = destination[-1]
                    destination[-1] = Piece(standing.color, PieceType.FLAT)

                destination.append(piece)
                piece_index += 1

        return True

    # Executes a validated stack move in one orthogonal direction, dropping pieces bottom-to-top and flattening walls if applicable.
    def move_stack(
        self,
        game: GameState,
        row: int,
        col: int,
        direction: str,
        count: int,
        distribution: Sequence[int],
    ) -> None:
        if not self.is_valid_move(
            game,
            "MOVE",
            row,
            col,
            direction=direction,
            count=count,
            distribution=distribution,
        ):
            raise ValueError("Invalid move")

        row_change, col_change = DIRECTIONS[direction]
        # remove_top_pieces returns the top N pieces in bottom-to-top order.
        carried = game.board.remove_top_pieces(row, col, count)
        if carried is None:
            raise ValueError("Failed to pick up pieces from stack")

        piece_index = 0
        for step, pieces_to_drop in enumerate(distribution, start=1):
            destination_row = row + row_change * step
            destination_col = col + col_change * step
            destination = game.board.get_stack(destination_row, destination_col)

            for _ in range(pieces_to_drop):
                piece = carried[piece_index]
                if not self.can_stack(destination, piece, pieces_to_drop):
                    raise ValueError("Piece cannot be placed on this stack")

                if (
                    destination
                    and destination[-1].piece_type == PieceType.STANDING
                    and piece.piece_type == PieceType.CAPSTONE
                ):
                    standing = destination[-1]
                    destination[-1] = Piece(standing.color, PieceType.FLAT)

                destination.append(piece)
                piece_index += 1

        game.switch_turn()