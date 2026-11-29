from board_representation.board import Piece, PieceType, PlayerColor


# Allowed orthogonal movement directions mapped to (row_delta, col_delta).
DIRECTIONS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}


# Handles game rules for opening moves, piece placements, move validation, and stack movements.
class GameRules:
    # Executes an opening move by placing a flat stone of the opponent's color on an empty cell.
    def opening_move(self, game, row, col):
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

    # Places a flat stone, standing stone, or capstone for the current player after opening moves end.
    def place_piece(self, game, row, col, piece_type):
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

    # Validates whether a PLACE or MOVE action is legal, including inventory checks and board carry limit.
    def is_valid_move(
        self,
        game,
        move_type,
        row,
        col,
        piece_type=None,
        direction=None,
        count=None,
        distribution=None,
    ):
        player = game.players[game.current_player]

        if not game.board.is_valid_position(row, col):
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
            or count is None
            or count < 1
            or count > len(stack)
            or count > carry_limit
            or direction not in DIRECTIONS
            or not distribution
            or any(number <= 0 for number in distribution)
            or sum(distribution) != count
        ):
            return False

        row_change, col_change = DIRECTIONS[direction]
        carried = list(reversed(stack[-count:]))
        piece_index = 0

        for i, pieces_to_drop in enumerate(distribution, start=1):
            new_row = row + row_change * i
            new_col = col + col_change * i
            if not game.board.is_valid_position(new_row, new_col):
                return False

            destination = game.board.get_stack(new_row, new_col).copy()
            for _ in range(pieces_to_drop):
                piece = carried[piece_index]
                if not self.can_stack(destination, piece):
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

    # Checks if a piece can be placed on top of destination_stack (empty, flat top, or standing top with capstone).
    def can_stack(self, destination_stack, piece):
        if not destination_stack:
            return True

        top = destination_stack[-1]
        return top.piece_type == PieceType.FLAT or (
            top.piece_type == PieceType.STANDING
            and piece.piece_type == PieceType.CAPSTONE
        )

    # Moves a validated number of pieces from a stack in a straight orthogonal direction according to distribution.
    def move_stack(self, game, row, col, direction, count, distribution):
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
        stack = game.board.get_stack(row, col)
        carried = list(reversed(stack[-count:]))
        game.board.remove_top_pieces(row, col, count)

        piece_index = 0
        for i, pieces_to_drop in enumerate(distribution, start=1):
            destination_row = row + row_change * i
            destination_col = col + col_change * i
            destination = game.board.get_stack(destination_row, destination_col)

            for _ in range(pieces_to_drop):
                piece = carried[piece_index]
                if not self.can_stack(destination, piece):
                    raise ValueError("Piece cannot be placed on this stack")

                if (
                    destination
                    and destination[-1].piece_type == PieceType.STANDING
                    and piece.piece_type == PieceType.CAPSTONE
                ):
                    standing = destination[-1]
                    destination[-1] = Piece(
                        standing.color,
                        PieceType.FLAT,
                    )

                destination.append(piece)
                piece_index += 1
        game.switch_turn()