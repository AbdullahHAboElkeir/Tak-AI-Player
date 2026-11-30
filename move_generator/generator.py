from typing import Optional

from board_representation.board import (
    GameState,
    Piece,
    PieceType,
)
from game_rules.rules import DIRECTIONS, GameRules
from game_rules.win_condition import WinCondition
from move_generator.move import Move, MoveType


# Generates all legal Tak moves for any GameState and applies unified Move objects safely.
class MoveGenerator:
    # Initializes the generator with GameRules and WinCondition instances for rule consistency.
    def __init__(
        self,
        rules: Optional[GameRules] = None,
        win_condition: Optional[WinCondition] = None,
    ) -> None:
        self.rules = rules if rules is not None else GameRules()
        self.win_condition = (
            win_condition if win_condition is not None else WinCondition()
        )

    # Checks whether the game has ended via a win condition or a full-board draw.
    def is_game_over(self, game: GameState) -> bool:
        if self.win_condition.check_win_condition(game) is not None:
            return True
        return self.win_condition.is_board_full(game.board)

    # Generates all legal opening moves on empty cells during the first two turns.
    def generate_opening_moves(self, game: GameState) -> list[Move]:
        player = game.players[game.current_player]
        if game.move_number >= 2 or not player.has_opening_stone():
            return []

        moves: list[Move] = []
        size = game.board.size
        for row in range(size):
            for col in range(size):
                if game.board.is_empty(row, col):
                    moves.append(Move.opening(row, col))
        return moves

    # Generates all legal flat, standing, and capstone placement moves on empty cells.
    def generate_placement_moves(self, game: GameState) -> list[Move]:
        if game.move_number < 2:
            return []

        player = game.players[game.current_player]
        available_types: list[PieceType] = []

        if player.has_stones():
            available_types.append(PieceType.FLAT)
            available_types.append(PieceType.STANDING)
        if player.has_capstone():
            available_types.append(PieceType.CAPSTONE)

        if not available_types:
            return []

        moves: list[Move] = []
        size = game.board.size
        for row in range(size):
            for col in range(size):
                if game.board.is_empty(row, col):
                    for piece_type in available_types:
                        moves.append(Move.place(row, col, piece_type))
        return moves

    # Recursively finds all valid drop distributions along one direction with early pruning on blocked cells.
    def _explore_distributions(
        self,
        game: GameState,
        start_row: int,
        start_col: int,
        direction: str,
        carried: list[Piece],
        piece_index: int,
        step: int,
        current_dist: list[int],
        results: list[Move],
    ) -> None:
        remaining = len(carried) - piece_index
        if remaining == 0:
            results.append(
                Move.stack_move(
                    start_row,
                    start_col,
                    direction,
                    len(carried),
                    current_dist,
                )
            )
            return

        row_change, col_change = DIRECTIONS[direction]
        target_row = start_row + row_change * step
        target_col = start_col + col_change * step
        if not game.board.is_valid_position(target_row, target_col):
            return

        # Simulate dropping pieces sequentially on a copy of the destination stack to match GameRules.
        simulated_dest = game.board.get_stack(target_row, target_col).copy()

        for drop_count in range(1, remaining + 1):
            piece = carried[piece_index + drop_count - 1]
            if not self.rules.can_stack(simulated_dest, piece):
                break

            if (
                simulated_dest
                and simulated_dest[-1].piece_type == PieceType.STANDING
                and piece.piece_type == PieceType.CAPSTONE
            ):
                standing = simulated_dest[-1]
                simulated_dest[-1] = Piece(standing.color, PieceType.FLAT)

            simulated_dest.append(piece)

            current_dist.append(drop_count)
            self._explore_distributions(
                game=game,
                start_row=start_row,
                start_col=start_col,
                direction=direction,
                carried=carried,
                piece_index=piece_index + drop_count,
                step=step + 1,
                current_dist=current_dist,
                results=results,
            )
            current_dist.pop()

    # Generates all legal stack movement moves for stacks controlled by the current player within the carry limit.
    def generate_stack_moves(self, game: GameState) -> list[Move]:
        if game.move_number < 2:
            return []

        player_color = game.current_player
        board = game.board
        carry_limit = board.size
        moves: list[Move] = []

        for row in range(board.size):
            for col in range(board.size):
                stack = board.get_stack(row, col)
                if not stack or stack[-1].color != player_color:
                    continue

                max_pickup = min(len(stack), carry_limit)
                for count in range(1, max_pickup + 1):
                    # Match GameRules drop order when carrying pieces from the top of the stack.
                    carried = list(reversed(stack[-count:]))
                    for direction in DIRECTIONS:
                        self._explore_distributions(
                            game=game,
                            start_row=row,
                            start_col=col,
                            direction=direction,
                            carried=carried,
                            piece_index=0,
                            step=1,
                            current_dist=[],
                            results=moves,
                        )

        return moves

    # Returns all legal moves for the current player, or an empty list if the game is already over.
    def get_legal_moves(self, game: GameState) -> list[Move]:
        if self.is_game_over(game):
            return []

        if game.move_number < 2:
            return self.generate_opening_moves(game)

        placement_moves = self.generate_placement_moves(game)
        stack_moves = self.generate_stack_moves(game)
        return placement_moves + stack_moves

    # Applies a Move object to the game state (on a cloned copy by default to keep search trees safe).
    def apply_move(
        self,
        game: GameState,
        move: Move,
        clone: bool = True,
    ) -> GameState:
        target_game = game.clone() if clone else game

        if move.move_type == MoveType.OPENING:
            self.rules.opening_move(target_game, move.row, move.col)
            return target_game

        if move.move_type == MoveType.PLACE:
            if move.piece_type is None:
                raise ValueError("Placement move requires a piece_type")
            self.rules.place_piece(
                target_game, move.row, move.col, move.piece_type
            )
            return target_game

        if move.move_type == MoveType.MOVE:
            if (
                move.direction is None
                or move.count is None
                or move.distribution is None
            ):
                raise ValueError(
                    "Stack move requires direction, count, and distribution"
                )
            self.rules.move_stack(
                target_game,
                move.row,
                move.col,
                move.direction,
                move.count,
                list(move.distribution),
            )
            return target_game

        raise ValueError(f"Unsupported move type: {move.move_type}")


# Shared default generator instance for module-level helper functions.
_DEFAULT_GENERATOR = MoveGenerator()


# Convenience function that returns all legal moves for the current GameState.
def get_legal_moves(game: GameState) -> list[Move]:
    return _DEFAULT_GENERATOR.get_legal_moves(game)


# Convenience function that applies a Move to a GameState (cloning first by default).
def apply_move(
    game: GameState,
    move: Move,
    clone: bool = True,
) -> GameState:
    return _DEFAULT_GENERATOR.apply_move(game, move, clone=clone)