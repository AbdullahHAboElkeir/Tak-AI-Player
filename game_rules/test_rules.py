import pytest

from board_representation.board import GameState, Piece, PieceType, PlayerColor
from game_rules.rules import GameRules


# Verifies that the first opening move places an opponent's flat stone and switches turns.
def test_opening_move_gives_opponent_the_opening_piece():
    game = GameState()
    rules = GameRules()

    rules.opening_move(game, 0, 0)

    piece = game.board.get_top_piece(0, 0)
    assert piece == Piece(PlayerColor.BLACK, PieceType.FLAT)
    assert game.current_player == PlayerColor.BLACK
    assert game.move_number == 1


# Verifies that regular placements and stack moves are rejected before both opening moves finish.
def test_cannot_place_or_move_during_opening_phase():
    game = GameState()
    rules = GameRules()

    assert not rules.is_valid_move(game, "PLACE", 0, 0, piece_type=PieceType.FLAT)
    assert not rules.is_valid_move(
        game, "MOVE", 0, 0, direction="RIGHT", count=1, distribution=[1]
    )

    with pytest.raises(ValueError):
        rules.place_piece(game, 0, 0, PieceType.FLAT)


# Verifies that placing a piece after opening moves updates the board, inventory, and turn.
def test_place_piece_requires_opening_moves_and_consumes_inventory():
    game = GameState()
    rules = GameRules()
    game.move_number = 2

    rules.place_piece(game, 0, 0, PieceType.STANDING)

    assert game.board.get_top_piece(0, 0) == Piece(
        PlayerColor.WHITE,
        PieceType.STANDING,
    )
    assert game.players[PlayerColor.WHITE].stones_remaining == 19
    assert game.current_player == PlayerColor.BLACK
    assert game.move_number == 3


# Verifies that placement fails when the player has no remaining stones or capstones.
def test_place_piece_rejects_empty_inventory():
    game = GameState()
    rules = GameRules()
    game.move_number = 2
    game.players[PlayerColor.WHITE].stones_remaining = 0
    game.players[PlayerColor.WHITE].capstones_remaining = 0

    assert not rules.is_valid_move(game, "PLACE", 0, 0, piece_type=PieceType.FLAT)
    assert not rules.is_valid_move(game, "PLACE", 0, 0, piece_type=PieceType.STANDING)
    assert not rules.is_valid_move(game, "PLACE", 0, 0, piece_type=PieceType.CAPSTONE)


# Verifies that stack movement drops pieces in official bottom-to-top order.
def test_move_stack_drops_pieces_bottom_to_top():
    game = GameState()
    rules = GameRules()
    game.move_number = 2
    game.board.set_stack(
        1,
        1,
        [
            Piece(PlayerColor.WHITE, PieceType.FLAT),
            Piece(PlayerColor.WHITE, PieceType.STANDING),
        ],
    )

    rules.move_stack(game, 1, 1, "RIGHT", 2, [1, 1])

    assert game.board.get_stack_height(1, 1) == 0
    # Bottom piece (FLAT) drops first onto (1, 2); top piece (STANDING) drops last onto (1, 3).
    assert game.board.get_stack(1, 2) == [
        Piece(PlayerColor.WHITE, PieceType.FLAT)
    ]
    assert game.board.get_stack(1, 3) == [
        Piece(PlayerColor.WHITE, PieceType.STANDING)
    ]
    assert game.current_player == PlayerColor.BLACK
    assert game.move_number == 3


# Verifies that picking up more pieces than the board carry limit (5 on 5x5) is rejected.
def test_move_stack_enforces_carry_limit():
    game = GameState()
    rules = GameRules()
    game.move_number = 2
    game.board.set_stack(
        2,
        0,
        [Piece(PlayerColor.WHITE, PieceType.FLAT) for _ in range(6)],
    )

    assert not rules.is_valid_move(
        game, "MOVE", 2, 0, direction="RIGHT", count=6, distribution=[6]
    )
    assert rules.is_valid_move(
        game, "MOVE", 2, 0, direction="RIGHT", count=5, distribution=[5]
    )


# Verifies that a capstone flattens a standing stone when moving onto it alone.
def test_capstone_flattens_standing_stone_when_alone():
    game = GameState()
    rules = GameRules()
    game.move_number = 2
    game.board.set_stack(
        2,
        1,
        [
            Piece(PlayerColor.WHITE, PieceType.FLAT),
            Piece(PlayerColor.WHITE, PieceType.CAPSTONE),
        ],
    )
    game.board.set_stack(
        2,
        3,
        [Piece(PlayerColor.BLACK, PieceType.STANDING)],
    )

    # Drops FLAT on (2, 2) and CAPSTONE alone on (2, 3), flattening the black wall.
    rules.move_stack(game, 2, 1, "RIGHT", 2, [1, 1])

    assert game.board.get_stack(2, 2) == [
        Piece(PlayerColor.WHITE, PieceType.FLAT)
    ]
    assert game.board.get_stack(2, 3) == [
        Piece(PlayerColor.BLACK, PieceType.FLAT),
        Piece(PlayerColor.WHITE, PieceType.CAPSTONE),
    ]


# Verifies that a capstone cannot flatten a standing stone if dropped together with another piece.
def test_capstone_cannot_flatten_wall_with_extra_piece_on_same_cell():
    game = GameState()
    rules = GameRules()
    game.move_number = 2
    game.board.set_stack(
        2,
        1,
        [
            Piece(PlayerColor.WHITE, PieceType.FLAT),
            Piece(PlayerColor.WHITE, PieceType.CAPSTONE),
        ],
    )
    game.board.set_stack(
        2,
        2,
        [Piece(PlayerColor.BLACK, PieceType.STANDING)],
    )

    assert not rules.is_valid_move(
        game, "MOVE", 2, 1, direction="RIGHT", count=2, distribution=[2]
    )


# Verifies that no piece—not even another capstone—can move onto a capstone.
def test_cannot_stack_on_capstone():
    game = GameState()
    rules = GameRules()
    game.move_number = 2
    game.board.set_stack(2, 1, [Piece(PlayerColor.WHITE, PieceType.CAPSTONE)])
    game.board.set_stack(2, 2, [Piece(PlayerColor.BLACK, PieceType.CAPSTONE)])

    assert not rules.is_valid_move(
        game, "MOVE", 2, 1, direction="RIGHT", count=1, distribution=[1]
    )