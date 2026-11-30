from board_representation.board import GameState, Piece, PieceType, PlayerColor
from game_rules.rules import GameRules


# Verifies that the opening move places an opponent's flat stone and switches the turn.
def test_opening_move_gives_opponent_the_opening_piece():
    game = GameState()
    rules = GameRules()

    rules.opening_move(game, 0, 0)

    piece = game.board.get_top_piece(0, 0)
    assert piece == Piece(PlayerColor.BLACK, PieceType.FLAT)
    assert game.current_player == PlayerColor.BLACK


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


# Verifies that moving a stack drops pieces along the chosen direction according to distribution.
def test_move_stack_drops_pieces_in_distribution():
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
    assert game.board.get_stack(1, 2) == [
        Piece(PlayerColor.WHITE, PieceType.STANDING)
    ]
    assert game.board.get_stack(1, 3) == [
        Piece(PlayerColor.WHITE, PieceType.FLAT)
    ]
    assert game.current_player == PlayerColor.BLACK
    assert game.move_number == 3


# Verifies that picking up more pieces than the carry limit (5 on a 5x5 board) is rejected.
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


# Verifies that placement validation returns False when the player has no remaining stones or capstones.
def test_place_piece_rejects_empty_inventory():
    game = GameState()
    rules = GameRules()
    game.move_number = 2
    game.players[PlayerColor.WHITE].stones_remaining = 0
    game.players[PlayerColor.WHITE].capstones_remaining = 0

    assert not rules.is_valid_move(game, "PLACE", 0, 0, piece_type=PieceType.FLAT)
    assert not rules.is_valid_move(game, "PLACE", 0, 0, piece_type=PieceType.STANDING)
    assert not rules.is_valid_move(game, "PLACE", 0, 0, piece_type=PieceType.CAPSTONE)