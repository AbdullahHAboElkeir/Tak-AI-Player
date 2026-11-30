import pytest

from board_representation.board import (
    GameState,
    Piece,
    PieceType,
    PlayerColor,
)
from game_rules.rules import GameRules
from game_rules.win_condition import WinCondition
from move_generator.generator import (
    MoveGenerator,
    apply_move,
    get_legal_moves,
)
from move_generator.move import Move, MoveType


# Verifies Move factory methods, tuple distribution conversion, and string formatting.
def test_move_factory_methods_and_str():
    opening = Move.opening(0, 1)
    place = Move.place(2, 3, PieceType.FLAT)
    stack = Move.stack_move(1, 1, "RIGHT", 2, [1, 1])

    assert opening.move_type == MoveType.OPENING
    assert str(opening) == "OPENING at (0, 1)"

    assert place.move_type == MoveType.PLACE
    assert str(place) == "PLACE flat at (2, 3)"

    assert stack.move_type == MoveType.MOVE
    assert stack.distribution == (1, 1)
    assert str(stack) == "MOVE 2 from (1, 1) RIGHT drop (1, 1)"


# Verifies that turns 0 and 1 only generate opening moves and clone safely on apply_move.
def test_opening_moves_first_and_second_turn():
    game = GameState()

    first_turn_moves = get_legal_moves(game)
    assert len(first_turn_moves) == 25
    assert all(m.move_type == MoveType.OPENING for m in first_turn_moves)

    next_game = apply_move(game, Move.opening(0, 0), clone=True)

    # Original game must remain unchanged when clone=True.
    assert game.move_number == 0
    assert game.board.is_empty(0, 0)

    assert next_game.move_number == 1
    assert next_game.current_player == PlayerColor.BLACK
    assert next_game.board.get_top_piece(0, 0) == Piece(
        PlayerColor.BLACK, PieceType.FLAT
    )

    second_turn_moves = get_legal_moves(next_game)
    assert len(second_turn_moves) == 24
    assert all(m.move_type == MoveType.OPENING for m in second_turn_moves)
    assert Move.opening(0, 0) not in second_turn_moves


# Verifies that full inventory generates flat, standing, and capstone placements for every empty cell.
def test_placement_moves_count_with_full_inventory():
    game = GameState()
    game.move_number = 2
    game.board.place_piece(0, 0, Piece(PlayerColor.BLACK, PieceType.FLAT))
    game.board.place_piece(4, 4, Piece(PlayerColor.WHITE, PieceType.FLAT))

    generator = MoveGenerator()
    placement_moves = generator.generate_placement_moves(game)

    # 23 empty cells x 3 piece types (FLAT, STANDING, CAPSTONE) = 69 moves.
    assert len(placement_moves) == 69
    assert all(m.move_type == MoveType.PLACE for m in placement_moves)


# Verifies that placement move generation respects remaining stones and capstones.
def test_placement_moves_respect_remaining_inventory():
    generator = MoveGenerator()

    # Case 1: no capstone remaining -> only FLAT and STANDING (25 x 2 = 50).
    game_no_cap = GameState()
    game_no_cap.move_number = 2
    game_no_cap.players[PlayerColor.WHITE].capstones_remaining = 0
    moves_no_cap = generator.generate_placement_moves(game_no_cap)
    assert len(moves_no_cap) == 50
    assert all(m.piece_type != PieceType.CAPSTONE for m in moves_no_cap)

    # Case 2: no regular stones remaining -> only CAPSTONE (25 x 1 = 25).
    game_only_cap = GameState()
    game_only_cap.move_number = 2
    game_only_cap.players[PlayerColor.WHITE].stones_remaining = 0
    moves_only_cap = generator.generate_placement_moves(game_only_cap)
    assert len(moves_only_cap) == 25
    assert all(m.piece_type == PieceType.CAPSTONE for m in moves_only_cap)

    # Case 3: both stones and capstones exhausted -> no placement or legal moves.
    game_empty_inv = GameState()
    game_empty_inv.move_number = 2
    game_empty_inv.players[PlayerColor.WHITE].stones_remaining = 0
    game_empty_inv.players[PlayerColor.WHITE].capstones_remaining = 0
    assert generator.generate_placement_moves(game_empty_inv) == []
    assert generator.get_legal_moves(game_empty_inv) == []


# Verifies that stack moves are generated only for stacks topped by the current player within board edges.
def test_stack_moves_only_for_current_player_controlled_stacks():
    game = GameState()
    game.move_number = 2
    game.current_player = PlayerColor.WHITE

    # Controlled by BLACK (must be ignored for WHITE).
    game.board.set_stack(
        2,
        2,
        [
            Piece(PlayerColor.WHITE, PieceType.FLAT),
            Piece(PlayerColor.BLACK, PieceType.FLAT),
        ],
    )
    # Controlled by WHITE at top-left corner (only DOWN and RIGHT are in bounds).
    game.board.set_stack(
        0,
        0,
        [
            Piece(PlayerColor.BLACK, PieceType.FLAT),
            Piece(PlayerColor.WHITE, PieceType.FLAT),
        ],
    )

    generator = MoveGenerator()
    stack_moves = generator.generate_stack_moves(game)

    assert len(stack_moves) == 6
    assert all(m.row == 0 and m.col == 0 for m in stack_moves)
    assert {m.direction for m in stack_moves} == {"DOWN", "RIGHT"}


# Verifies that all valid drop distributions are generated for a 3-piece stack along an open line.
def test_stack_move_distributions_for_height_three():
    game = GameState()
    game.move_number = 2
    game.board.set_stack(
        2,
        1,
        [Piece(PlayerColor.WHITE, PieceType.FLAT) for _ in range(3)],
    )

    generator = MoveGenerator()
    stack_moves = generator.generate_stack_moves(game)

    right_three = {
        m.distribution
        for m in stack_moves
        if m.direction == "RIGHT" and m.count == 3
    }
    assert right_three == {(3,), (2, 1), (1, 2), (1, 1, 1)}


# Verifies that stack moves never pick up more pieces than the board carry limit (5 on 5x5).
def test_stack_moves_enforce_carry_limit_five():
    game = GameState()
    game.move_number = 2
    game.board.set_stack(
        2,
        2,
        [Piece(PlayerColor.WHITE, PieceType.FLAT) for _ in range(6)],
    )

    generator = MoveGenerator()
    stack_moves = generator.generate_stack_moves(game)

    assert len(stack_moves) > 0
    assert max(m.count for m in stack_moves) == 5
    assert all(m.count <= 5 for m in stack_moves)


# Verifies that flat pieces cannot move onto standing stones or capstones.
def test_stack_moves_blocked_by_standing_stone_and_capstone():
    game = GameState()
    game.move_number = 2
    game.board.place_piece(2, 2, Piece(PlayerColor.WHITE, PieceType.FLAT))
    game.board.place_piece(2, 3, Piece(PlayerColor.BLACK, PieceType.STANDING))
    game.board.place_piece(2, 1, Piece(PlayerColor.BLACK, PieceType.CAPSTONE))

    generator = MoveGenerator()
    stack_moves = generator.generate_stack_moves(game)

    assert {m.direction for m in stack_moves} == {"UP", "DOWN"}
    assert len(stack_moves) == 2


# Verifies that a capstone stack generates wall-flattening moves matching GameRules drop order.
def test_capstone_flattens_standing_stone_in_stack_moves():
    game = GameState()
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

    generator = MoveGenerator()
    stack_moves = generator.generate_stack_moves(game)

    move_flatten_one = Move.stack_move(2, 1, "RIGHT", 1, (1,))
    move_flatten_split = Move.stack_move(2, 1, "RIGHT", 2, (1, 1))
    illegal_drop_on_cap = Move.stack_move(2, 1, "RIGHT", 2, (2,))

    assert move_flatten_one in stack_moves
    assert move_flatten_split in stack_moves
    assert illegal_drop_on_cap not in stack_moves

    next_game = apply_move(game, move_flatten_split, clone=True)
    assert next_game.board.get_stack(2, 2) == [
        Piece(PlayerColor.BLACK, PieceType.FLAT),
        Piece(PlayerColor.WHITE, PieceType.CAPSTONE),
    ]
    assert next_game.board.get_stack(2, 3) == [
        Piece(PlayerColor.WHITE, PieceType.FLAT)
    ]


# Verifies that no legal moves are returned once a player has completed a road.
def test_no_legal_moves_after_road_win():
    game = GameState()
    game.move_number = 10
    for row in range(5):
        game.board.place_piece(row, 0, Piece(PlayerColor.WHITE, PieceType.FLAT))

    assert get_legal_moves(game) == []


# Verifies that no legal moves are returned when the board is completely full in a draw state.
def test_no_legal_moves_on_full_board_draw():
    game = GameState()
    game.move_number = 25
    for row in range(5):
        for col in range(5):
            game.board.set_stack(
                row, col, [Piece(PlayerColor.WHITE, PieceType.STANDING)]
            )
    game.board.set_stack(0, 0, [Piece(PlayerColor.WHITE, PieceType.FLAT)])
    game.board.set_stack(0, 1, [Piece(PlayerColor.BLACK, PieceType.FLAT)])

    wc = WinCondition()
    assert wc.check_win_condition(game) is None
    assert wc.is_board_full(game.board)
    assert get_legal_moves(game) == []


# Integration test: every generated move on a complex board is unique, rule-valid, and executable safely.
def test_all_generated_moves_are_unique_and_valid_in_game_rules():
    game = GameState()
    game.move_number = 6
    game.current_player = PlayerColor.WHITE

    game.board.set_stack(
        2,
        2,
        [
            Piece(PlayerColor.BLACK, PieceType.FLAT),
            Piece(PlayerColor.WHITE, PieceType.FLAT),
            Piece(PlayerColor.BLACK, PieceType.FLAT),
            Piece(PlayerColor.WHITE, PieceType.FLAT),
        ],
    )
    game.board.set_stack(
        2,
        3,
        [Piece(PlayerColor.BLACK, PieceType.STANDING)],
    )
    game.board.set_stack(
        1,
        2,
        [Piece(PlayerColor.WHITE, PieceType.CAPSTONE)],
    )
    game.board.set_stack(
        3,
        2,
        [Piece(PlayerColor.BLACK, PieceType.FLAT)],
    )

    rules = GameRules()
    moves = get_legal_moves(game)

    assert len(moves) > 0
    assert len(moves) == len(set(moves))

    for move in moves:
        if move.move_type == MoveType.PLACE:
            assert rules.is_valid_move(
                game,
                "PLACE",
                move.row,
                move.col,
                piece_type=move.piece_type,
            )
        elif move.move_type == MoveType.MOVE:
            assert rules.is_valid_move(
                game,
                "MOVE",
                move.row,
                move.col,
                direction=move.direction,
                count=move.count,
                distribution=move.distribution,
            )

        next_game = apply_move(game, move, clone=True)
        assert next_game.current_player == PlayerColor.BLACK
        assert next_game.move_number == 7

    # Original state must stay completely untouched after testing all moves.
    assert game.current_player == PlayerColor.WHITE
    assert game.move_number == 6
    assert game.board.get_stack_height(2, 2) == 4


# Verifies that apply_move mutates the state directly when clone=False and rejects incomplete moves.
def test_apply_move_in_place_and_invalid_move_error():
    game = GameState()
    result = apply_move(game, Move.opening(1, 1), clone=False)

    assert result is game
    assert game.move_number == 1
    assert game.board.get_top_piece(1, 1) == Piece(
        PlayerColor.BLACK, PieceType.FLAT
    )

    game.move_number = 2
    bad_place = Move(move_type=MoveType.PLACE, row=0, col=0, piece_type=None)
    with pytest.raises(ValueError):
        apply_move(game, bad_place, clone=True)