from ai_player.heuristic import TakHeuristic, WIN_SCORE
from ai_player.minimax import MinimaxAI
from board_representation.board import (
    Board,
    GameState,
    Piece,
    PieceType,
    PlayerColor,
)
from move_generator.generator import apply_move, get_legal_moves
from move_generator.move import MoveType


# Verifies that A* shortest_road_distance returns 5 on an empty board, 1 when one stone away, and 0 on a road.
def test_astar_shortest_road_distance():
    heuristic = TakHeuristic()
    board = Board(5)

    assert heuristic.shortest_road_distance(board, PlayerColor.WHITE) == 5

    for row in range(4):
        board.place_piece(row, 2, Piece(PlayerColor.WHITE, PieceType.FLAT))
    assert heuristic.shortest_road_distance(board, PlayerColor.WHITE) == 1

    board.place_piece(4, 2, Piece(PlayerColor.WHITE, PieceType.FLAT))
    assert heuristic.shortest_road_distance(board, PlayerColor.WHITE) == 0


# Verifies that A* routes around an impassable opponent capstone blocking the straight line.
def test_astar_respects_opponent_capstone_block():
    heuristic = TakHeuristic()
    board = Board(5)

    for row in range(4):
        board.place_piece(row, 2, Piece(PlayerColor.WHITE, PieceType.FLAT))
    board.place_piece(4, 2, Piece(PlayerColor.BLACK, PieceType.CAPSTONE))

    dist = heuristic.shortest_road_distance(board, PlayerColor.WHITE)
    assert dist == 2


# Verifies that evaluate returns +/-WIN_SCORE on winning states and favors stronger mid-game positions.
def test_heuristic_scores_win_and_stronger_position():
    heuristic = TakHeuristic()

    winning_game = GameState()
    winning_game.move_number = 10
    for col in range(5):
        winning_game.board.place_piece(
            2, col, Piece(PlayerColor.WHITE, PieceType.FLAT)
        )
    assert heuristic.evaluate(winning_game, PlayerColor.WHITE) == WIN_SCORE
    assert heuristic.evaluate(winning_game, PlayerColor.BLACK) == -WIN_SCORE

    mid_game = GameState()
    mid_game.move_number = 6
    mid_game.board.place_piece(2, 1, Piece(PlayerColor.WHITE, PieceType.FLAT))
    mid_game.board.place_piece(2, 2, Piece(PlayerColor.WHITE, PieceType.FLAT))
    mid_game.board.place_piece(2, 3, Piece(PlayerColor.WHITE, PieceType.FLAT))
    mid_game.board.place_piece(0, 0, Piece(PlayerColor.BLACK, PieceType.FLAT))

    assert heuristic.evaluate(mid_game, PlayerColor.WHITE) > 0
    assert heuristic.evaluate(mid_game, PlayerColor.BLACK) < 0


# Verifies that the AI places the opponent's opening stone in a corner cell.
def test_ai_opening_places_opponent_stone_in_corner():
    game = GameState()
    ai = MinimaxAI(max_depth=1, use_alpha_beta=True)

    move = ai.choose_move(game, PlayerColor.WHITE)
    assert move is not None
    assert move.move_type == MoveType.OPENING
    assert (move.row, move.col) in {(0, 0), (0, 4), (4, 0), (4, 4)}


# Verifies that the AI immediately selects a move that completes a winning road.
def test_ai_takes_immediate_winning_road_move():
    game = GameState()
    game.move_number = 10
    game.current_player = PlayerColor.WHITE

    for row in range(4):
        game.board.place_piece(
            row, 1, Piece(PlayerColor.WHITE, PieceType.FLAT)
        )
    game.board.place_piece(0, 4, Piece(PlayerColor.BLACK, PieceType.FLAT))

    ai = MinimaxAI(max_depth=2, use_alpha_beta=True)
    best_move = ai.choose_move(game, PlayerColor.WHITE)

    assert best_move is not None
    assert best_move.move_type == MoveType.PLACE
    assert (best_move.row, best_move.col) == (4, 1)
    assert best_move.piece_type in (PieceType.FLAT, PieceType.CAPSTONE)


# Verifies that the AI blocks an opponent's immediate one-move road threat.
def test_ai_blocks_opponent_immediate_road_win():
    game = GameState()
    game.move_number = 10
    game.current_player = PlayerColor.WHITE

    for row in range(4):
        game.board.place_piece(
            row, 3, Piece(PlayerColor.BLACK, PieceType.FLAT)
        )
    game.board.place_piece(0, 0, Piece(PlayerColor.WHITE, PieceType.FLAT))

    ai = MinimaxAI(max_depth=2, use_alpha_beta=True)
    best_move = ai.choose_move(game, PlayerColor.WHITE)

    assert best_move is not None
    assert best_move.move_type == MoveType.PLACE
    assert (best_move.row, best_move.col) == (4, 3)


# Verifies that Alpha-Beta pruning explores fewer nodes and prunes branches compared to plain Minimax.
def test_alpha_beta_prunes_nodes_compared_to_plain_minimax():
    game = GameState()
    game.move_number = 20
    game.current_player = PlayerColor.WHITE

    for r in range(5):
        for c in range(5):
            if r < 4:
                game.board.place_piece(
                    r, c, Piece(PlayerColor.BLACK, PieceType.STANDING)
                )

    plain_ai = MinimaxAI(max_depth=2, use_alpha_beta=False)
    ab_ai = MinimaxAI(max_depth=2, use_alpha_beta=True)

    plain_move = plain_ai.choose_move(game, PlayerColor.WHITE)
    ab_move = ab_ai.choose_move(game, PlayerColor.WHITE)

    assert plain_move is not None
    assert ab_move is not None
    assert ab_ai.nodes_explored < plain_ai.nodes_explored
    assert ab_ai.pruned_branches > 0


# Verifies that time-limited iterative deepening returns a valid legal move and transitions turns cleanly.
def test_ai_with_time_limit_returns_legal_move():
    game = GameState()
    game.move_number = 6
    game.current_player = PlayerColor.WHITE

    game.board.set_stack(
        2,
        2,
        [
            Piece(PlayerColor.BLACK, PieceType.FLAT),
            Piece(PlayerColor.WHITE, PieceType.FLAT),
        ],
    )
    game.board.place_piece(2, 3, Piece(PlayerColor.BLACK, PieceType.FLAT))

    ai = MinimaxAI(max_depth=3, use_alpha_beta=True, time_limit=1.0)
    move = ai.choose_move(game, PlayerColor.WHITE)

    assert move is not None
    assert move in get_legal_moves(game)
    next_game = apply_move(game, move, clone=True)
    assert next_game.current_player == PlayerColor.BLACK