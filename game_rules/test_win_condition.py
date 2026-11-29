from board_representation.board import (
    Board,
    GameState,
    Piece,
    PieceType,
    PlayerColor,
)
from game_rules.win_condition import WinCondition


# Helper function to place a sequence of identical pieces onto specified board coordinates.
def place_road(
    board: Board,
    cells: list[tuple[int, int]],
    color: PlayerColor = PlayerColor.WHITE,
    piece_type: PieceType = PieceType.FLAT,
) -> None:
    for row, col in cells:
        board.place_piece(row, col, Piece(color, piece_type))


# Verifies detection of a straight vertical road connecting top and bottom edges.
def test_finds_straight_vertical_road():
    board = Board(5)
    place_road(board, [(row, 2) for row in range(5)])

    assert WinCondition().has_road(board, PlayerColor.WHITE)


# Verifies detection of a winding horizontal road connecting left and right edges.
def test_finds_winding_horizontal_road():
    board = Board(5)
    place_road(
        board,
        [(1, 0), (1, 1), (2, 1), (2, 2), (2, 3), (3, 3), (3, 4)],
    )

    assert WinCondition().has_road(board, PlayerColor.WHITE)


# Verifies that connecting adjacent edges (TOP to RIGHT) does NOT count as a valid road.
def test_adjacent_edges_do_not_form_valid_road():
    board = Board(5)
    place_road(
        board,
        [(0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (2, 4)],
    )

    assert not WinCondition().has_road(board, PlayerColor.WHITE)


# Verifies that diagonal connections do NOT count as a valid road.
def test_diagonal_path_is_not_a_valid_road():
    board = Board(5)
    place_road(board, [(i, i) for i in range(5)])

    assert not WinCondition().has_road(board, PlayerColor.WHITE)


# Verifies that a standing stone (wall) breaks an otherwise continuous road.
def test_standing_stone_blocks_road():
    board = Board(5)
    place_road(board, [(row, 2) for row in (0, 2, 3, 4)])
    place_road(board, [(1, 2)], piece_type=PieceType.STANDING)

    assert not WinCondition().has_road(board, PlayerColor.WHITE)


# Verifies that capstones contribute to forming a road.
def test_capstone_is_a_road_piece():
    board = Board(5)
    place_road(
        board,
        [(row, 2) for row in range(5)],
        piece_type=PieceType.CAPSTONE,
    )

    assert WinCondition().has_road(board, PlayerColor.WHITE)


# Verifies that a road built by the opponent does not count for the current player.
def test_other_color_road_does_not_count():
    board = Board(5)
    place_road(
        board,
        [(row, 2) for row in range(5)],
        color=PlayerColor.BLACK,
    )

    assert not WinCondition().has_road(board, PlayerColor.WHITE)


# Verifies that a simultaneous double road awards the win to the player who made the move.
def test_double_road_awards_win_to_active_mover():
    game = GameState(board=Board(5))
    # White has a vertical road on col 0; Black has a vertical road on col 4.
    place_road(game.board, [(r, 0) for r in range(5)], color=PlayerColor.WHITE)
    place_road(game.board, [(r, 4) for r in range(5)], color=PlayerColor.BLACK)

    # Simulate that Black just moved (so current_player switched to WHITE, move_number > 0).
    game.current_player = PlayerColor.WHITE
    game.move_number = 10

    wc = WinCondition()
    assert wc.check_win_condition(game) == PlayerColor.BLACK
    assert wc.get_terminal_reason(game) == "double_road"


# Verifies that flat count counts visible TOP flat stones on stacks of any height, ignoring buried stones, walls, and capstones.
def test_flat_stone_count_counts_visible_top_flats_on_stacks():
    board = Board(5)
    # Two single white flats -> +2 White
    board.place_piece(0, 0, Piece(PlayerColor.WHITE, PieceType.FLAT))
    board.place_piece(0, 1, Piece(PlayerColor.WHITE, PieceType.FLAT))
    # One single black flat -> +1 Black
    board.place_piece(1, 0, Piece(PlayerColor.BLACK, PieceType.FLAT))
    # Stack topped by white flat -> +1 White (buried black flat does not count)
    board.set_stack(
        1,
        1,
        [
            Piece(PlayerColor.BLACK, PieceType.FLAT),
            Piece(PlayerColor.WHITE, PieceType.FLAT),
        ],
    )
    # Stack topped by black flat -> +1 Black (buried white flat does not count)
    board.set_stack(
        1,
        2,
        [
            Piece(PlayerColor.WHITE, PieceType.FLAT),
            Piece(PlayerColor.BLACK, PieceType.FLAT),
        ],
    )
    # Standing stone and capstone do not count toward flat score
    board.place_piece(2, 0, Piece(PlayerColor.WHITE, PieceType.STANDING))
    board.place_piece(2, 1, Piece(PlayerColor.BLACK, PieceType.CAPSTONE))

    wc = WinCondition()
    assert wc.count_flat_stones(board, PlayerColor.WHITE) == 3
    assert wc.count_flat_stones(board, PlayerColor.BLACK) == 2
    assert wc.flat_stone_win(board) == PlayerColor.WHITE


# Verifies that equal visible flat counts return None and report a draw when the board is full.
def test_flat_stone_win_returns_none_on_tie_and_reports_draw():
    game = GameState(board=Board(5))
    # Fill board with standing stones so no roads exist, then place 2 flats each.
    for row in range(5):
        for col in range(5):
            game.board.set_stack(
                row, col, [Piece(PlayerColor.WHITE, PieceType.STANDING)]
            )
    game.board.set_stack(0, 0, [Piece(PlayerColor.WHITE, PieceType.FLAT)])
    game.board.set_stack(0, 1, [Piece(PlayerColor.WHITE, PieceType.FLAT)])
    game.board.set_stack(1, 0, [Piece(PlayerColor.BLACK, PieceType.FLAT)])
    game.board.set_stack(1, 1, [Piece(PlayerColor.BLACK, PieceType.FLAT)])

    wc = WinCondition()
    assert wc.is_game_over(game)
    assert wc.check_win_condition(game) is None
    assert wc.get_terminal_reason(game) == "draw"


# Verifies that a road win takes precedence over flat score even on a full board.
def test_road_takes_precedence_over_flat_score_on_full_board():
    game = GameState(board=Board(5))
    board = game.board

    for row in range(board.size):
        for col in range(board.size):
            board.set_stack(
                row,
                col,
                [Piece(PlayerColor.WHITE, PieceType.STANDING)],
            )

    board.set_stack(2, 1, [Piece(PlayerColor.WHITE, PieceType.FLAT)])
    board.set_stack(2, 3, [Piece(PlayerColor.WHITE, PieceType.FLAT)])
    for row in range(board.size):
        board.set_stack(row, 4, [Piece(PlayerColor.BLACK, PieceType.FLAT)])

    wc = WinCondition()
    assert wc.check_win_condition(game) == PlayerColor.BLACK
    assert wc.get_terminal_reason(game) == "road_win"


# Verifies that exhausting all pieces ends the game and decides the winner by flat count (not automatically the exhausted player).
def test_exhausted_pieces_ends_game_by_flat_count():
    game = GameState()
    white = game.players[PlayerColor.WHITE]
    white.stones_remaining = 0
    white.capstones_remaining = 0
    white.opening_stone_remaining = 0

    # Black has more visible flats than White when White runs out of pieces.
    game.board.place_piece(0, 0, Piece(PlayerColor.WHITE, PieceType.FLAT))
    game.board.place_piece(1, 0, Piece(PlayerColor.BLACK, PieceType.FLAT))
    game.board.place_piece(1, 1, Piece(PlayerColor.BLACK, PieceType.FLAT))

    wc = WinCondition()
    assert wc.is_game_over(game)
    assert wc.check_win_condition(game) == PlayerColor.BLACK
    assert wc.get_terminal_reason(game) == "flat_win_no_pieces"


# Verifies that piece exhaustion is False while any stone or capstone remains in reserve.
def test_exhausted_pieces_is_false_while_inventory_remains():
    game = GameState()
    white = game.players[PlayerColor.WHITE]
    white.stones_remaining = 0
    white.opening_stone_remaining = 0
    # Capstone is still 1

    wc = WinCondition()
    assert not wc.has_exhausted_pieces(game, PlayerColor.WHITE)
    assert not wc.is_game_over(game)