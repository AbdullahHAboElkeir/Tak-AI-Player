import random
import sys

from ai_player.heuristic import TakHeuristic
from ai_player.minimax import MinimaxAI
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


def verify_board_and_state() -> None:
    game = GameState()
    assert game.board.size == 5
    assert game.current_player == PlayerColor.WHITE
    assert game.move_number == 0

    white = game.players[PlayerColor.WHITE]
    assert white.stones_remaining == 20
    assert white.opening_stone_remaining == 1
    assert white.capstones_remaining == 1

    assert game.board.place_piece(0, 0, Piece(PlayerColor.WHITE, PieceType.FLAT))
    game.board.set_stack(
        0,
        0,
        [
            Piece(PlayerColor.WHITE, PieceType.FLAT),
            Piece(PlayerColor.BLACK, PieceType.FLAT),
        ],
    )
    assert game.board.get_stack_height(0, 0) == 2
    assert game.board.get_top_piece(0, 0) == Piece(
        PlayerColor.BLACK, PieceType.FLAT
    )

    cloned = game.clone()
    cloned.board.remove_top_piece(0, 0)
    cloned.players[PlayerColor.WHITE].use_stone()
    cloned.switch_turn()

    assert game.board.get_stack_height(0, 0) == 2
    assert game.players[PlayerColor.WHITE].stones_remaining == 20
    assert game.current_player == PlayerColor.WHITE
    assert cloned.current_player == PlayerColor.BLACK

    print("[PASS] Stage 1: Board & GameState (Team 1)")


def verify_opening_and_placements() -> None:
    game = GameState()
    generator = MoveGenerator()

    turn_0_moves = generator.get_legal_moves(game)
    assert len(turn_0_moves) == 25
    assert all(m.move_type == MoveType.OPENING for m in turn_0_moves)

    preview = apply_move(game, Move.opening(0, 0), clone=True)
    assert game.move_number == 0
    assert game.board.is_empty(0, 0)
    assert preview.move_number == 1

    apply_move(game, Move.opening(0, 0), clone=False)
    turn_1_moves = generator.get_legal_moves(game)
    assert len(turn_1_moves) == 24
    assert all(m.move_type == MoveType.OPENING for m in turn_1_moves)

    apply_move(game, Move.opening(4, 4), clone=False)
    assert game.move_number == 2
    assert game.current_player == PlayerColor.WHITE

    placements = generator.generate_placement_moves(game)
    assert len(placements) == 69

    apply_move(game, Move.place(2, 2, PieceType.STANDING), clone=False)
    assert game.players[PlayerColor.WHITE].stones_remaining == 19
    assert game.board.get_top_piece(2, 2) == Piece(
        PlayerColor.WHITE, PieceType.STANDING
    )

    apply_move(game, Move.place(2, 3, PieceType.CAPSTONE), clone=False)
    assert game.players[PlayerColor.BLACK].capstones_remaining == 0
    assert game.board.get_top_piece(2, 3) == Piece(
        PlayerColor.BLACK, PieceType.CAPSTONE
    )

    print("[PASS] Stage 2: Opening & Placement Moves (Team 1 + Team 2)")


def verify_stack_moves_and_rules_sync() -> None:
    game = GameState()
    game.move_number = 6
    game.current_player = PlayerColor.WHITE

    game.board.set_stack(
        2,
        2,
        [Piece(PlayerColor.WHITE, PieceType.FLAT) for _ in range(6)],
    )
    game.board.set_stack(
        0,
        1,
        [
            Piece(PlayerColor.WHITE, PieceType.FLAT),
            Piece(PlayerColor.WHITE, PieceType.CAPSTONE),
        ],
    )
    game.board.set_stack(
        0,
        2,
        [Piece(PlayerColor.BLACK, PieceType.STANDING)],
    )
    game.board.set_stack(
        3,
        2,
        [Piece(PlayerColor.BLACK, PieceType.CAPSTONE)],
    )

    rules = GameRules()
    generator = MoveGenerator(rules=rules)

    stack_moves = generator.generate_stack_moves(game)
    assert len(stack_moves) > 0
    assert max(m.count for m in stack_moves) == 5

    flatten_move = Move.stack_move(0, 1, "RIGHT", 2, (1, 1))
    assert flatten_move in stack_moves
    after_flatten = apply_move(game, flatten_move, clone=True)
    assert after_flatten.board.get_stack(0, 2) == [
        Piece(PlayerColor.BLACK, PieceType.FLAT),
        Piece(PlayerColor.WHITE, PieceType.CAPSTONE),
    ]
    assert after_flatten.board.get_stack(0, 3) == [
        Piece(PlayerColor.WHITE, PieceType.FLAT)
    ]

    all_moves = generator.get_legal_moves(game)
    assert len(all_moves) == len(set(all_moves))

    for move in all_moves:
        if move.move_type == MoveType.PLACE:
            assert rules.is_valid_move(
                game, "PLACE", move.row, move.col, piece_type=move.piece_type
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

        next_state = apply_move(game, move, clone=True)
        assert next_state.current_player == PlayerColor.BLACK
        assert next_state.move_number == 7

    print(
        f"[PASS] Stage 3: Stack Moves & Rules Sync ({len(all_moves)} legal moves verified)"
    )


def verify_win_conditions_and_game_end() -> None:
    wc = WinCondition()

    road_game = GameState()
    road_game.move_number = 10
    for row in range(5):
        road_game.board.place_piece(
            row, 0, Piece(PlayerColor.WHITE, PieceType.FLAT)
        )
    assert wc.check_win_condition(road_game) == PlayerColor.WHITE
    assert get_legal_moves(road_game) == []

    exhaust_game = GameState()
    exhaust_game.move_number = 40
    exhaust_game.players[PlayerColor.BLACK].stones_remaining = 0
    exhaust_game.players[PlayerColor.BLACK].capstones_remaining = 0
    assert wc.check_win_condition(exhaust_game) == PlayerColor.BLACK
    assert get_legal_moves(exhaust_game) == []

    draw_game = GameState()
    draw_game.move_number = 25
    for row in range(5):
        for col in range(5):
            draw_game.board.set_stack(
                row, col, [Piece(PlayerColor.WHITE, PieceType.STANDING)]
            )
    draw_game.board.set_stack(0, 0, [Piece(PlayerColor.WHITE, PieceType.FLAT)])
    draw_game.board.set_stack(0, 1, [Piece(PlayerColor.BLACK, PieceType.FLAT)])

    assert wc.is_board_full(draw_game.board)
    assert wc.check_win_condition(draw_game) is None
    assert get_legal_moves(draw_game) == []

    print("[PASS] Stage 4: Win Conditions & Terminal States (Team 1 + Team 2)")


def describe_game_result(game: GameState, win_condition: WinCondition) -> str:
    winner = win_condition.check_win_condition(game)
    if winner is not None:
        if win_condition.has_road(game.board, winner):
            return f"{winner.value.upper()} won by ROAD"
        if win_condition.all_stones_win(game, winner):
            return f"{winner.value.upper()} won by ALL STONES"
        return f"{winner.value.upper()} won by FLAT SCORE"

    if win_condition.is_board_full(game.board):
        return "DRAW (board full, tied flat score)"

    return "STOPPED (max turn limit reached)"


def run_simulated_random_games(
    num_games: int = 3,
    seed: int = 42,
    max_turns: int = 120,
) -> None:
    rng = random.Random(seed)
    generator = MoveGenerator()
    wc = WinCondition()
    last_game = GameState()

    print(f"\nRunning {num_games} end-to-end simulated games...")
    for game_index in range(1, num_games + 1):
        game = GameState()

        for _ in range(max_turns):
            moves = generator.get_legal_moves(game)
            if not moves:
                break

            assert len(moves) == len(set(moves))
            chosen_move = rng.choice(moves)
            generator.apply_move(game, chosen_move, clone=False)

        result_text = describe_game_result(game, wc)
        print(
            f"  Game {game_index}: finished in {game.move_number} turns -> {result_text}"
        )
        last_game = game

    print("\nFinal Board of Last Simulated Game:")
    last_game.board.display()
    print("[PASS] Stage 5: End-to-End Simulated Games (Team 1 + Team 2)")


def verify_ai_player() -> None:
    heuristic = TakHeuristic()
    tactical_game = GameState()
    tactical_game.move_number = 10
    tactical_game.current_player = PlayerColor.WHITE

    for row in range(4):
        tactical_game.board.place_piece(
            row, 2, Piece(PlayerColor.BLACK, PieceType.FLAT)
        )
    tactical_game.board.place_piece(
        0, 0, Piece(PlayerColor.WHITE, PieceType.FLAT)
    )

    assert heuristic.shortest_road_distance(
        tactical_game.board, PlayerColor.BLACK
    ) == 1

    ai = MinimaxAI(max_depth=2, use_alpha_beta=True)
    block_move = ai.choose_move(tactical_game, PlayerColor.WHITE)
    assert block_move is not None
    assert (block_move.row, block_move.col) == (4, 2)

    bench_game = GameState()
    bench_game.move_number = 18
    bench_game.current_player = PlayerColor.WHITE
    for r in range(5):
        for c in range(5):
            if r < 3 or (r == 3 and c < 3):
                bench_game.board.place_piece(
                    r, c, Piece(PlayerColor.BLACK, PieceType.STANDING)
                )
    bench_game.board.place_piece(
        4, 0, Piece(PlayerColor.WHITE, PieceType.FLAT)
    )

    plain_ai = MinimaxAI(max_depth=2, use_alpha_beta=False)
    ab_ai = MinimaxAI(max_depth=2, use_alpha_beta=True)

    plain_ai.choose_move(bench_game, PlayerColor.WHITE)
    ab_ai.choose_move(bench_game, PlayerColor.WHITE)

    plain_stats = plain_ai.get_stats()
    ab_stats = ab_ai.get_stats()
    assert ab_ai.nodes_explored < plain_ai.nodes_explored

    print("\nMinimax vs Alpha-Beta Pruning Benchmark (Depth 2):")
    print(
        f"  Plain Minimax : nodes={plain_stats['nodes_explored']}, "
        f"time={plain_stats['search_time_sec']}s"
    )
    print(
        f"  Alpha-Beta    : nodes={ab_stats['nodes_explored']}, "
        f"pruned={ab_stats['pruned_branches']}, "
        f"time={ab_stats['search_time_sec']}s"
    )
    print("[PASS] Stage 6: Intelligent AI Player (Team 3)")


def play_human_vs_ai(depth: int = 2, time_limit: float = 3.0) -> None:
    game = GameState()
    generator = MoveGenerator()
    wc = WinCondition()
    ai = MinimaxAI(max_depth=depth, use_alpha_beta=True, time_limit=time_limit)

    print("\nStarting Human (WHITE) vs AI (BLACK)")
    while not generator.is_game_over(game):
        game.board.display()
        print(
            f"Turn {game.move_number} | Current Player: {game.current_player.value.upper()}"
        )
        legal_moves = generator.get_legal_moves(game)
        if not legal_moves:
            break

        if game.current_player == PlayerColor.WHITE:
            for idx, move in enumerate(legal_moves):
                print(f"  [{idx}] {move}")
            while True:
                raw = input("Choose move index (or 'q' to quit): ").strip()
                if raw.lower() == "q":
                    return
                if raw.isdigit() and 0 <= int(raw) < len(legal_moves):
                    chosen = legal_moves[int(raw)]
                    break
                print("Invalid choice, try again.")
            generator.apply_move(game, chosen, clone=False)
        else:
            print("AI is thinking...")
            ai_move = ai.choose_move(game, PlayerColor.BLACK)
            if ai_move is None:
                break
            stats = ai.get_stats()
            print(f"AI played: {ai_move}")
            print(f"AI stats : {stats}")
            generator.apply_move(game, ai_move, clone=False)

    game.board.display()
    print("Game Over ->", describe_game_result(game, wc))


def main() -> None:
    if "--play" in sys.argv:
        play_human_vs_ai()
        return

    print("=" * 60)
    print("TAK AI PLAYER - FULL TEAM 1, 2 & 3 INTEGRATION CHECK")
    print("=" * 60)

    verify_board_and_state()
    verify_opening_and_placements()
    verify_stack_moves_and_rules_sync()
    verify_win_conditions_and_game_end()
    run_simulated_random_games(num_games=3, seed=42)
    verify_ai_player()

    print("\n" + "=" * 60)
    print("ALL TEAM 1, TEAM 2 & TEAM 3 CHECKS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
