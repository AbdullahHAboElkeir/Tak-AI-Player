import csv
import os
import random
from dataclasses import dataclass

from ai_player.heuristic import TakHeuristic
from ai_player.minimax import MinimaxAI
from board_representation.board import (
    GameState,
    Piece,
    PieceType,
    PlayerColor,
)
from game_rules.win_condition import WinCondition
from move_generator.generator import MoveGenerator
from move_generator.move import Move

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

OUTPUT_DIR = "experiment_results"


# Holds one row of Plain Minimax vs Alpha-Beta Pruning benchmark metrics.
@dataclass
class PruningResult:
    position_name: str
    depth: int
    legal_moves: int
    plain_nodes: int
    ab_nodes: int
    pruned_branches: int
    node_reduction_pct: float
    plain_time_sec: float
    ab_time_sec: float
    speedup: float
    score_match: bool


# Ensures the output directory exists before saving CSV tables and PNG charts.
def ensure_output_dir() -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


# Classifies how a finished game ended ("road", "all_stones", "flat", "draw", or "stopped").
def classify_win_reason(game: GameState, wc: WinCondition) -> str:
    winner = wc.check_win_condition(game)
    if winner is not None:
        if wc.has_road(game.board, winner):
            return "road"
        if wc.all_stones_win(game, winner):
            return "all_stones"
        return "flat"
    if wc.is_board_full(game.board):
        return "draw"
    return "stopped"


# Builds Position A: an open midgame board with ~14 empty cells for Depth 1 and 2 benchmarks.
def build_midgame_position() -> GameState:
    game = GameState()
    game.move_number = 12
    game.current_player = PlayerColor.WHITE
    game.players[PlayerColor.WHITE].stones_remaining = 12
    game.players[PlayerColor.BLACK].stones_remaining = 12
    game.players[PlayerColor.WHITE].capstones_remaining = 0
    game.players[PlayerColor.BLACK].capstones_remaining = 0

    placements = [
        (0, 0, PlayerColor.BLACK, PieceType.FLAT),
        (0, 4, PlayerColor.WHITE, PieceType.FLAT),
        (1, 1, PlayerColor.WHITE, PieceType.FLAT),
        (1, 2, PlayerColor.BLACK, PieceType.STANDING),
        (2, 1, PlayerColor.WHITE, PieceType.FLAT),
        (2, 2, PlayerColor.WHITE, PieceType.CAPSTONE),
        (2, 3, PlayerColor.BLACK, PieceType.FLAT),
        (3, 2, PlayerColor.BLACK, PieceType.FLAT),
        (3, 3, PlayerColor.BLACK, PieceType.CAPSTONE),
        (4, 1, PlayerColor.WHITE, PieceType.STANDING),
        (4, 4, PlayerColor.BLACK, PieceType.FLAT),
    ]
    for r, c, color, ptype in placements:
        game.board.place_piece(r, c, Piece(color, ptype))
    return game


# Builds Position B: a constrained midgame board with 7 empty cells for Depth 1 and 2 benchmarks.
def build_constrained_position() -> GameState:
    game = GameState()
    game.move_number = 18
    game.current_player = PlayerColor.WHITE
    game.players[PlayerColor.WHITE].stones_remaining = 8
    game.players[PlayerColor.BLACK].stones_remaining = 8
    game.players[PlayerColor.WHITE].capstones_remaining = 0
    game.players[PlayerColor.BLACK].capstones_remaining = 0

    for r in range(5):
        for c in range(5):
            if r < 3 or (r == 3 and c < 3):
                game.board.place_piece(
                    r, c, Piece(PlayerColor.BLACK, PieceType.STANDING)
                )
    game.board.place_piece(4, 0, Piece(PlayerColor.WHITE, PieceType.FLAT))
    game.board.place_piece(4, 1, Piece(PlayerColor.WHITE, PieceType.FLAT))
    return game


# Builds Position C: a tight tactical endgame board suited for Depth 1, 2, and 3 benchmarks.
def build_endgame_position() -> GameState:
    game = GameState()
    game.move_number = 22
    game.current_player = PlayerColor.WHITE
    game.players[PlayerColor.WHITE].stones_remaining = 5
    game.players[PlayerColor.BLACK].stones_remaining = 5
    game.players[PlayerColor.WHITE].capstones_remaining = 0
    game.players[PlayerColor.BLACK].capstones_remaining = 0

    for r in range(3):
        for c in range(5):
            color = PlayerColor.BLACK if (r + c) % 2 == 0 else PlayerColor.WHITE
            game.board.place_piece(r, c, Piece(color, PieceType.STANDING))

    for c in range(3):
        game.board.place_piece(3, c, Piece(PlayerColor.BLACK, PieceType.STANDING))
        game.board.place_piece(4, c, Piece(PlayerColor.WHITE, PieceType.FLAT))

    return game


# Experiment 1: compares Plain Minimax against Alpha-Beta Pruning across positions and depths.
def run_experiment_1_pruning() -> list[PruningResult]:
    print("\n" + "=" * 72)
    print("EXPERIMENT 1: Plain Minimax vs. Alpha-Beta Pruning")
    print("=" * 72)

    generator = MoveGenerator()
    test_cases = [
        ("Midgame (Open)", build_midgame_position(), [1, 2]),
        ("Midgame (Constrained)", build_constrained_position(), [1, 2]),
        ("Tactical Endgame", build_endgame_position(), [1, 2, 3]),
    ]

    results: list[PruningResult] = []
    for name, game, depths in test_cases:
        num_moves = len(generator.get_legal_moves(game))
        for depth in depths:
            plain_ai = MinimaxAI(max_depth=depth, use_alpha_beta=False)
            ab_ai = MinimaxAI(max_depth=depth, use_alpha_beta=True)

            plain_ai.choose_move(game, PlayerColor.WHITE)
            ab_ai.choose_move(game, PlayerColor.WHITE)

            reduction = (
                (1.0 - ab_ai.nodes_explored / plain_ai.nodes_explored) * 100.0
                if plain_ai.nodes_explored > 0
                else 0.0
            )
            speedup = (
                plain_ai.last_search_time / ab_ai.last_search_time
                if ab_ai.last_search_time > 0
                else 1.0
            )
            score_match = abs(
                plain_ai.last_best_score - ab_ai.last_best_score
            ) < 1e-6

            row = PruningResult(
                position_name=name,
                depth=depth,
                legal_moves=num_moves,
                plain_nodes=plain_ai.nodes_explored,
                ab_nodes=ab_ai.nodes_explored,
                pruned_branches=ab_ai.pruned_branches,
                node_reduction_pct=round(reduction, 2),
                plain_time_sec=round(plain_ai.last_search_time, 4),
                ab_time_sec=round(ab_ai.last_search_time, 4),
                speedup=round(speedup, 2),
                score_match=score_match,
            )
            results.append(row)
            print(
                f"  {name:<22} | D={depth} | Plain={row.plain_nodes:>5} nodes "
                f"({row.plain_time_sec:.4f}s) | AB={row.ab_nodes:>4} nodes "
                f"({row.ab_time_sec:.4f}s) | Cut={row.node_reduction_pct:>5.1f}% "
                f"| Speedup={row.speedup:.2f}x | Match={row.score_match}"
            )

    csv_path = os.path.join(OUTPUT_DIR, "exp1_minimax_vs_alphabeta.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Position",
                "Depth",
                "Legal_Moves",
                "Plain_Nodes",
                "AlphaBeta_Nodes",
                "Pruned_Branches",
                "Node_Reduction_Pct",
                "Plain_Time_Sec",
                "AlphaBeta_Time_Sec",
                "Speedup_x",
                "Exact_Score_Match",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.position_name,
                    r.depth,
                    r.legal_moves,
                    r.plain_nodes,
                    r.ab_nodes,
                    r.pruned_branches,
                    r.node_reduction_pct,
                    r.plain_time_sec,
                    r.ab_time_sec,
                    r.speedup,
                    r.score_match,
                ]
            )
    print(f"  -> Saved CSV: {csv_path}")
    return results


# Plays a single match between MinimaxAI and a Random opponent and returns match statistics.
def _play_ai_vs_random_game(
    ai: MinimaxAI,
    ai_color: PlayerColor,
    seed: int,
    max_turns: int = 100,
) -> dict[str, object]:
    rng = random.Random(seed)
    game = GameState()
    generator = MoveGenerator()
    wc = WinCondition()

    ai_times: list[float] = []
    ai_nodes: list[int] = []

    for _ in range(max_turns):
        legal_moves = generator.get_legal_moves(game)
        if not legal_moves:
            break

        if game.current_player == ai_color:
            move = ai.choose_move(game, ai_color)
            if move is None:
                break
            ai_times.append(ai.last_search_time)
            ai_nodes.append(ai.nodes_explored)
        else:
            move = rng.choice(legal_moves)

        generator.apply_move(game, move, clone=False)

    winner = wc.check_win_condition(game)
    reason = classify_win_reason(game, wc)
    if winner == ai_color:
        outcome = "WIN"
    elif winner is None:
        outcome = "DRAW"
    else:
        outcome = "LOSS"

    return {
        "outcome": outcome,
        "reason": reason,
        "turns": game.move_number,
        "avg_ai_time": sum(ai_times) / len(ai_times) if ai_times else 0.0,
        "avg_ai_nodes": sum(ai_nodes) / len(ai_nodes) if ai_nodes else 0.0,
    }


# Experiment 2: evaluates AI (Depth 1 and Depth 2) against a Random Agent over balanced colors.
def run_experiment_2_vs_random(games_per_config: int = 10) -> list[dict[str, object]]:
    print("\n" + "=" * 72)
    print(f"EXPERIMENT 2: MinimaxAI vs. Random Agent ({games_per_config} games/config)")
    print("=" * 72)

    configs = [
        ("Alpha-Beta Depth 1", 1, None),
        ("Alpha-Beta Depth 2", 2, 0.4),
    ]

    summaries: list[dict[str, object]] = []
    for label, depth, time_limit in configs:
        ai = MinimaxAI(
            max_depth=depth, use_alpha_beta=True, time_limit=time_limit
        )
        wins = losses = draws = 0
        road_wins = all_stones_wins = flat_wins = 0
        total_turns = 0
        move_times: list[float] = []
        move_nodes: list[float] = []

        for i in range(games_per_config):
            ai_color = PlayerColor.WHITE if i % 2 == 0 else PlayerColor.BLACK
            res = _play_ai_vs_random_game(ai, ai_color, seed=100 + i)
            total_turns += int(res["turns"])
            move_times.append(float(res["avg_ai_time"]))
            move_nodes.append(float(res["avg_ai_nodes"]))

            if res["outcome"] == "WIN":
                wins += 1
                if res["reason"] == "road":
                    road_wins += 1
                elif res["reason"] == "all_stones":
                    all_stones_wins += 1
                elif res["reason"] == "flat":
                    flat_wins += 1
            elif res["outcome"] == "LOSS":
                losses += 1
            else:
                draws += 1

        summary = {
            "Agent": label,
            "Games": games_per_config,
            "Wins": wins,
            "Losses": losses,
            "Draws": draws,
            "Win_Rate_Pct": round((wins / games_per_config) * 100.0, 1),
            "Road_Wins": road_wins,
            "All_Stones_Wins": all_stones_wins,
            "Flat_Wins": flat_wins,
            "Avg_Turns": round(total_turns / games_per_config, 1),
            "Avg_Move_Time_Sec": round(sum(move_times) / len(move_times), 4),
            "Avg_Nodes_Per_Move": round(sum(move_nodes) / len(move_nodes), 1),
        }
        summaries.append(summary)
        print(
            f"  {label:<20} | W-L-D: {wins}-{losses}-{draws} "
            f"({summary['Win_Rate_Pct']}%) | Road={road_wins}, "
            f"AllStones={all_stones_wins}, Flat={flat_wins} | "
            f"AvgTurns={summary['Avg_Turns']} | AvgTime={summary['Avg_Move_Time_Sec']}s"
        )

    csv_path = os.path.join(OUTPUT_DIR, "exp2_ai_vs_random.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"  -> Saved CSV: {csv_path}")
    return summaries


# Plays a paired head-to-head match between two MinimaxAI agents from a fixed opening.
def _play_head_to_head(
    white_ai: MinimaxAI,
    black_ai: MinimaxAI,
    opening_cells: tuple[tuple[int, int], tuple[int, int]],
    max_turns: int = 70,
) -> tuple[str, int, str]:
    game = GameState()
    generator = MoveGenerator()
    wc = WinCondition()

    # Apply the two opening moves to guarantee distinct, fair paired games.
    generator.apply_move(game, Move.opening(*opening_cells[0]), clone=False)
    generator.apply_move(game, Move.opening(*opening_cells[1]), clone=False)

    for _ in range(max_turns):
        if generator.is_game_over(game):
            break
        active_ai = (
            white_ai if game.current_player == PlayerColor.WHITE else black_ai
        )
        move = active_ai.choose_move(game, game.current_player)
        if move is None:
            break
        generator.apply_move(game, move, clone=False)

    winner = wc.check_win_condition(game)
    reason = classify_win_reason(game, wc)
    if winner == PlayerColor.WHITE:
        return "WHITE", game.move_number, reason
    if winner == PlayerColor.BLACK:
        return "BLACK", game.move_number, reason
    return "DRAW", game.move_number, reason


# Experiment 3: ablation study comparing Full A* Heuristic against Basic Heuristic (no A* road term).
def run_experiment_3_heuristic_ablation() -> dict[str, object]:
    print("\n" + "=" * 72)
    print("EXPERIMENT 3: Heuristic Ablation (Full A* vs. Basic No-A* Heuristic)")
    print("=" * 72)

    full_heuristic = TakHeuristic()
    basic_heuristic = TakHeuristic(
        weights={"road_distance": 0.0, "tak_threat": 0.0}
    )

    full_ai = MinimaxAI(
        max_depth=2,
        use_alpha_beta=True,
        time_limit=0.35,
        evaluator=full_heuristic,
    )
    basic_ai = MinimaxAI(
        max_depth=2,
        use_alpha_beta=True,
        time_limit=0.35,
        evaluator=basic_heuristic,
    )

    # Three distinct openings played twice (swapping WHITE/BLACK) = 6 paired games.
    openings = [
        ((0, 0), (4, 4)),
        ((0, 4), (4, 0)),
        ((0, 2), (4, 2)),
    ]

    full_wins = basic_wins = draws = 0
    match_logs: list[dict[str, object]] = []

    for idx, opening in enumerate(openings, start=1):
        # Game A: Full A* plays WHITE, Basic plays BLACK.
        winner_a, turns_a, reason_a = _play_head_to_head(
            full_ai, basic_ai, opening
        )
        if winner_a == "WHITE":
            full_wins += 1
            res_a = "Full_AStar"
        elif winner_a == "BLACK":
            basic_wins += 1
            res_a = "Basic_No_AStar"
        else:
            draws += 1
            res_a = "Draw"
        match_logs.append(
            {
                "Opening_ID": idx,
                "White": "Full_AStar",
                "Black": "Basic_No_AStar",
                "Winner": res_a,
                "Turns": turns_a,
                "Reason": reason_a,
            }
        )
        print(
            f"  Opening {idx} (Full=W vs Basic=B): Winner={res_a:<14} "
            f"in {turns_a:>2} turns ({reason_a})"
        )

        # Game B: Basic plays WHITE, Full A* plays BLACK.
        winner_b, turns_b, reason_b = _play_head_to_head(
            basic_ai, full_ai, opening
        )
        if winner_b == "BLACK":
            full_wins += 1
            res_b = "Full_AStar"
        elif winner_b == "WHITE":
            basic_wins += 1
            res_b = "Basic_No_AStar"
        else:
            draws += 1
            res_b = "Draw"
        match_logs.append(
            {
                "Opening_ID": idx,
                "White": "Basic_No_AStar",
                "Black": "Full_AStar",
                "Winner": res_b,
                "Turns": turns_b,
                "Reason": reason_b,
            }
        )
        print(
            f"  Opening {idx} (Basic=W vs Full=B): Winner={res_b:<14} "
            f"in {turns_b:>2} turns ({reason_b})"
        )

    csv_path = os.path.join(OUTPUT_DIR, "exp3_heuristic_ablation.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(match_logs[0].keys()))
        writer.writeheader()
        writer.writerows(match_logs)

    summary = {
        "full_astar_wins": full_wins,
        "basic_no_astar_wins": basic_wins,
        "draws": draws,
        "total_games": len(match_logs),
    }
    print(
        f"  Summary -> Full A* Wins: {full_wins} | "
        f"Basic Wins: {basic_wins} | Draws: {draws}"
    )
    print(f"  -> Saved CSV: {csv_path}")
    return summary


# Generates 300-DPI PNG charts summarizing all three experiments for the project report.
def generate_charts(
    exp1: list[PruningResult],
    exp2: list[dict[str, object]],
    exp3: dict[str, object],
) -> None:
    if not HAS_MATPLOTLIB:
        print("\n[INFO] matplotlib not installed; skipped PNG charts (CSVs saved).")
        return

    # Chart 1: Plain Minimax vs Alpha-Beta (Nodes Explored & Search Time).
    labels = [f"{r.position_name}\n(D={r.depth})" for r in exp1]
    x = list(range(len(labels)))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Experiment 1: Plain Minimax vs. Alpha-Beta Pruning Efficiency",
        fontsize=13,
        fontweight="bold",
    )

    plain_nodes = [r.plain_nodes for r in exp1]
    ab_nodes = [r.ab_nodes for r in exp1]
    ax1.bar(
        [i - width / 2 for i in x],
        plain_nodes,
        width,
        label="Plain Minimax",
        color="#d95f5f",
    )
    ax1.bar(
        [i + width / 2 for i in x],
        ab_nodes,
        width,
        label="Alpha-Beta Pruning",
        color="#2a9d8f",
    )
    for i, r in enumerate(exp1):
        top = max(r.plain_nodes, r.ab_nodes)
        ax1.text(
            i,
            top * 1.03,
            f"-{r.node_reduction_pct:.0f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1d3557",
        )
    ax1.set_title("Nodes Explored (Lower is Better)")
    ax1.set_ylabel("Nodes")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    plain_times = [r.plain_time_sec for r in exp1]
    ab_times = [r.ab_time_sec for r in exp1]
    ax2.bar(
        [i - width / 2 for i in x],
        plain_times,
        width,
        label="Plain Minimax",
        color="#d95f5f",
    )
    ax2.bar(
        [i + width / 2 for i in x],
        ab_times,
        width,
        label="Alpha-Beta Pruning",
        color="#2a9d8f",
    )
    ax2.set_title("Search Time in Seconds (Lower is Better)")
    ax2.set_ylabel("Seconds")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    chart1_path = os.path.join(OUTPUT_DIR, "chart1_minimax_vs_alphabeta.png")
    plt.savefig(chart1_path, dpi=300)
    plt.close(fig)

    # Chart 2: AI vs Random Win Rate & Win Type Breakdown.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle(
        "Experiment 2: MinimaxAI Performance Against Random Agent",
        fontsize=13,
        fontweight="bold",
    )

    agents = [str(s["Agent"]) for s in exp2]
    win_rates = [float(s["Win_Rate_Pct"]) for s in exp2]
    bars = ax1.bar(agents, win_rates, color=["#457b9d", "#1d3557"], width=0.5)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_title("Overall Win Rate vs. Random Agent")
    for bar, rate in zip(bars, win_rates):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 3,
            f"{rate:.1f}%",
            ha="center",
            fontweight="bold",
        )
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    road_vals = [int(s["Road_Wins"]) for s in exp2]
    stone_vals = [int(s["All_Stones_Wins"]) for s in exp2]
    flat_vals = [int(s["Flat_Wins"]) for s in exp2]
    ax2.bar(agents, road_vals, label="Road Win", color="#2a9d8f", width=0.5)
    ax2.bar(
        agents,
        stone_vals,
        bottom=road_vals,
        label="All-Stones Win",
        color="#e9c46a",
        width=0.5,
    )
    bottom_flat = [r + s for r, s in zip(road_vals, stone_vals)]
    ax2.bar(
        agents,
        flat_vals,
        bottom=bottom_flat,
        label="Flat Score Win",
        color="#f4a261",
        width=0.5,
    )
    ax2.set_ylabel("Number of Wins")
    ax2.set_title("Win Condition Breakdown")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    chart2_path = os.path.join(OUTPUT_DIR, "chart2_ai_vs_random.png")
    plt.savefig(chart2_path, dpi=300)
    plt.close(fig)

    # Chart 3: Heuristic Ablation Head-to-Head Results.
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    categories = ["Full A* Heuristic", "Basic Heuristic (No A*)", "Draws"]
    counts = [
        int(exp3["full_astar_wins"]),
        int(exp3["basic_no_astar_wins"]),
        int(exp3["draws"]),
    ]
    colors = ["#2a9d8f", "#e76f51", "#8d99ae"]
    bars = ax.bar(categories, counts, color=colors, width=0.5)
    ax.set_ylim(0, max(counts + [1]) + 1.5)
    ax.set_ylabel("Games")
    ax.set_title(
        f"Experiment 3: Heuristic Ablation ({exp3['total_games']} Paired Matches, Depth 2)",
        fontweight="bold",
    )
    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.15,
            str(val),
            ha="center",
            fontweight="bold",
            fontsize=11,
        )
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    chart3_path = os.path.join(OUTPUT_DIR, "chart3_heuristic_ablation.png")
    plt.savefig(chart3_path, dpi=300)
    plt.close(fig)

    print("\nSaved Report Charts:")
    print(f"  - {chart1_path}")
    print(f"  - {chart2_path}")
    print(f"  - {chart3_path}")


# Runs the full experiment suite and exports CSV datasets and high-resolution charts.
def main() -> None:
    ensure_output_dir()
    print("=" * 72)
    print("TAK AI PLAYER - EXPERIMENTAL EVALUATION & BENCHMARK SUITE")
    print("=" * 72)

    exp1_results = run_experiment_1_pruning()
    exp2_results = run_experiment_2_vs_random(games_per_config=10)
    exp3_results = run_experiment_3_heuristic_ablation()
    generate_charts(exp1_results, exp2_results, exp3_results)

    print("\n" + "=" * 72)
    print(f"ALL EXPERIMENTS COMPLETED! Outputs saved in '{OUTPUT_DIR}/'.")
    print("=" * 72)


if __name__ == "__main__":
    main()