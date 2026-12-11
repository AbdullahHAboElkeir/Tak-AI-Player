import csv
import os
import random
from dataclasses import dataclass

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
    from ai_player.heuristic import Heuristic1, Heuristic2, TakHeuristic
except ImportError:
    from ai_player.heuristic import TakHeuristic

    class Heuristic1(TakHeuristic):
        def __init__(self, win_condition=None) -> None:
            super().__init__(win_condition=win_condition)

    class Heuristic2(TakHeuristic):
        def __init__(self, win_condition=None) -> None:
            super().__init__(
                win_condition=win_condition,
                weights={"road_distance": 0.0, "tak_threat": 0.0},
            )

from ai_player.minimax import MinimaxAI

try:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="talk")
    HAS_VIZ = True
except ImportError:
    HAS_VIZ = False

OUTPUT_DIR = "experiment_results"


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


def ensure_output_dir() -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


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


def _benchmark_positions() -> list[tuple[str, GameState, list[int]]]:
    return [
        ("Midgame (Open)", build_midgame_position(), [1, 2]),
        ("Midgame (Constrained)", build_constrained_position(), [1, 2]),
        ("Tactical Endgame", build_endgame_position(), [1, 2, 3]),
    ]


# Experiment 1: Plain Minimax vs. Alpha-Beta Pruning using Heuristic1.
def run_experiment_1_pruning() -> list[PruningResult]:
    print("\n" + "=" * 72)
    print("EXPERIMENT 1: Plain Minimax vs. Alpha-Beta Pruning (Heuristic 1)")
    print("=" * 72)

    generator = MoveGenerator()
    h1 = Heuristic1()
    results: list[PruningResult] = []

    for name, game, depths in _benchmark_positions():
        num_moves = len(generator.get_legal_moves(game))
        for depth in depths:
            plain_ai = MinimaxAI(
                max_depth=depth, use_alpha_beta=False, evaluator=h1
            )
            ab_ai = MinimaxAI(
                max_depth=depth, use_alpha_beta=True, evaluator=h1
            )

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
            score_match = (
                abs(plain_ai.last_best_score - ab_ai.last_best_score) < 1e-6
            )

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


# Experiment 2: Heuristic 1 (A* + Features) vs. Heuristic 2 (Features Only) on fixed positions.
def run_experiment_2_h1_vs_h2_positions() -> list[dict[str, object]]:
    print("\n" + "=" * 72)
    print("EXPERIMENT 2: Heuristic 1 (A* + Features) vs. Heuristic 2 (Features Only)")
    print("=" * 72)

    h1 = Heuristic1()
    h2 = Heuristic2()
    rows: list[dict[str, object]] = []

    for name, game, depths in _benchmark_positions():
        for depth in depths:
            ai_h1 = MinimaxAI(
                max_depth=depth, use_alpha_beta=True, evaluator=h1
            )
            ai_h2 = MinimaxAI(
                max_depth=depth, use_alpha_beta=True, evaluator=h2
            )

            move_h1 = ai_h1.choose_move(game, PlayerColor.WHITE)
            move_h2 = ai_h2.choose_move(game, PlayerColor.WHITE)

            same_move = str(move_h1) == str(move_h2)
            row = {
                "Position": name,
                "Depth": depth,
                "H1_Move": str(move_h1),
                "H2_Move": str(move_h2),
                "Same_Move": same_move,
                "H1_Nodes": ai_h1.nodes_explored,
                "H2_Nodes": ai_h2.nodes_explored,
                "H1_Pruned": ai_h1.pruned_branches,
                "H2_Pruned": ai_h2.pruned_branches,
                "H1_Time_Sec": round(ai_h1.last_search_time, 4),
                "H2_Time_Sec": round(ai_h2.last_search_time, 4),
            }
            rows.append(row)
            print(
                f"  {name:<22} | D={depth} | H1_Nodes={row['H1_Nodes']:>4} "
                f"({row['H1_Time_Sec']:.4f}s) | H2_Nodes={row['H2_Nodes']:>4} "
                f"({row['H2_Time_Sec']:.4f}s) | SameMove={same_move}"
            )

    csv_path = os.path.join(OUTPUT_DIR, "exp2_h1_vs_h2_positions.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  -> Saved CSV: {csv_path}")
    return rows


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


# Experiment 3: Evaluates Heuristic 1 and Heuristic 2 (with Alpha-Beta) against Random Agent.
def run_experiment_3_vs_random(
    games_per_config: int = 10,
) -> list[dict[str, object]]:
    print("\n" + "=" * 72)
    print(
        f"EXPERIMENT 3: H1 vs. H2 with Alpha-Beta vs. Random ({games_per_config} games/config)"
    )
    print("=" * 72)

    configs = [
        ("H1 (A*+Feat) D1", Heuristic1(), 1, None),
        ("H2 (Feat) D1", Heuristic2(), 1, None),
        ("H1 (A*+Feat) D2", Heuristic1(), 2, 0.4),
        ("H2 (Feat) D2", Heuristic2(), 2, 0.4),
    ]

    summaries: list[dict[str, object]] = []
    for label, evaluator, depth, time_limit in configs:
        ai = MinimaxAI(
            max_depth=depth,
            use_alpha_beta=True,
            time_limit=time_limit,
            evaluator=evaluator,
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
            "Heuristic": "Heuristic 1 (A*)" if "H1" in label else "Heuristic 2 (No A*)",
            "Depth": depth,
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
            f"  {label:<18} | W-L-D: {wins}-{losses}-{draws} "
            f"({summary['Win_Rate_Pct']}%) | Road={road_wins}, "
            f"AllStones={all_stones_wins}, Flat={flat_wins} | "
            f"AvgTurns={summary['Avg_Turns']} | AvgTime={summary['Avg_Move_Time_Sec']}s"
        )

    csv_path = os.path.join(OUTPUT_DIR, "exp3_ai_vs_random.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"  -> Saved CSV: {csv_path}")
    return summaries


def _play_head_to_head(
    white_ai: MinimaxAI,
    black_ai: MinimaxAI,
    opening_cells: tuple[tuple[int, int], tuple[int, int]],
    max_turns: int = 70,
) -> tuple[str, int, str]:
    game = GameState()
    generator = MoveGenerator()
    wc = WinCondition()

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


# Experiment 4: Direct Head-to-Head between Heuristic 1 and Heuristic 2.
def run_experiment_4_heuristic_ablation() -> dict[str, object]:
    print("\n" + "=" * 72)
    print("EXPERIMENT 4: Head-to-Head Ablation (Heuristic 1 vs. Heuristic 2)")
    print("=" * 72)

    h1_ai = MinimaxAI(
        max_depth=2,
        use_alpha_beta=True,
        time_limit=0.35,
        evaluator=Heuristic1(),
    )
    h2_ai = MinimaxAI(
        max_depth=2,
        use_alpha_beta=True,
        time_limit=0.35,
        evaluator=Heuristic2(),
    )

    openings = [
        ((0, 0), (4, 4)),
        ((0, 4), (4, 0)),
        ((0, 2), (4, 2)),
    ]

    h1_wins = h2_wins = draws = 0
    match_logs: list[dict[str, object]] = []

    for idx, opening in enumerate(openings, start=1):
        winner_a, turns_a, reason_a = _play_head_to_head(h1_ai, h2_ai, opening)
        if winner_a == "WHITE":
            h1_wins += 1
            res_a = "Heuristic_1"
        elif winner_a == "BLACK":
            h2_wins += 1
            res_a = "Heuristic_2"
        else:
            draws += 1
            res_a = "Draw"
        match_logs.append(
            {
                "Opening_ID": idx,
                "Matchup": f"Op{idx}: H1(W) vs H2(B)",
                "White": "Heuristic_1",
                "Black": "Heuristic_2",
                "Winner": res_a,
                "Turns": turns_a,
                "Reason": reason_a,
            }
        )
        print(
            f"  Opening {idx} (H1=W vs H2=B): Winner={res_a:<12} "
            f"in {turns_a:>2} turns ({reason_a})"
        )

        winner_b, turns_b, reason_b = _play_head_to_head(h2_ai, h1_ai, opening)
        if winner_b == "BLACK":
            h1_wins += 1
            res_b = "Heuristic_1"
        elif winner_b == "WHITE":
            h2_wins += 1
            res_b = "Heuristic_2"
        else:
            draws += 1
            res_b = "Draw"
        match_logs.append(
            {
                "Opening_ID": idx,
                "Matchup": f"Op{idx}: H2(W) vs H1(B)",
                "White": "Heuristic_2",
                "Black": "Heuristic_1",
                "Winner": res_b,
                "Turns": turns_b,
                "Reason": reason_b,
            }
        )
        print(
            f"  Opening {idx} (H2=W vs H1=B): Winner={res_b:<12} "
            f"in {turns_b:>2} turns ({reason_b})"
        )

    csv_path = os.path.join(OUTPUT_DIR, "exp4_h1_vs_h2_head_to_head.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(match_logs[0].keys()))
        writer.writeheader()
        writer.writerows(match_logs)

    summary = {
        "h1_wins": h1_wins,
        "h2_wins": h2_wins,
        "draws": draws,
        "total_games": len(match_logs),
        "matches": match_logs,
    }
    print(
        f"  Summary -> Heuristic 1 Wins: {h1_wins} | "
        f"Heuristic 2 Wins: {h2_wins} | Draws: {draws}"
    )
    print(f"  -> Saved CSV: {csv_path}")
    return summary


def save_report_summary_csv(
    exp1: list[PruningResult],
    exp2: list[dict[str, object]],
    exp3: list[dict[str, object]],
    exp4: dict[str, object],
) -> None:
    avg_reduction = (
        sum(r.node_reduction_pct for r in exp1) / len(exp1) if exp1 else 0.0
    )
    max_reduction = (
        max(r.node_reduction_pct for r in exp1) if exp1 else 0.0
    )
    avg_speedup = sum(r.speedup for r in exp1) / len(exp1) if exp1 else 1.0
    same_move_rate = (
        sum(1 for r in exp2 if bool(r["Same_Move"])) / len(exp2) * 100.0
        if exp2
        else 0.0
    )

    h1_turns = [
        float(r["Avg_Turns"]) for r in exp3 if "H1" in str(r["Agent"])
    ]
    h2_turns = [
        float(r["Avg_Turns"]) for r in exp3 if "H2" in str(r["Agent"])
    ]

    summary_rows = [
        {
            "Metric": "Avg Node Reduction (Alpha-Beta vs Plain Minimax)",
            "Value": f"{avg_reduction:.1f}%",
        },
        {
            "Metric": "Max Node Reduction (Alpha-Beta vs Plain Minimax)",
            "Value": f"{max_reduction:.1f}%",
        },
        {
            "Metric": "Avg Search Speedup (Plain Time / Alpha-Beta Time)",
            "Value": f"{avg_speedup:.2f}x",
        },
        {
            "Metric": "Same Move Agreement Rate (H1 vs H2 on Fixed Positions)",
            "Value": f"{same_move_rate:.1f}%",
        },
        {
            "Metric": "Avg Turns to Finish vs Random (H1 / H2)",
            "Value": (
                f"{sum(h1_turns)/len(h1_turns):.1f} / "
                f"{sum(h2_turns)/len(h2_turns):.1f}"
                if h1_turns and h2_turns
                else "N/A"
            ),
        },
        {
            "Metric": "Head-to-Head Record (H1 Wins - H2 Wins - Draws)",
            "Value": (
                f"{exp4['h1_wins']}-{exp4['h2_wins']}-{exp4['draws']} "
                f"(out of {exp4['total_games']})"
            ),
        },
    ]

    csv_path = os.path.join(OUTPUT_DIR, "report_summary_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Metric", "Value"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"  -> Saved Report Summary CSV: {csv_path}")


def generate_sns_charts(
    exp1: list[PruningResult],
    exp2: list[dict[str, object]],
    exp3: list[dict[str, object]],
    exp4: dict[str, object],
) -> None:
    if not HAS_VIZ:
        print(
            "\n[INFO] seaborn/pandas/matplotlib not installed; skipped SNS charts."
        )
        return

    # 1. SNS Chart: Plain Minimax vs Alpha-Beta (Nodes & Time).
    df1 = pd.DataFrame(
        [
            {
                "Case": f"{r.position_name}\n(D={r.depth})",
                "Plain Minimax": r.plain_nodes,
                "Alpha-Beta": r.ab_nodes,
                "Plain Time (s)": r.plain_time_sec,
                "AB Time (s)": r.ab_time_sec,
                "Reduction": f"-{r.node_reduction_pct:.0f}%",
            }
            for r in exp1
        ]
    )
    nodes_long = df1.melt(
        id_vars=["Case", "Reduction"],
        value_vars=["Plain Minimax", "Alpha-Beta"],
        var_name="Algorithm",
        value_name="Nodes Explored",
    )
    times_long = df1.melt(
        id_vars=["Case"],
        value_vars=["Plain Time (s)", "AB Time (s)"],
        var_name="Algorithm",
        value_name="Search Time (s)",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))
    fig.suptitle(
        "Experiment 1 (Seaborn): Plain Minimax vs. Alpha-Beta Pruning",
        fontsize=14,
        fontweight="bold",
    )

    sns.barplot(
        data=nodes_long,
        x="Case",
        y="Nodes Explored",
        hue="Algorithm",
        palette=["#e76f51", "#2a9d8f"],
        ax=ax1,
    )
    ax1.set_title("Nodes Explored (Lower is Better)")
    ax1.tick_params(axis="x", labelsize=9)
    ax1.legend(title="Search Method")

    sns.barplot(
        data=times_long,
        x="Case",
        y="Search Time (s)",
        hue="Algorithm",
        palette=["#e76f51", "#2a9d8f"],
        ax=ax2,
    )
    ax2.set_title("Execution Time in Seconds (Lower is Better)")
    ax2.tick_params(axis="x", labelsize=9)
    ax2.legend(title="Timing")

    plt.tight_layout()
    c1 = os.path.join(OUTPUT_DIR, "chart1_minimax_vs_alphabeta.png")
    plt.savefig(c1, dpi=300)
    plt.close(fig)

    # 2. SNS Chart: Heuristic 1 vs Heuristic 2 on Fixed Positions.
    df2 = pd.DataFrame(exp2)
    df2["Case"] = df2["Position"] + "\n(D=" + df2["Depth"].astype(str) + ")"
    h_nodes_long = df2.melt(
        id_vars=["Case"],
        value_vars=["H1_Nodes", "H2_Nodes"],
        var_name="Heuristic",
        value_name="Nodes Explored",
    )
    h_time_long = df2.melt(
        id_vars=["Case"],
        value_vars=["H1_Time_Sec", "H2_Time_Sec"],
        var_name="Heuristic",
        value_name="Time (s)",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))
    fig.suptitle(
        "Experiment 2 (Seaborn): Heuristic 1 (A* + Features) vs. Heuristic 2 (Features Only)",
        fontsize=14,
        fontweight="bold",
    )

    sns.barplot(
        data=h_nodes_long,
        x="Case",
        y="Nodes Explored",
        hue="Heuristic",
        palette=["#1d3557", "#457b9d"],
        ax=ax1,
    )
    ax1.set_title("Nodes Explored per Heuristic")
    ax1.tick_params(axis="x", labelsize=9)

    sns.barplot(
        data=h_time_long,
        x="Case",
        y="Time (s)",
        hue="Heuristic",
        palette=["#1d3557", "#457b9d"],
        ax=ax2,
    )
    ax2.set_title("Search Time per Heuristic (s)")
    ax2.tick_params(axis="x", labelsize=9)

    plt.tight_layout()
    c2 = os.path.join(OUTPUT_DIR, "chart2_h1_vs_h2_search.png")
    plt.savefig(c2, dpi=300)
    plt.close(fig)

    # 3. SNS Chart: H1 vs H2 Against Random Agent (Win Rate & Avg Turns).
    df3 = pd.DataFrame(exp3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Experiment 3 (Seaborn): H1 vs. H2 Performance Against Random Agent",
        fontsize=14,
        fontweight="bold",
    )

    sns.barplot(
        data=df3,
        x="Agent",
        y="Win_Rate_Pct",
        hue="Heuristic",
        dodge=False,
        palette=["#2a9d8f", "#f4a261"],
        ax=ax1,
    )
    ax1.set_ylim(0, 115)
    ax1.set_title("Win Rate (%) vs. Random")
    ax1.tick_params(axis="x", labelsize=9)

    sns.barplot(
        data=df3,
        x="Agent",
        y="Avg_Turns",
        hue="Heuristic",
        dodge=False,
        palette=["#2a9d8f", "#f4a261"],
        ax=ax2,
    )
    ax2.set_title("Average Turns per Game (Lower = Faster Finish)")
    ax2.tick_params(axis="x", labelsize=9)

    plt.tight_layout()
    c3 = os.path.join(OUTPUT_DIR, "chart3_ai_vs_random.png")
    plt.savefig(c3, dpi=300)
    plt.close(fig)

    # 4. SNS Chart: Head-to-Head Ablation (Wins & Turns per Match).
    df4 = pd.DataFrame(exp4["matches"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.suptitle(
        "Experiment 4 (Seaborn): Head-to-Head Ablation (Heuristic 1 vs. Heuristic 2)",
        fontsize=14,
        fontweight="bold",
    )

    sns.countplot(
        data=df4,
        x="Winner",
        hue="Winner",
        legend=False,
        palette="Set2",
        ax=ax1,
    )
    ax1.set_title(
        f"Match Wins ({exp4['total_games']} Paired Games, Depth 2)"
    )

    sns.barplot(
        data=df4,
        x="Matchup",
        y="Turns",
        hue="Winner",
        dodge=False,
        palette="Set2",
        ax=ax2,
    )
    ax2.set_title("Turns per Head-to-Head Game")
    ax2.tick_params(axis="x", labelsize=8, rotation=20)

    plt.tight_layout()
    c4 = os.path.join(OUTPUT_DIR, "chart4_heuristic_ablation.png")
    plt.savefig(c4, dpi=300)
    plt.close(fig)

    print("\nSaved Seaborn Report Charts:")
    print(f"  - {c1}")
    print(f"  - {c2}")
    print(f"  - {c3}")
    print(f"  - {c4}")


def main() -> None:
    ensure_output_dir()
    print("=" * 72)
    print("TAK AI PLAYER - FULL ALGORITHMIC BENCHMARK & SEABORN SUITE")
    print("=" * 72)

    exp1_results = run_experiment_1_pruning()
    exp2_results = run_experiment_2_h1_vs_h2_positions()
    exp3_results = run_experiment_3_vs_random(games_per_config=10)
    exp4_results = run_experiment_4_heuristic_ablation()
    save_report_summary_csv(
        exp1_results, exp2_results, exp3_results, exp4_results
    )
    generate_sns_charts(
        exp1_results, exp2_results, exp3_results, exp4_results
    )

    print("\n" + "=" * 72)
    print(f"ALL EXPERIMENTS COMPLETED! Outputs saved in '{OUTPUT_DIR}/'.")
    print("=" * 72)


if __name__ == "__main__":
    main()