import math
import time
from typing import Optional

from ai_player.heuristic import TakHeuristic, WIN_SCORE
from board_representation.board import (
    GameState,
    PieceType,
    PlayerColor,
)
from game_rules.rules import DIRECTIONS
from game_rules.win_condition import WinCondition
from move_generator.generator import MoveGenerator
from move_generator.move import Move, MoveType


class SearchTimeout(Exception):
    """Raised internally when iterative deepening reaches its time budget."""


class MinimaxAI:
    """
    Adversarial search agent for Tak using Minimax, optional Alpha-Beta pruning,
    static move ordering, and time-bounded iterative deepening.
    Supports any evaluator (such as Heuristic1 or Heuristic2).
    """

    def __init__(
        self,
        max_depth: int = 3,
        use_alpha_beta: bool = True,
        time_limit: Optional[float] = None,
        move_generator: Optional[MoveGenerator] = None,
        win_condition: Optional[WinCondition] = None,
        evaluator: Optional[TakHeuristic] = None,
    ) -> None:
        self.max_depth = max_depth
        self.use_alpha_beta = use_alpha_beta
        self.time_limit = time_limit
        self.win_condition = (
            win_condition if win_condition is not None else WinCondition()
        )
        self.move_generator = (
            move_generator
            if move_generator is not None
            else MoveGenerator(win_condition=self.win_condition)
        )
        self.evaluator = (
            evaluator
            if evaluator is not None
            else TakHeuristic(win_condition=self.win_condition)
        )

        # Search telemetry counters reset on each choose_move call.
        self.nodes_explored: int = 0
        self.pruned_branches: int = 0
        self.last_search_time: float = 0.0
        self.last_depth_completed: int = 0
        self.last_best_score: float = 0.0

    def choose_move(
        self, game: GameState, ai_color: Optional[PlayerColor] = None
    ) -> Optional[Move]:
        """
        Selects the best legal Move for ai_color.
        Uses fixed-depth search when time_limit is None, or iterative deepening
        (depth 1 -> max_depth) when a time_limit is set.
        """
        start_time = time.perf_counter()
        self.nodes_explored = 0
        self.pruned_branches = 0
        self.last_depth_completed = 0
        self.last_best_score = 0.0

        player_color = (
            ai_color if ai_color is not None else game.current_player
        )
        legal_moves = self.move_generator.get_legal_moves(game)
        if not legal_moves:
            self.last_search_time = time.perf_counter() - start_time
            return None
        if len(legal_moves) == 1:
            self.last_search_time = time.perf_counter() - start_time
            self.last_depth_completed = 1
            return legal_moves[0]

        ordered_moves = self._order_moves(game, legal_moves)
        best_move = ordered_moves[0]

        if self.time_limit is None:
            best_move, best_score = self._search_root(
                game, ordered_moves, player_color, self.max_depth, None
            )
            self.last_best_score = best_score
            self.last_depth_completed = self.max_depth
        else:
            deadline = start_time + self.time_limit
            for depth in range(1, self.max_depth + 1):
                try:
                    candidate_move, candidate_score = self._search_root(
                        game, ordered_moves, player_color, depth, deadline
                    )
                    best_move = candidate_move
                    self.last_best_score = candidate_score
                    self.last_depth_completed = depth

                    # Prioritize the best move found so far at the next depth.
                    ordered_moves.remove(best_move)
                    ordered_moves.insert(0, best_move)

                    if candidate_score >= WIN_SCORE:
                        break
                except SearchTimeout:
                    break

        self.last_search_time = time.perf_counter() - start_time
        return best_move

    def get_stats(self) -> dict[str, object]:
        """Returns search performance metrics from the most recent move choice."""
        return {
            "nodes_explored": self.nodes_explored,
            "pruned_branches": self.pruned_branches,
            "search_time_sec": round(self.last_search_time, 4),
            "depth_completed": self.last_depth_completed,
            "best_score": round(self.last_best_score, 2),
            "alpha_beta_enabled": self.use_alpha_beta,
        }

    def _search_root(
        self,
        game: GameState,
        ordered_moves: list[Move],
        ai_color: PlayerColor,
        depth: int,
        deadline: Optional[float],
    ) -> tuple[Move, float]:
        """Evaluates root moves for the maximizing AI player and updates alpha."""
        alpha = -math.inf
        beta = math.inf
        best_score = -math.inf
        best_move = ordered_moves[0]

        for move in ordered_moves:
            self._check_timeout(deadline)
            next_game = self.move_generator.apply_move(game, move, clone=True)
            score = self._minimax(
                next_game,
                depth - 1,
                alpha,
                beta,
                False,
                ai_color,
                deadline,
            )
            if score > best_score:
                best_score = score
                best_move = move
            if self.use_alpha_beta:
                alpha = max(alpha, best_score)

        return best_move, best_score

    def _minimax(
        self,
        game: GameState,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
        ai_color: PlayerColor,
        deadline: Optional[float],
    ) -> float:
        """
        Recursive Minimax search with optional Alpha-Beta pruning.
        Terminal win/loss states prefer faster wins/slower losses via +/- depth.
        """
        self._check_timeout(deadline)
        self.nodes_explored += 1

        winner = self.win_condition.check_win_condition(game)
        if winner is not None:
            if winner == ai_color:
                return WIN_SCORE + depth
            return -WIN_SCORE - depth

        if self.win_condition.is_board_full(game.board):
            return 0.0

        if depth == 0:
            return self.evaluator.evaluate(
                game, ai_color, check_terminal=False
            )

        if game.move_number < 2:
            legal_moves = self.move_generator.generate_opening_moves(game)
        else:
            legal_moves = (
                self.move_generator.generate_placement_moves(game)
                + self.move_generator.generate_stack_moves(game)
            )

        if not legal_moves:
            return self.evaluator.evaluate(
                game, ai_color, check_terminal=False
            )

        ordered_moves = self._order_moves(game, legal_moves)

        if maximizing:
            value = -math.inf
            for idx, move in enumerate(ordered_moves):
                next_game = self.move_generator.apply_move(
                    game, move, clone=True
                )
                score = self._minimax(
                    next_game,
                    depth - 1,
                    alpha,
                    beta,
                    False,
                    ai_color,
                    deadline,
                )
                if score > value:
                    value = score
                if self.use_alpha_beta:
                    alpha = max(alpha, value)
                    if alpha >= beta:
                        self.pruned_branches += len(ordered_moves) - idx - 1
                        break
            return value

        value = math.inf
        for idx, move in enumerate(ordered_moves):
            next_game = self.move_generator.apply_move(game, move, clone=True)
            score = self._minimax(
                next_game,
                depth - 1,
                alpha,
                beta,
                True,
                ai_color,
                deadline,
            )
            if score < value:
                value = score
            if self.use_alpha_beta:
                beta = min(beta, value)
                if beta <= alpha:
                    self.pruned_branches += len(ordered_moves) - idx - 1
                    break
        return value

    def _order_moves(
        self, game: GameState, moves: list[Move]
    ) -> list[Move]:
        """Orders candidate moves descending by priority to improve Alpha-Beta cutoffs."""
        center = (game.board.size - 1) / 2.0
        return sorted(
            moves,
            key=lambda m: self._move_priority(game, m, center),
            reverse=True,
        )

    def _move_priority(
        self, game: GameState, move: Move, center: float
    ) -> float:
        """Scores a move's static ordering priority (corners on opening, center/attacks later)."""
        dist_from_center = abs(move.row - center) + abs(move.col - center)

        if move.move_type == MoveType.OPENING:
            return dist_from_center * 5.0

        if move.move_type == MoveType.PLACE:
            if move.piece_type == PieceType.FLAT:
                return 20.0 - dist_from_center * 2.5
            if move.piece_type == PieceType.CAPSTONE:
                return 22.0 - dist_from_center * 2.5
            return 8.0 - dist_from_center * 1.5

        priority = 24.0
        if move.direction is not None and move.distribution is not None:
            dr, dc = DIRECTIONS[move.direction]
            current_color = game.current_player
            for step in range(1, len(move.distribution) + 1):
                nr = move.row + dr * step
                nc = move.col + dc * step
                top = game.board.get_top_piece(nr, nc)
                if top is not None and top.color != current_color:
                    if top.piece_type == PieceType.STANDING:
                        priority += 25.0
                    else:
                        priority += 15.0
                elif top is None:
                    priority += 4.0

        return priority - dist_from_center

    def _check_timeout(self, deadline: Optional[float]) -> None:
        """Raises SearchTimeout once the current wall-clock deadline is reached."""
        if deadline is not None and time.perf_counter() >= deadline:
            raise SearchTimeout()