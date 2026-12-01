import heapq
from typing import Optional

from board_representation.board import (
    Board,
    GameState,
    PieceType,
    PlayerColor,
)
from game_rules.win_condition import WinCondition

INF = 10**6
WIN_SCORE = 100000.0


# Evaluates Tak game states using A* road distance, board control features, and piece inventory.
class TakHeuristic:
    # Initializes the heuristic with a WinCondition checker and configurable evaluation weights.
    def __init__(
        self,
        win_condition: Optional[WinCondition] = None,
        weights: Optional[dict[str, float]] = None,
    ) -> None:
        self.win_condition = (
            win_condition if win_condition is not None else WinCondition()
        )
        self.weights: dict[str, float] = {
            "road_distance": 130.0,
            "tak_threat": 400.0,
            "standalone_flat": 32.0,
            "road_piece_diff": 20.0,
            "center_control": 14.0,
            "stack_control": 12.0,
            "captive_bonus": 10.0,
            "reserve_bonus": 6.0,
            "capstone_active": 28.0,
            "wall_penalty": 4.0,
            "low_inventory_bonus": 18.0,
        }
        if weights:
            self.weights.update(weights)

    # Computes a heuristic score from ai_color's perspective (higher is better for ai_color).
    def evaluate(
        self,
        game: GameState,
        ai_color: PlayerColor,
        check_terminal: bool = True,
    ) -> float:
        opponent = (
            PlayerColor.BLACK
            if ai_color == PlayerColor.WHITE
            else PlayerColor.WHITE
        )

        if check_terminal:
            winner = self.win_condition.check_win_condition(game)
            if winner == ai_color:
                return WIN_SCORE
            if winner == opponent:
                return -WIN_SCORE
            if self.win_condition.is_board_full(game.board):
                return 0.0

        board = game.board
        my_road_dist = self.shortest_road_distance(board, ai_color)
        opp_road_dist = self.shortest_road_distance(board, opponent)

        if my_road_dist == 0:
            return WIN_SCORE
        if opp_road_dist == 0:
            return -WIN_SCORE

        max_cap = board.size * 4
        capped_my = min(my_road_dist, max_cap)
        capped_opp = min(opp_road_dist, max_cap)

        score = (capped_opp - capped_my) * self.weights["road_distance"]

        if my_road_dist == 1:
            score += self.weights["tak_threat"]
        if opp_road_dist == 1:
            score -= self.weights["tak_threat"]

        score += self._evaluate_board_features(board, ai_color, opponent)
        score += self._evaluate_inventory(game, ai_color, opponent)
        return score

    # Computes the minimum estimated road completion cost for color across vertical and horizontal axes.
    def shortest_road_distance(
        self, board: Board, color: PlayerColor
    ) -> int:
        costs = self._build_cost_grid(board, color)
        vertical = self._astar_connect(costs, board.size, vertical=True)
        horizontal = self._astar_connect(costs, board.size, vertical=False)
        return min(vertical, horizontal)

    # Builds a 2D traversal cost grid where friendly road pieces cost 0 and blockers have higher or infinite cost.
    def _build_cost_grid(
        self, board: Board, color: PlayerColor
    ) -> list[list[int]]:
        size = board.size
        costs = [[1] * size for _ in range(size)]

        for row in range(size):
            for col in range(size):
                stack = board.get_stack(row, col)
                if not stack:
                    costs[row][col] = 1
                    continue

                top = stack[-1]
                if top.color == color:
                    if top.piece_type in (PieceType.FLAT, PieceType.CAPSTONE):
                        costs[row][col] = 0
                    else:
                        costs[row][col] = 2
                else:
                    if top.piece_type == PieceType.FLAT:
                        costs[row][col] = 2
                    elif top.piece_type == PieceType.STANDING:
                        costs[row][col] = 4
                    else:
                        costs[row][col] = INF

        return costs

    # Runs A* search from one board edge to the opposite edge using admissible line-minimum suffix heuristics.
    def _astar_connect(
        self, costs: list[list[int]], size: int, vertical: bool
    ) -> int:
        if vertical:
            line_min = [
                min(costs[r][c] for c in range(size)) for r in range(size)
            ]
        else:
            line_min = [
                min(costs[r][c] for r in range(size)) for c in range(size)
            ]

        suffix_h = [0] * size
        for i in range(size - 2, -1, -1):
            next_val = line_min[i + 1]
            if next_val >= INF or suffix_h[i + 1] >= INF:
                suffix_h[i] = INF
            else:
                suffix_h[i] = suffix_h[i + 1] + next_val

        if suffix_h[0] >= INF:
            return INF

        pq: list[tuple[int, int, int, int]] = []
        best_g: dict[tuple[int, int], int] = {}

        for idx in range(size):
            r, c = (0, idx) if vertical else (idx, 0)
            start_cost = costs[r][c]
            if start_cost >= INF:
                continue
            best_g[(r, c)] = start_cost
            heapq.heappush(pq, (start_cost + suffix_h[0], start_cost, r, c))

        directions = ((-1, 0), (1, 0), (0, -1), (0, 1))

        while pq:
            _, g, r, c = heapq.heappop(pq)
            if g > best_g.get((r, c), INF):
                continue

            if (vertical and r == size - 1) or (
                not vertical and c == size - 1
            ):
                return g

            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if 0 <= nr < size and 0 <= nc < size:
                    step_cost = costs[nr][nc]
                    if step_cost >= INF:
                        continue
                    ng = g + step_cost
                    if ng < best_g.get((nr, nc), INF):
                        best_g[(nr, nc)] = ng
                        h_idx = nr if vertical else nc
                        h_val = suffix_h[h_idx]
                        if h_val < INF:
                            heapq.heappush(pq, (ng + h_val, ng, nr, nc))

        return INF

    # Scores positional features including standalone flats, road pieces, center control, capstones, walls, and stacks.
    def _evaluate_board_features(
        self,
        board: Board,
        ai_color: PlayerColor,
        opponent: PlayerColor,
    ) -> float:
        size = board.size
        center = (size - 1) / 2.0
        max_dist = center * 2.0 if center > 0 else 1.0

        my_standalone = 0
        opp_standalone = 0
        my_road_pieces = 0
        opp_road_pieces = 0
        score = 0.0

        for row in range(size):
            for col in range(size):
                stack = board.get_stack(row, col)
                if not stack:
                    continue

                top = stack[-1]
                sign = 1.0 if top.color == ai_color else -1.0
                dist = abs(row - center) + abs(col - center)
                centrality = max(0.0, 1.0 - (dist / max_dist))

                if top.piece_type == PieceType.FLAT:
                    if top.color == ai_color:
                        my_road_pieces += 1
                        if len(stack) == 1:
                            my_standalone += 1
                    else:
                        opp_road_pieces += 1
                        if len(stack) == 1:
                            opp_standalone += 1
                    score += sign * centrality * self.weights["center_control"]
                elif top.piece_type == PieceType.CAPSTONE:
                    if top.color == ai_color:
                        my_road_pieces += 1
                    else:
                        opp_road_pieces += 1
                    score += sign * self.weights["capstone_active"]
                    score += (
                        sign
                        * centrality
                        * self.weights["center_control"]
                        * 1.5
                    )
                elif top.piece_type == PieceType.STANDING:
                    score -= sign * self.weights["wall_penalty"]

                height = len(stack)
                if height > 1:
                    score += (
                        sign
                        * min(height, size)
                        * self.weights["stack_control"]
                    )
                    for piece in stack[:-1]:
                        if piece.color == top.color:
                            score += sign * self.weights["reserve_bonus"]
                        else:
                            score += sign * self.weights["captive_bonus"]

        score += (my_standalone - opp_standalone) * self.weights[
            "standalone_flat"
        ]
        score += (my_road_pieces - opp_road_pieces) * self.weights[
            "road_piece_diff"
        ]
        return score

    # Awards a bonus when a player is close to exhausting their remaining pieces for an all-stones win.
    def _evaluate_inventory(
        self,
        game: GameState,
        ai_color: PlayerColor,
        opponent: PlayerColor,
    ) -> float:
        my_player = game.players[ai_color]
        opp_player = game.players[opponent]

        my_left = my_player.stones_remaining + my_player.capstones_remaining
        opp_left = opp_player.stones_remaining + opp_player.capstones_remaining

        score = 0.0
        if my_left <= 3:
            score += (4 - my_left) * self.weights["low_inventory_bonus"]
        if opp_left <= 3:
            score -= (4 - opp_left) * self.weights["low_inventory_bonus"]
        return score