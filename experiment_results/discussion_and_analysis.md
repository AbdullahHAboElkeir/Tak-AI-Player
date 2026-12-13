# Discussion & Analysis of Experimental Results (Rubric Summary)

## 1. Plain Minimax vs. Alpha-Beta Pruning (Applied Once for H1 and Once for H2)
- **Exact Score Equivalence:** Across all tested positions and depths (`D = 0, 1, 2, 3`) for both **Heuristic 1** and **Heuristic 2**, Alpha-Beta pruning returned the exact same evaluation score as Plain Minimax (`Exact_Score_Match = True`), confirming zero loss of optimality.
- **Depth 0 & Depth 1 Behavior:** At `D = 0` (static evaluation) and `D = 1` (single ply), `Node_Reduction_Pct = 0%` because Alpha-Beta requires at least two plies (a MAX level and a MIN level) to establish `alpha` and `beta` bounds for cutoffs.
- **When Speed & Node Reduction Become Significant (`D >= 2`):**
  - With **Heuristic 1**, Alpha-Beta reduced explored nodes by an average of **82.4%** (up to **93.6%**).
  - With **Heuristic 2**, Alpha-Beta reduced explored nodes by an average of **84.9%** (up to **96.3%**).
  - The largest gains occur when **search depth increases (`D = 2, 3`)** and **branching factor is wide** (such as *Open Midgame* with 43 legal moves), where static move ordering evaluates strong central placements and stack attacks first, triggering early beta-cutoffs.

## 2. Effect of A* Road Distance & Threat (Heuristic 1 vs. Heuristic 2)
- **Move Selection Divergence:** On fixed benchmark positions (`D = 0..3`), `H1` and `H2` selected different moves in **6 out of 12** cases. `H1` prioritizes extending connected road paths and blocking immediate 1-move road threats (`tak_threat = 400`), whereas `H2` favors local positional features (central control, stack height, and standalone flat counts).
- **Game Efficiency vs. Random Opponent:** Both heuristics achieved a **100% win rate** across depths 1–3, but `H1` finished games faster with an average of **11.6 turns** compared to **15.4 turns** for `H2` because `A*` actively guides stone placement toward completing a two-edge road.
- **Direct Head-to-Head Ablation (`H1` vs. `H2`):** Across **18 paired matches** (depths 1–3 with swapped colors), **Heuristic 1 won 12 games**, **Heuristic 2 won 4 games**, and **2 ended in draws**.

## 3. Strengths & Limitations of Each Approach
- **Heuristic 1 (A* Road Distance + Threat + Board Features):**
  - *Strengths:* Goal-directed road planning, immediate threat detection (`distance == 1`), and faster game completion.
  - *Limitations:* Higher per-node computation cost because `A*` runs twice (vertical and horizontal) at every evaluated leaf node.
- **Heuristic 2 (Positional & Material Features Only):**
  - *Strengths:* Faster per-node evaluation and slightly higher search throughput under tight time limits.
  - *Limitations:* Lacks global connectivity awareness; may accumulate strong stacks or center flats without bridging the final gap to win by road.
