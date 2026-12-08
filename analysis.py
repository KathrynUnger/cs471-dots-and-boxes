# analysis.py
# Extra experiments for the final presentation:
#   1. Search depth tradeoff: strength vs. thinking time (depth 1-5)
#   2. Alpha-beta pruning: positions searched with and without pruning
# Writes depth_results.csv and pruning_results.csv.
# Run:  python analysis.py      (takes about 1-2 minutes)
import csv
import random
import statistics
import time

import minimax
from board import Board, TERRAIN_MAPS
from opponents import random_move, greedy_move

SEED = 471
DEPTHS = [1, 2, 3, 4, 5]
GAMES_PER_DEPTH = 20      # vs each opponent, alternating who starts and maps


def play_game(depth, opponent, map_name, ai_starts):
    board = Board(TERRAIN_MAPS[map_name])
    board.turn = "A" if ai_starts else "P"
    think = []
    while not board.is_over():
        if board.turn == "A":
            t0 = time.perf_counter()
            move = minimax.ai_move(board, depth)
            think.append(time.perf_counter() - t0)
        else:
            move = opponent(board)
        board.make_move(move)
    return board.scores["A"] - board.scores["P"], think


def depth_sweep():
    names = list(TERRAIN_MAPS)
    rows = []
    for depth in DEPTHS:
        for opponent in (random_move, greedy_move):
            diffs, think = [], []
            for i in range(GAMES_PER_DEPTH):
                d, t = play_game(depth, opponent, names[(i // 2) % len(names)], i % 2 == 0)
                diffs.append(d)
                think += t
            row = {
                "depth": depth,
                "opponent": opponent.__name__.replace("_move", ""),
                "games": GAMES_PER_DEPTH,
                "wins": sum(d > 0 for d in diffs),
                "win_rate": round(sum(d > 0 for d in diffs) / GAMES_PER_DEPTH, 3),
                "avg_diff": round(statistics.mean(diffs), 2),
                "avg_ms_per_move": round(1000 * statistics.mean(think), 2),
                "max_ms_per_move": round(1000 * max(think), 2),
            }
            rows.append(row)
            print(row)
    return rows


def pruning_test():
    # Same positions, searched with and without pruning. The chosen VALUE must match;
    # only the amount of work should change.
    rows = []
    board = Board(TERRAIN_MAPS["valley"])
    board.turn = "A"
    for depth in [1, 2, 3, 4]:
        minimax.stats["nodes"] = 0
        v_ab, _ = minimax.minimax(board, depth, float("-inf"), float("inf"), prune=True)
        ab = minimax.stats["nodes"]
        minimax.stats["nodes"] = 0
        v_full, _ = minimax.minimax(board, depth, float("-inf"), float("inf"), prune=False)
        full = minimax.stats["nodes"]
        row = {"depth": depth, "nodes_plain": full, "nodes_alphabeta": ab,
               "percent_saved": round(100 * (1 - ab / full), 1),
               "value_plain": v_full, "value_alphabeta": v_ab}
        rows.append(row)
        print(row)
    return rows


def save(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


if __name__ == "__main__":
    random.seed(SEED)
    save(pruning_test(), "pruning_results.csv")
    save(depth_sweep(), "depth_results.csv")
