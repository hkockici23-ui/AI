#!/usr/bin/env python3
"""
Assignment 1 – Simple Custom Search Problem
Domain: Grid with a required pickup (“K”) before reaching the goal (“G”)
Algorithms: BFS (uninformed) and A* (informed, admissible Manhattan heuristic)

How to run:
    python assignment_simple.py
"""

from collections import deque
from heapq import heappush, heappop

# ------------------------------ Problem ------------------------------

GRID = [
    "###########",
    "#S..#....G#",
    "#..##.#...#",
    "#..#..#...#",
    "#..#K.#...#",
    "#.....#...#",
    "###########",
]
# Legend:
#   # = wall
#   . = free cell
#   S = start
#   K = key (must visit at least once)
#   G = goal


def find_cells(grid):
    start = key = goal = None
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "S":
                start = (r, c)
            elif ch == "K":
                key = (r, c)
            elif ch == "G":
                goal = (r, c)
    assert start and key and goal, "Grid must contain S, K, and G"
    return start, key, goal


R, C = len(GRID), len(GRID[0])
S, K, G = find_cells(GRID)


def in_bounds(rc):
    r, c = rc
    return 0 <= r < R and 0 <= c < C


def passable(rc):
    r, c = rc
    return GRID[r][c] != "#"


def neighbors(rc):
    r, c = rc
    for dr, dc, move in ((-1, 0, "U"), (1, 0, "D"), (0, -1, "L"), (0, 1, "R")):
        nr, nc = r + dr, c + dc
        if in_bounds((nr, nc)) and passable((nr, nc)):
            yield (nr, nc), move


# --------------------------- Heuristic (A*) ---------------------------

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def h(state):
    """Admissible & consistent:
       If we don't have the key: dist to K + dist K->G
       If we have the key: dist to G
    """
    (r, c), has_key = state
    pos = (r, c)
    if not has_key:
        return manhattan(pos, K) + manhattan(K, G)
    return manhattan(pos, G)


# ----------------------------- BFS (uninformed) -----------------------------

def bfs():
    """State = ((r,c), has_key) with unit step cost."""
    start_state = (S, False)
    q = deque([start_state])
    parent = {start_state: None}
    action_taken = {start_state: None}
    visited = set([start_state])

    while q:
        state = q.popleft()
        (r, c), has_key = state
        # goal: at G and already visited K
        if (r, c) == G and has_key:
            return reconstruct(parent, action_taken, state), len(parent) - 1  # cost = steps

        for (nr, nc), move in neighbors((r, c)):
            new_has_key = has_key or (nr, nc) == K
            nxt = ((nr, nc), new_has_key)
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = state
                action_taken[nxt] = move
                q.append(nxt)

    return None, None  # no solution


# ----------------------------- A* (informed) ------------------------------

def astar():
    start_state = (S, False)
    g = {start_state: 0}
    parent = {start_state: None}
    action_taken = {start_state: None}

    openpq = []
    heappush(openpq, (h(start_state), start_state))  # (f, state)

    in_open = {start_state}

    while openpq:
        _, state = heappop(openpq)
        in_open.discard(state)
        (r, c), has_key = state

        if (r, c) == G and has_key:
            return reconstruct(parent, action_taken, state), g[state]

        for (nr, nc), move in neighbors((r, c)):
            new_has_key = has_key or (nr, nc) == K
            nxt = ((nr, nc), new_has_key)
            tentative = g[state] + 1  # unit step cost
            if tentative < g.get(nxt, float("inf")):
                g[nxt] = tentative
                parent[nxt] = state
                action_taken[nxt] = move
                f = tentative + h(nxt)
                if nxt not in in_open:
                    heappush(openpq, (f, nxt))
                    in_open.add(nxt)

    return None, None  # no solution


# ----------------------------- Utilities ------------------------------

def reconstruct(parent, action_taken, goal_state):
    path_moves = []
    s = goal_state
    while parent[s] is not None:
        path_moves.append(action_taken[s])
        s = parent[s]
    path_moves.reverse()
    return path_moves


def pretty_print_path(moves):
    if not moves:
        return "(empty)"
    return " ".join(moves)


# -------------------------------- Main --------------------------------

def main():
    print("Grid:")
    for row in GRID:
        print(row)
    print(f"\nS={S}, K={K}, G={G}\n")

    bfs_path, bfs_cost = bfs()
    astar_path, astar_cost = astar()

    print("=== BFS (uninformed) ===")
    if bfs_path is None:
        print("No solution")
    else:
        print(f"Cost (steps): {bfs_cost}")
        print(f"Moves: {pretty_print_path(bfs_path)}")

    print("\n=== A* (informed) ===")
    if astar_path is None:
        print("No solution")
    else:
        print(f"Cost (steps): {astar_cost}")
        print(f"Moves: {pretty_print_path(astar_path)}")

    print("\nNotes:")
    print("- BFS is complete and cost-optimal with unit costs.")
    print("- A* uses an admissible, consistent heuristic (Manhattan to K + K→G if key not yet picked).")
    print("- This minimal custom domain still requires visiting K before G, so it’s not a plain maze.")


if __name__ == "__main__":
    main()
