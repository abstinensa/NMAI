#!/usr/bin/env python3
"""
NM i AI 2026 - Astar Island solver

Pipeline:
  1. Fetch the active round.
  2. Fetch round details (initial map states for all 5 seeds).
  3. Tile the 40x40 map into 15x15 viewports and POST /simulate for each.
  4. Build an H x W x 6 probability tensor per seed.
  5. POST /submit for all 5 seeds.

Query budget: 9 viewports x 5 seeds = 45 queries (50 max per round).
The 5 spare queries are used to run a second pass on the most uncertain
non-static cells when budget permits.
"""

import os
import sys
import time
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.environ.get("ASTAR_TOKEN")
if not TOKEN:
    sys.exit("ASTAR_TOKEN not set - add it to a .env file")

BASE    = "https://api.ainm.no/astar-island"
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}

NUM_CLASSES   = 6    # 0=Empty 1=Settlement 2=Port 3=Ruin 4=Forest 5=Mountain
VIEWPORT_SIZE = 15
CONFIDENCE    = 0.88 # per-cell confidence for a single simulate observation


# Grid-value -> prediction-class map
# Initial grid uses: 0=Empty 1=Settlement 2=Port 3=Ruin 4=Forest 5=Mountain
#                    10=Ocean 11=Plains
# Prediction classes: 0-5 only (no Ocean / Plains class).
# Ocean is permanent water -> map to 0 (Empty) with certainty.
# Plains can evolve; after simulate we read its actual final class.
CELL_TO_CLASS: dict[int, int] = {
    0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5,
    10: 0,   # Ocean  -> Empty
    11: 0,   # Plains -> Empty (fallback; overwritten by simulate)
}

def cell_to_class(v: int) -> int:
    return CELL_TO_CLASS.get(v, 0)


# API helpers

def _request(method: str, path: str, **kwargs) -> dict | list:
    url = f"{BASE}{path}"
    for attempt in range(5):
        r = requests.request(method, url, headers=HEADERS, timeout=60, **kwargs)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 10)) + 1
            print(f"[rate-limited] waiting {wait}s ...", flush=True)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Still rate-limited after 5 attempts: {path}")

def api_get(path: str) -> dict | list:
    return _request("GET", path)

def api_post(path: str, body: dict) -> dict:
    return _request("POST", path, json=body)


# Core helpers

def get_active_round() -> dict:
    rounds = api_get("/rounds")
    for rd in rounds:
        if rd.get("status") == "active":
            return rd
    raise RuntimeError("No active round found in /rounds")


def tile_viewports(W: int, H: int, size: int = VIEWPORT_SIZE) -> list[tuple[int, int, int, int]]:
    """Return (x, y, w, h) tiles that cover the full W×H map."""
    tiles = []
    y = 0
    while y < H:
        x = 0
        while x < W:
            tiles.append((x, y, min(size, W - x), min(size, H - y)))
            x += size
        y += size
    return tiles


def init_prob(grid: list[list[int]], H: int, W: int) -> np.ndarray:
    """
    Build the initial H×W×6 probability tensor.
    - Ocean (10) and Mountain (5): certainty from initial state.
    - Everything else: uniform prior (overwritten by simulate).
    """
    prob = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES, dtype=np.float64)
    for y in range(H):
        for x in range(W):
            v = grid[y][x]
            if v == 10 or v == 5:   # never change
                prob[y, x]               = 0.0
                prob[y, x, cell_to_class(v)] = 1.0
    return prob


def static_mask(grid: list[list[int]], H: int, W: int) -> np.ndarray:
    """Boolean mask - True where the cell never changes (Ocean / Mountain)."""
    mask = np.zeros((H, W), dtype=bool)
    for y in range(H):
        for x in range(W):
            v = grid[y][x]
            if v == 10 or v == 5:
                mask[y, x] = True
    return mask


def apply_sim(
    prob:    np.ndarray,
    sim:     dict,
    static:  np.ndarray,
    H:       int,
    W:       int,
    weight:  float = 1.0,
) -> np.ndarray:
    """
    Blend one simulate observation into the probability tensor.
    weight allows averaging multiple runs (each run contributes weight=1,
    then we renormalise at the end).

    Non-static cells are updated; static cells are left unchanged.
    """
    vp   = sim["viewport"]
    grid = sim["grid"]

    low = (1.0 - CONFIDENCE) / (NUM_CLASSES - 1)

    for dy in range(vp["h"]):
        for dx in range(vp["w"]):
            gy = vp["y"] + dy
            gx = vp["x"] + dx
            if gy >= H or gx >= W:
                continue
            if static[gy, gx]:
                continue

            c = cell_to_class(grid[dy][dx])

            # Weighted soft update: accumulate into prob (normalised later)
            update          = np.full(NUM_CLASSES, low * weight)
            update[c]       = CONFIDENCE * weight
            prob[gy, gx]   += update

    return prob


def normalise(prob: np.ndarray) -> np.ndarray:
    s = prob.sum(axis=2, keepdims=True)
    return prob / np.where(s > 0, s, 1.0)


# Main

def main() -> None:
    # 1. Active round
    print("Fetching active round ...")
    active    = get_active_round()
    round_id: str = active["id"]
    W: int    = active["map_width"]
    H: int    = active["map_height"]
    print(f"  Round {active.get('round_number')} | id={round_id} | map={W}x{H}")

    # 2. Round details (initial states)
    print("Fetching round details ...")
    details       = api_get(f"/rounds/{round_id}")
    num_seeds: int       = details["seeds_count"]
    initial_states: list = details["initial_states"]
    print(f"  Seeds: {num_seeds}")

    # Tiling plan
    tiles = tile_viewports(W, H)
    first_pass_queries = len(tiles) * num_seeds
    spare = 50 - first_pass_queries
    print(f"  Tiles/seed: {len(tiles)}  |  First pass: {first_pass_queries}/50  |  Spare: {spare}")

    # 3-5. Per-seed loop
    for seed_idx in range(num_seeds):
        print(f"\n--- Seed {seed_idx} ---")

        grid    = initial_states[seed_idx]["grid"]
        static  = static_mask(grid, H, W)

        # Accumulator starts as pure static certainty; non-static cells are 0
        # so that the first sim run fully sets them.
        prob = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
        for y in range(H):
            for x in range(W):
                v = grid[y][x]
                if v == 10 or v == 5:
                    prob[y, x, cell_to_class(v)] = 1.0   # certainty, won't be touched

        queries_used = 0

        # First pass — full coverage (9 queries per seed)
        for vx, vy, vw, vh in tiles:
            print(f"  sim pass-1 ({vx:2d},{vy:2d}) {vw}x{vh} ...", end=" ", flush=True)
            sim = api_post("/simulate", {
                "round_id":   round_id,
                "seed_index": seed_idx,
                "viewport_x": vx,
                "viewport_y": vy,
                "viewport_w": vw,
                "viewport_h": vh,
            })
            queries_used = sim.get("queries_used", queries_used + 1)
            print(f"queries {queries_used}/{sim.get('queries_max', 50)}")
            apply_sim(prob, sim, static, H, W, weight=1.0)

        # Second pass — use spare budget on non-static cells to reduce variance.
        # Each spare query covers one tile (round-robin over tiles).
        spare_for_seed = spare // num_seeds   # fair share; adjust if you want greedy
        for i in range(spare_for_seed):
            vx, vy, vw, vh = tiles[i % len(tiles)]
            print(f"  sim pass-2 ({vx:2d},{vy:2d}) {vw}x{vh} ...", end=" ", flush=True)
            sim = api_post("/simulate", {
                "round_id":   round_id,
                "seed_index": seed_idx,
                "viewport_x": vx,
                "viewport_y": vy,
                "viewport_w": vw,
                "viewport_h": vh,
            })
            queries_used = sim.get("queries_used", queries_used + 1)
            print(f"queries {queries_used}/{sim.get('queries_max', 50)}")
            apply_sim(prob, sim, static, H, W, weight=1.0)

        # Normalise so every cell sums to 1.0
        prob = normalise(prob)

        # Sanity check
        row_sums = prob.sum(axis=2)
        assert np.allclose(row_sums, 1.0, atol=1e-5), \
            f"Seed {seed_idx}: probability rows don't sum to 1 (max err {np.abs(row_sums - 1).max():.2e})"

        # 5. Submit
        print(f"  Submitting seed {seed_idx} ...", end=" ", flush=True)
        resp = api_post("/submit", {
            "round_id":   round_id,
            "seed_index": seed_idx,
            "prediction": prob.tolist(),
        })
        print(resp.get("status", resp))

    print("\nAll seeds submitted.")


if __name__ == "__main__":
    main()
