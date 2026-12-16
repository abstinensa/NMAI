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
from pathlib import Path

import numpy as np
import requests
from dotenv import dotenv_values

API_ORIGIN = "https://api.ainm.no"
API_PREFIX = "/astar-island"
BASE = API_ORIGIN + API_PREFIX
_API_HOST = "api.ainm.no"

NUM_CLASSES = 6  # 0=Empty 1=Settlement 2=Port 3=Ruin 4=Forest 5=Mountain
VIEWPORT_SIZE = 15
CONFIDENCE = 0.88  # per-cell confidence for a single simulate observation
MAX_DIM = 512
MAX_SEEDS = 32
QUERY_BUDGET = 50
_MAX_BACKOFF_SECONDS = 120
_SUBMIT_KEYS = ("status", "score", "message", "detail", "error", "rank")

# Grid-value -> prediction-class map
# Initial grid uses: 0=Empty 1=Settlement 2=Port 3=Ruin 4=Forest 5=Mountain
#                    10=Ocean 11=Plains
# Prediction classes: 0-5 only (no Ocean / Plains class).
# Ocean is permanent water -> map to 0 (Empty) with certainty.
# Plains can evolve; after simulate we read its actual final class.
CELL_TO_CLASS: dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    10: 0,  # Ocean  -> Empty
    11: 0,  # Plains -> Empty (fallback; overwritten by simulate)
}


class ConfigError(ValueError):
    """Configuration that must be fixed before any request is sent."""


def cell_to_class(v: object) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("A map cell was not an integer, so it was not classified.")
    return CELL_TO_CLASS.get(v, 0)


def require_id(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 128
        or any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for ch in value)
    ):
        raise ValueError(
            f"{label} was refused because it is not a short string of letters, digits, '_' or '-'. "
            "It was not sent to the API."
        )
    return value


def require_dim(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_DIM:
        raise ValueError(
            f"{label} must be an integer from 1 to {MAX_DIM}. "
            "The response was refused before a grid was allocated."
        )
    return value


def require_count(value: object, label: str, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
        raise ValueError(
            f"{label} must be an integer from 1 to {upper}. The response was refused."
        )
    return value


def validate_token(token: str) -> str:
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) > 126 for ch in token):
        raise ConfigError(
            "ASTAR_TOKEN contains whitespace, control characters, or non-ASCII characters, "
            "so it was refused before being placed in an HTTP header."
        )
    if len(token) > 4096:
        raise ConfigError("ASTAR_TOKEN is longer than 4096 characters and was refused.")
    return token


def _token_from_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    values = dotenv_values(path, interpolate=False)
    if "ASTAR_TOKEN" not in values:
        return None
    raw = values.get("ASTAR_TOKEN")
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    return stripped or None


def read_token(
    environ: dict[str, str] | None = None,
    cwd: Path | None = None,
    script_dir: Path | None = None,
) -> str:
    """Return ASTAR_TOKEN from the environment or a .env file.

    Only ASTAR_TOKEN is read from .env. Other keys, including proxy and CA
    bundle settings, are left untouched.
    """
    source = os.environ if environ is None else environ
    existing = source.get("ASTAR_TOKEN")
    token = existing.strip() if isinstance(existing, str) else ""
    if not token:
        search = cwd if cwd is not None else Path.cwd()
        beside_script = script_dir if script_dir is not None else Path(__file__).resolve().parent
        seen: set[Path] = set()
        for directory in (search, beside_script):
            resolved = directory.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            loaded = _token_from_file(resolved / ".env")
            if loaded:
                token = loaded
                break
    if not token:
        raise ConfigError(
            "ASTAR_TOKEN is not set. Export it, or put ASTAR_TOKEN in a .env file "
            "in the current directory or next to solve.py. Other variables in that file are ignored."
        )
    return validate_token(token)


def build_api_url(path: str) -> str:
    if (
        not path.startswith("/")
        or "//" in path
        or ".." in path
        or any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_/-" for ch in path)
    ):
        raise ValueError(
            "API path was refused because it is not a relative path of letters, digits, '_' or '-'. "
            "The request was not sent."
        )
    url = BASE + path
    if not url.startswith("https://" + _API_HOST + API_PREFIX + "/"):
        raise ValueError(
            "API URL was refused because it is not under https://api.ainm.no/astar-island/. "
            "The request was not sent."
        )
    return url


def _backoff_seconds(headers: object) -> int:
    raw = "10"
    if hasattr(headers, "get"):
        value = headers.get("Retry-After", "10")
        if isinstance(value, str) and value.isdigit():
            raw = value
    wait = int(raw)
    return min(max(wait, 1), _MAX_BACKOFF_SECONDS)


def _request(method: str, path: str, token: str, **kwargs) -> dict | list:
    url = build_api_url(path)
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    for _attempt in range(5):
        response = requests.request(
            method,
            url,
            headers=headers,
            timeout=60,
            allow_redirects=False,
            verify=True,
            **kwargs,
        )
        if response.status_code == 429:
            wait = _backoff_seconds(response.headers)
            print(f"[rate-limited] waiting {wait}s ...", flush=True)
            time.sleep(wait)
            continue
        if 300 <= response.status_code < 400:
            raise RuntimeError(
                f"The API responded with HTTP {response.status_code} redirect. "
                "The bearer token was not forwarded. Call the documented API URL directly."
            )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            raise RuntimeError(
                f"The API response was not JSON (HTTP {response.status_code}). "
                "The body was not printed."
            ) from None
        if not isinstance(payload, (dict, list)):
            raise RuntimeError(
                f"The API response JSON was not an object or a list (HTTP {response.status_code})."
            )
        return payload
    raise RuntimeError(f"Still rate-limited after 5 attempts: {path}")


def api_get(path: str, token: str) -> dict | list:
    return _request("GET", path, token)


def api_post(path: str, token: str, body: dict) -> dict:
    payload = _request("POST", path, token, json=body)
    if not isinstance(payload, dict):
        raise RuntimeError(f"The API response for {path} was not an object.")
    return payload


def get_active_round(token: str) -> dict:
    rounds = api_get("/rounds", token)
    if not isinstance(rounds, list):
        raise ValueError("The rounds response was not a list, so no round id was used.")
    for rd in rounds:
        if isinstance(rd, dict) and rd.get("status") == "active":
            return rd
    raise RuntimeError("No active round found in /rounds")


def plan_coverage(
    width: int, height: int, seeds: int
) -> tuple[list[tuple[int, int, int, int]], int]:
    """Return the viewport tiles and the spare queries left inside the round budget."""
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError("seeds must be a positive integer. Nothing was simulated or submitted.")
    tiles = tile_viewports(width, height)
    first_pass = len(tiles) * seeds
    if first_pass > QUERY_BUDGET:
        raise ValueError(
            f"Covering this map would use more than the {QUERY_BUDGET}-query round budget. "
            "Nothing was simulated or submitted."
        )
    return tiles, QUERY_BUDGET - first_pass


def _noted_queries(sim: dict, previous: int) -> tuple[int, int]:
    reported = sim.get("queries_used")
    used = reported if isinstance(reported, int) and not isinstance(reported, bool) else previous + 1
    cap = sim.get("queries_max", QUERY_BUDGET)
    cap_label = cap if isinstance(cap, int) and not isinstance(cap, bool) else QUERY_BUDGET
    return used, cap_label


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
            if v == 10 or v == 5:  # never change
                prob[y, x] = 0.0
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


def _nonneg_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"simulate {label} is not a non-negative integer. The observation was refused."
        )
    return value


def _viewport(sim: dict, H: int, W: int) -> tuple[int, int, int, int]:
    vp = sim.get("viewport")
    if not isinstance(vp, dict):
        raise ValueError("simulate response has no viewport object. The observation was refused.")
    x = _nonneg_int(vp.get("x"), "viewport x")
    y = _nonneg_int(vp.get("y"), "viewport y")
    w = _nonneg_int(vp.get("w"), "viewport w")
    h = _nonneg_int(vp.get("h"), "viewport h")
    if w < 1 or h < 1 or x + w > W or y + h > H:
        raise ValueError(
            "simulate viewport does not fit inside the map. The observation was refused."
        )
    return x, y, w, h


def _cell(grid: object, y: int, x: int, H: int, W: int) -> int:
    if not isinstance(grid, list) or y >= len(grid):
        raise ValueError("simulate or initial grid does not cover the map. The data was refused.")
    row = grid[y]
    if not isinstance(row, list) or x >= len(row):
        raise ValueError("A grid row is shorter than the map. The data was refused.")
    value = row[x]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("A map cell was not an integer. The data was refused.")
    return value


def validate_grid(grid: object, H: int, W: int) -> list[list[int]]:
    if not isinstance(grid, list) or len(grid) != H:
        raise ValueError("The grid height does not match the map. The data was refused.")
    checked: list[list[int]] = []
    for y in range(H):
        row = grid[y]
        if not isinstance(row, list) or len(row) != W:
            raise ValueError("A grid row does not match the map width. The data was refused.")
        checked.append([_cell(grid, y, x, H, W) for x in range(W)])
    return checked


def apply_sim(
    prob: np.ndarray,
    sim: dict,
    static: np.ndarray,
    H: int,
    W: int,
    weight: float = 1.0,
) -> np.ndarray:
    """
    Blend one simulate observation into the probability tensor.
    weight allows averaging multiple runs (each run contributes weight=1,
    then we renormalise at the end).

    Non-static cells are updated; static cells are left unchanged.
    """
    x0, y0, w, h = _viewport(sim, H, W)
    grid = sim.get("grid")

    low = (1.0 - CONFIDENCE) / (NUM_CLASSES - 1)

    for dy in range(h):
        for dx in range(w):
            gy = y0 + dy
            gx = x0 + dx
            if static[gy, gx]:
                continue
            c = cell_to_class(_cell(grid, dy, dx, h, w))
            update = np.full(NUM_CLASSES, low * weight)
            update[c] = CONFIDENCE * weight
            prob[gy, gx] += update

    return prob


def normalise(prob: np.ndarray) -> np.ndarray:
    s = prob.sum(axis=2, keepdims=True)
    return prob / np.where(s > 0, s, 1.0)


def _submission_summary(resp: object) -> str:
    if not isinstance(resp, dict):
        return "submitted"
    parts: list[str] = []
    for key in _SUBMIT_KEYS:
        if key not in resp:
            continue
        value = resp[key]
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            continue
        text = str(value)
        if len(text) <= 200 and "\n" not in text and "\r" not in text:
            parts.append(f"{key}={text}")
    return " ".join(parts) if parts else "submitted"


def main() -> None:
    try:
        token = read_token()
    except ConfigError as exc:
        sys.exit(str(exc))

    print("Fetching active round ...")
    active = get_active_round(token)
    round_id = require_id(active.get("id"), "round id")
    W = require_dim(active.get("map_width"), "map width")
    H = require_dim(active.get("map_height"), "map height")
    number = active.get("round_number")
    label = number if isinstance(number, int) and not isinstance(number, bool) else "?"
    print(f"  Round {label} | id={round_id} | map={W}x{H}")

    print("Fetching round details ...")
    details = api_get(f"/rounds/{round_id}", token)
    if not isinstance(details, dict):
        raise ValueError("Round details were not an object. Nothing was submitted.")
    num_seeds = require_count(details.get("seeds_count"), "seeds_count", MAX_SEEDS)
    initial_states = details.get("initial_states")
    if not isinstance(initial_states, list) or len(initial_states) != num_seeds:
        raise ValueError("initial_states does not match seeds_count. Nothing was submitted.")
    print(f"  Seeds: {num_seeds}")

    tiles, spare = plan_coverage(W, H, num_seeds)
    first_pass_queries = len(tiles) * num_seeds
    print(f"  Tiles/seed: {len(tiles)}  |  First pass: {first_pass_queries}/{QUERY_BUDGET}  |  Spare: {spare}")

    for seed_idx in range(num_seeds):
        print(f"\n--- Seed {seed_idx} ---")
        state = initial_states[seed_idx]
        if not isinstance(state, dict):
            raise ValueError(f"Seed {seed_idx} initial state was not an object. Nothing further was submitted.")
        grid = validate_grid(state.get("grid"), H, W)
        static = static_mask(grid, H, W)

        # Accumulator starts as pure static certainty; non-static cells are 0
        # so that the first sim run fully sets them.
        prob = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
        for y in range(H):
            for x in range(W):
                v = grid[y][x]
                if v == 10 or v == 5:
                    prob[y, x, cell_to_class(v)] = 1.0  # certainty, won't be touched

        queries_used = 0

        # First pass — full coverage (9 queries per seed)
        for vx, vy, vw, vh in tiles:
            print(f"  sim pass-1 ({vx:2d},{vy:2d}) {vw}x{vh} ...", end=" ", flush=True)
            sim = api_post(
                "/simulate",
                token,
                {
                    "round_id": round_id,
                    "seed_index": seed_idx,
                    "viewport_x": vx,
                    "viewport_y": vy,
                    "viewport_w": vw,
                    "viewport_h": vh,
                },
            )
            queries_used, cap_label = _noted_queries(sim, queries_used)
            print(f"queries {queries_used}/{cap_label}")
            apply_sim(prob, sim, static, H, W, weight=1.0)

        # Second pass — use spare budget on non-static cells to reduce variance.
        # Each spare query covers one tile (round-robin over tiles).
        spare_for_seed = spare // num_seeds  # fair share; adjust if you want greedy
        for i in range(spare_for_seed):
            vx, vy, vw, vh = tiles[i % len(tiles)]
            print(f"  sim pass-2 ({vx:2d},{vy:2d}) {vw}x{vh} ...", end=" ", flush=True)
            sim = api_post(
                "/simulate",
                token,
                {
                    "round_id": round_id,
                    "seed_index": seed_idx,
                    "viewport_x": vx,
                    "viewport_y": vy,
                    "viewport_w": vw,
                    "viewport_h": vh,
                },
            )
            queries_used, cap_label = _noted_queries(sim, queries_used)
            print(f"queries {queries_used}/{cap_label}")
            apply_sim(prob, sim, static, H, W, weight=1.0)

        prob = normalise(prob)

        row_sums = prob.sum(axis=2)
        if not np.allclose(row_sums, 1.0, atol=1e-5):
            raise RuntimeError(
                f"Seed {seed_idx}: probability rows don't sum to 1. The prediction was not submitted."
            )

        print(f"  Submitting seed {seed_idx} ...", end=" ", flush=True)
        resp = api_post(
            "/submit",
            token,
            {
                "round_id": round_id,
                "seed_index": seed_idx,
                "prediction": prob.tolist(),
            },
        )
        print(_submission_summary(resp))

    print("\nAll seeds submitted.")


if __name__ == "__main__":
    main()
