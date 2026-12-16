"""Security and solver regressions for solve.py. No network and no real token."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import solve


class TokenTests(unittest.TestCase):
    def test_environment_wins_and_dotenv_does_not_export_other_keys(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "HTTP_PROXY=http://127.0.0.1:9\n"
                "REQUESTS_CA_BUNDLE=/tmp/not-a-ca\n"
                "ASTAR_TOKEN=from-file-token\n",
                encoding="utf-8",
            )
            os.environ.pop("HTTP_PROXY", None)
            os.environ.pop("REQUESTS_CA_BUNDLE", None)
            token = solve.read_token(
                environ={"ASTAR_TOKEN": "from-env-token"},
                cwd=root,
                script_dir=root,
            )
            self.assertEqual(token, "from-env-token")
            self.assertNotIn("HTTP_PROXY", os.environ)
            self.assertNotIn("REQUESTS_CA_BUNDLE", os.environ)

    def test_dotenv_reads_only_the_token(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "HTTP_PROXY=http://127.0.0.1:9\nASTAR_TOKEN=your_bearer_token_here\n",
                encoding="utf-8",
            )
            token = solve.read_token(environ={}, cwd=root, script_dir=Path("/nonexistent-script-dir"))
            self.assertEqual(token, "your_bearer_token_here")
            self.assertNotIn("HTTP_PROXY", os.environ)

    def test_control_characters_are_refused_without_echoing_the_token(self) -> None:
        injected = "abcdEFGH\r\nX-Injected: 1"
        with self.assertRaises(solve.ConfigError) as caught:
            solve.validate_token(injected)
        message = str(caught.exception)
        self.assertNotIn("X-Injected", message)
        self.assertNotIn("abcdEFGH", message)
        with self.assertRaises(solve.ConfigError) as spaced:
            solve.validate_token("abcd EFGH")
        self.assertNotIn("abcd", str(spaced.exception))

    def test_missing_token_names_the_variable(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(solve.ConfigError) as caught:
                solve.read_token(environ={}, cwd=root, script_dir=root)
        self.assertIn("ASTAR_TOKEN", str(caught.exception))


class UrlTests(unittest.TestCase):
    def test_round_path_accepts_a_uuid(self) -> None:
        round_id = solve.require_id("123e4567-e89b-12d3-a456-426614174000", "round id")
        url = solve.build_api_url(f"/rounds/{round_id}")
        self.assertEqual(
            url,
            "https://api.ainm.no/astar-island/rounds/123e4567-e89b-12d3-a456-426614174000",
        )

    def test_path_traversal_and_off_host_paths_are_refused(self) -> None:
        for raw in ("../x", "a/b", "has space", "id\n", "%2e%2e", ".."):
            with self.assertRaises(ValueError):
                solve.require_id(raw, "round id")
        for path in ("//evil.example", "/rounds/../../budget", "/rounds//next", "/rounds/a?x=1", "rounds"):
            with self.assertRaises(ValueError):
                solve.build_api_url(path)

    def test_redirect_is_not_followed_and_body_is_not_printed(self) -> None:
        class FakeResponse:
            status_code = 302
            headers = {"Location": "https://evil.example/collect"}
            text = "SECRET-BODY-VALUE"

            def raise_for_status(self) -> None:
                raise AssertionError("redirect must be rejected before raise_for_status")

            def json(self) -> dict:
                return {"access_token": "SECRET-BODY-VALUE"}

        with patch("solve.requests.request", return_value=FakeResponse()) as request:
            with self.assertRaises(RuntimeError) as caught:
                solve.api_get("/rounds", "token-value-not-printed")
        message = str(caught.exception)
        self.assertNotIn("SECRET-BODY-VALUE", message)
        self.assertNotIn("evil.example", message)
        self.assertNotIn("token-value-not-printed", message)
        _, kwargs = request.call_args
        self.assertFalse(kwargs["allow_redirects"])
        self.assertTrue(kwargs["verify"])
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer token-value-not-printed")
        self.assertEqual(request.call_args.args[1], "https://api.ainm.no/astar-island/rounds")


class SolverTests(unittest.TestCase):
    def test_documented_round_fits_the_query_budget(self) -> None:
        tiles, spare = solve.plan_coverage(40, 40, 5)
        self.assertEqual(len(tiles), 9)
        self.assertEqual(spare, 5)

    def test_map_that_exceeds_the_query_budget_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            solve.plan_coverage(512, 512, 5)
        self.assertIn("50-query", str(caught.exception))

    def test_tiles_cover_a_40_by_40_map_in_nine_viewports(self) -> None:
        tiles = solve.tile_viewports(40, 40)
        self.assertEqual(len(tiles), 9)
        self.assertEqual(tiles[0], (0, 0, 15, 15))
        self.assertEqual(tiles[-1], (30, 30, 10, 10))
        covered = np.zeros((40, 40), dtype=int)
        for x, y, w, h in tiles:
            covered[y : y + h, x : x + w] += 1
        self.assertTrue(np.all(covered == 1))

    def test_observation_updates_only_the_reported_class(self) -> None:
        H = W = 2
        grid = [[0, 0], [0, 5]]
        static = solve.static_mask(grid, H, W)
        prob = np.zeros((H, W, solve.NUM_CLASSES), dtype=np.float64)
        prob[1, 1, solve.cell_to_class(5)] = 1.0
        sim = {"viewport": {"x": 0, "y": 0, "w": 2, "h": 2}, "grid": [[1, 4], [11, 5]]}
        solve.apply_sim(prob, sim, static, H, W, weight=1.0)
        prob = solve.normalise(prob)
        self.assertAlmostEqual(float(prob[0, 0, 1]), solve.CONFIDENCE)
        self.assertAlmostEqual(float(prob[0, 1, 4]), solve.CONFIDENCE)
        self.assertAlmostEqual(float(prob[1, 1, 5]), 1.0)
        self.assertAlmostEqual(float(prob.sum(axis=2).max()), 1.0, places=5)

    def test_negative_viewport_does_not_wrap_around(self) -> None:
        prob = np.zeros((2, 2, solve.NUM_CLASSES), dtype=np.float64)
        static = np.zeros((2, 2), dtype=bool)
        sim = {"viewport": {"x": 0, "y": -1, "w": 1, "h": 1}, "grid": [[1]]}
        with self.assertRaises(ValueError):
            solve.apply_sim(prob, sim, static, 2, 2)
        self.assertTrue(np.all(prob == 0))

    def test_oversized_map_is_refused_before_allocation(self) -> None:
        with self.assertRaises(ValueError) as caught:
            solve.require_dim(10_000_000, "map width")
        self.assertNotIn("10000000", str(caught.exception))

    def test_submission_summary_omits_unexpected_fields(self) -> None:
        summary = solve._submission_summary(
            {"status": "ok", "score": 0.5, "prediction": [[[1]]], "token": "should-not-appear"}
        )
        self.assertIn("status=ok", summary)
        self.assertIn("score=0.5", summary)
        self.assertNotIn("should-not-appear", summary)
        self.assertNotIn("prediction", summary)


if __name__ == "__main__":
    unittest.main()
