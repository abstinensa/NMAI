"""The repo guards must fail closed and must not echo secret or personal values."""

import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import importlib.util


def _guards():
    path = Path(__file__).resolve().parents[1] / "scripts" / "repo_guards.py"
    spec = importlib.util.spec_from_file_location("repo_guards", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load scripts/repo_guards.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GUARDS = _guards()
ROOT = Path(__file__).resolve().parents[1]


class GuardTests(unittest.TestCase):
    def test_current_tree_is_clean(self) -> None:
        self.assertEqual(GUARDS.findings_for(ROOT), [])

    def test_eval_is_reported_with_the_file(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "bad.py"
            sample.write_text("value = " + "ev" + "al(" + '"1")\n', encoding="utf-8")
            found = GUARDS.findings_for(root)
        self.assertTrue(any("dangerous-pattern: eval in bad.py:1" in line for line in found))
        self.assertTrue(any("Remove the eval call" in line for line in found))

    def test_personal_data_is_not_echoed(self) -> None:
        address = "person-" + "name" + "@" + "example.com"
        phone = "555" + "-010-" + "0199"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.txt").write_text(f"contact {address} {phone}\n", encoding="utf-8")
            found = GUARDS.findings_for(root)
        text = "\n".join(found)
        self.assertIn("personal-data: email address in notes.txt:1", text)
        self.assertIn("personal-data: phone number in notes.txt:1", text)
        self.assertNotIn(address, text)
        self.assertNotIn(phone, text)

    def test_gitleaks_redacts_a_planted_credential(self) -> None:
        binary = shutil.which("gitleaks")
        if binary is None:
            self.fail("gitleaks is not on PATH. Run scripts/install_gitleaks.sh before the tests.")
        body = "A1b2" + "C3d4" + "E5f6" + "G7h8" + "I9j0" + "K1l2" + "M3n4" + "O5p6" + "Q7r8"
        token = "ghp_" + body
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.txt").write_text(f"token={token}\n", encoding="utf-8")
            report = root / "report.json"
            proc = subprocess.run(
                [
                    binary,
                    "detect",
                    "--no-git",
                    "--source",
                    str(root),
                    "--redact",
                    "--no-banner",
                    "--exit-code",
                    "1",
                    "--report-format",
                    "json",
                    "--report-path",
                    str(report),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            summary = "\n".join(GUARDS.summarize_gitleaks(report))
            raw = report.read_text(encoding="utf-8")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("config.txt", summary)
        self.assertIn("github-pat", summary)
        self.assertNotIn(token, summary)
        self.assertNotIn(token, raw)
        self.assertNotIn(token, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
