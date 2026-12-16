#!/usr/bin/env python3
"""Fail when tracked files contain dangerous sinks or private personal data."""

import json
import re
import subprocess
import sys
from pathlib import Path


def _joined(*parts: str) -> str:
    return "".join(parts)


# Patterns are assembled so this file does not contain the literal sinks it searches for.
_DANGEROUS: tuple[tuple[str, str, str], ...] = (
    (
        _joined("ev", "al"),
        _joined("ev", "al("),
        "Remove the eval call. Parse data with json or an explicit structure instead.",
    ),
    (
        _joined("ex", "ec"),
        _joined("ex", "ec("),
        "Remove the exec call. Parse data with json or an explicit structure instead.",
    ),
    (
        _joined("os.", "system"),
        _joined("os.", "system("),
        "Remove the shell call. If you must run a program, pass an argument list and do not invoke a shell.",
    ),
    (
        _joined("os.", "popen"),
        _joined("os.", "popen("),
        "Remove the shell call. If you must run a program, pass an argument list and do not invoke a shell.",
    ),
    (
        _joined("shell", "=", "True"),
        _joined("shell", "=", "True"),
        "A subprocess call was asked to invoke a shell. Pass an argument list and keep the shell disabled.",
    ),
    (
        _joined("pickle.", "loads"),
        _joined("pickle.", "loads("),
        "Do not deserialize pickle data. Use json or another format that cannot run code.",
    ),
    (
        _joined("pickle.", "load"),
        _joined("pickle.", "load("),
        "Do not deserialize pickle data. Use json or another format that cannot run code.",
    ),
    (
        _joined("yaml.", "load"),
        _joined("yaml.", "load("),
        "The unsafe YAML loader can construct arbitrary objects. Use the safe loader.",
    ),
    (
        _joined("verify", "=", "False"),
        _joined("verify", "=", "False"),
        "TLS verification is disabled. Delete the option that turns certificate checks off.",
    ),
    (
        _joined("inner", "HTML"),
        _joined("inner", "HTML"),
        "Do not assign HTML from data. Use text content or a framework that escapes by default.",
    ),
    (
        _joined("dangerously", "Set", "Inner", "HTML"),
        _joined("dangerously", "Set", "Inner", "HTML"),
        "Do not inject raw HTML. Render text, or escape the value before inserting markup.",
    ),
    (
        _joined("document", ".write"),
        _joined("document", ".write("),
        "Do not write markup from data. Use text content or a framework that escapes by default.",
    ),
    (
        _joined("pull_request", "_target"),
        _joined("pull_request", "_target"),
        "This workflow trigger checks out the default branch with pull request secrets available. Use the pull_request event.",
    ),
    (
        _joined("write", "-all"),
        _joined("write", "-all"),
        "Workflow permissions grant write access to every scope. Set the narrowest permissions the job needs, usually contents read.",
    ),
)

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+" + "@" + r"[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?:\+\d{1,3}[\s\-])?(?:\(\d{3}\)|\d{3})[\s\-]\d{3}[\s\-]\d{4}\b")
_NO_PHONE = re.compile(r"(?:\+|00)47[\s\-]?\d{2}[\s\-]?\d{2}[\s\-]?\d{2}[\s\-]?\d{2}\b")
_KEYWORDS = (
    _joined("sal", "ary"),
    _joined("person", "nummer"),
    _joined("fødsels", "nummer"),
    _joined("fodsels", "nummer"),
)


def iter_files(root: Path) -> list[Path]:
    """Tracked files when this is a git checkout; otherwise every file except .git."""
    if (root / ".git").exists():
        out = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
        )
        files: list[Path] = []
        for rel in out.split(b"\0"):
            if not rel:
                continue
            path = root / rel.decode()
            if path.is_file():
                files.append(path)
        return files
    files = []
    for path in root.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        files.append(path)
    return files


def _line_findings(path: Path, root: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [f"repo-guard: could not read {path.relative_to(root)} ({exc.__class__.__name__})."]
    findings: list[str] = []
    ordered = sorted(_DANGEROUS, key=lambda item: len(item[1]), reverse=True)
    for lineno, line in enumerate(text.splitlines(), start=1):
        matched_spans: list[tuple[int, int]] = []
        for name, pattern, hint in ordered:
            start = line.find(pattern)
            if start < 0:
                continue
            end = start + len(pattern)
            if any(not (end <= s or start >= e) for s, e in matched_spans):
                continue
            matched_spans.append((start, end))
            rel = path.relative_to(root)
            findings.append(
                f"dangerous-pattern: {name} in {rel}:{lineno}. {hint}"
            )
        if _EMAIL.search(line):
            findings.append(
                f"personal-data: email address in {path.relative_to(root)}:{lineno}. "
                "Remove private personal data from this file. This check does not print the value. "
                "This repository is public, so email addresses do not belong in tracked files. "
                "History is not rewritten by this check."
            )
        if _PHONE.search(line) or _NO_PHONE.search(line):
            findings.append(
                f"personal-data: phone number in {path.relative_to(root)}:{lineno}. "
                "Remove private personal data from this file. This check does not print the value. "
                "History is not rewritten by this check."
            )
        lower = line.casefold()
        for keyword in _KEYWORDS:
            if keyword.casefold() in lower:
                findings.append(
                    f"personal-data: sensitive record ({keyword}) in {path.relative_to(root)}:{lineno}. "
                    "Remove pay, national id, and similar private data from this file. "
                    "This check does not print the line. History is not rewritten by this check."
                )
                break
    return findings


def findings_for(root: Path) -> list[str]:
    found: list[str] = []
    for path in iter_files(root):
        found.extend(_line_findings(path, root))
    return found


def _single_line(value: object, fallback: str) -> str:
    """Keep report fields on one line so a crafted path cannot forge log output."""
    if not isinstance(value, str) or not value:
        return fallback
    cleaned = "".join(ch for ch in value if 32 <= ord(ch) <= 126)
    return cleaned[:240] or fallback


def summarize_gitleaks(report_path: Path) -> list[str]:
    """Turn a redacted gitleaks JSON report into file/rule lines. Never prints the secret."""
    if not report_path.is_file():
        return [
            "secret-scan: gitleaks failed before writing a report. "
            "Install it with scripts/install_gitleaks.sh and rerun the scan."
        ]
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return [
            "secret-scan: gitleaks wrote a report that was not JSON. "
            "The report was not printed, because it may contain a credential."
        ]
    if not isinstance(data, list):
        return ["secret-scan: gitleaks report had an unexpected shape and was not printed."]
    lines: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        rule_text = _single_line(item.get("RuleID"), "credential")
        file_text = _single_line(item.get("File"), "unknown file")
        commit_text = _single_line(item.get("Commit"), "worktree")
        line_no = item.get("StartLine")
        line_text = str(line_no) if isinstance(line_no, int) and not isinstance(line_no, bool) else "?"
        lines.append(
            f"secret-scan: {rule_text} in {file_text} at {commit_text}:{line_text}. "
            "Remove the credential from the current tree, replace it with an environment variable, and rotate it. "
            "This check does not print the secret and does not rewrite git history."
        )
    if not lines:
        return [
            "secret-scan: gitleaks reported a failure without a finding it was willing to describe. "
            "Look at the file it was scanning and remove any credential before rerunning."
        ]
    return lines


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--gitleaks-report":
        for line in summarize_gitleaks(Path(sys.argv[2])):
            print(line)
        return 1
    root = Path(__file__).resolve().parents[1]
    found = findings_for(root)
    for line in found:
        print(line)
    if found:
        print(
            "repo-guard: fix the files named above. "
            "Dangerous sinks are rejected so injected HTML, shell commands, and deserialized objects cannot run. "
            "Personal data is rejected because this repository is public."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
