import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ROOT / ".leakguard"
GENERIC_SECRET_PATTERNS = (
    re.compile(rb"(?i)\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(rb"(?i)\b(?:ghp|github_pat)_[A-Za-z0-9_]{20,}\b"),
    re.compile(rb"(?i)\bbearer\s+[A-Za-z0-9._-]{24,}\b"),
)
GIT_EXECUTABLE = shutil.which("git") or next(
    (
        candidate
        for candidate in (
            Path(r"C:\Program Files\Git\cmd\git.exe"),
            Path(r"C:\Program Files\Git\bin\git.exe"),
        )
        if candidate.exists()
    ),
    None,
)


def git_output(*arguments: str) -> bytes:
    if GIT_EXECUTABLE is None:
        raise RuntimeError("Git executable was not found; install Git or add it to PATH.")
    return subprocess.run(
        [str(GIT_EXECUTABLE), *arguments],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def load_patterns() -> list[str]:
    if not PATTERNS.exists():
        raise RuntimeError("Missing local .leakguard. Add private leak patterns before committing.")
    patterns = [
        line.strip()
        for line in PATTERNS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not patterns:
        raise RuntimeError(".leakguard has no patterns; add private URL/model/key fragments before committing.")
    return patterns


def staged_files() -> list[str]:
    output = git_output("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z")
    return [path.decode("utf-8", errors="surrogateescape") for path in output.split(b"\0") if path]


def staged_content(path: str) -> bytes:
    return git_output("show", f":{path}")


def worktree_files() -> list[str]:
    output = git_output("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    return [path.decode("utf-8", errors="surrogateescape") for path in output.split(b"\0") if path]


def forbidden_path(relative: str) -> bool:
    path = Path(relative)
    parts = {part.lower() for part in path.parts}
    name = path.name.lower()
    return (
        name == ".env"
        or name == ".leakguard"
        or name.startswith(".env.") and name != ".env.example"
        or name.startswith("handover")
        or "instructions" in parts
        or ".venv" in parts
        or "indexes" in parts
        or "raw" in parts and "results" in parts
    )


def secret_signature(content: bytes) -> bool:
    return any(pattern.search(content) for pattern in GENERIC_SECRET_PATTERNS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan staged or tracked project files for local leak patterns.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="Scan staged Git blobs")
    mode.add_argument("--all", action="store_true", help="Scan all non-ignored working-tree files")
    args = parser.parse_args()
    try:
        patterns = load_patterns()
        files = staged_files() if args.staged or not args.all else worktree_files()
        leaks = []
        for relative in files:
            if forbidden_path(relative):
                leaks.append((relative, "forbidden local/private path"))
                continue
            try:
                content = staged_content(relative) if args.staged or not args.all else (ROOT / relative).read_bytes()
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"Could not inspect {relative}: {exc}", file=sys.stderr)
                return 2
            lowered = content.lower()
            for pattern in patterns:
                if pattern.lower().encode("utf-8") in lowered:
                    leaks.append((relative, pattern))
                    break
            if secret_signature(content):
                leaks.append((relative, "credential-shaped value"))
        if leaks:
            for path, reason in leaks:
                print(f"Potential leak detected in {path} ({reason})", file=sys.stderr)
            return 1
        print(f"Leak guard passed ({len(files)} file(s) checked).")
        return 0
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
