"""Check index contents including forced additions, without displaying matched secrets."""

import re
import subprocess
from pathlib import PurePosixPath

ROOT_FILES = {
    ".gitignore",
    ".gitattributes",
    ".githooks/pre-commit",
    "README.md",
    "AGENTS.md",
    "THIRD_PARTY_NOTICES.md",
    "requirements.txt",
    "integrations/houdini_mcp/SETUP.md",
    "src/ai_cloth/houdini/index.vfl",
}
PREFIXES = (
    "src/ai_cloth/",
    "scripts/",
    "tests/",
    "integrations/houdini_mcp/extensions/",
)
SENSITIVE = re.compile(
    rb"(?i)(?:[a-z]:[\\/](?:users|python\d+|dcc_test)[\\/]|/(?:home|users)/[\w.-]+/|github_pat_[a-z0-9_]{20,}|gh[pousr]_[a-z0-9]{30,}|sk-[a-z0-9_-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|https?://[^/\s]+:[^/\s]+@)"
)


def allowed(path):
    name = PurePosixPath(path)
    if re.search(r"(?i)prd|pdr|\.env|__pycache__", path):
        return False
    return path in ROOT_FILES or (path.startswith(PREFIXES) and name.suffix == ".py")


def git(*args):
    return subprocess.check_output(["git", *args])


def main():
    rejected = []
    entries = git("ls-files", "--stage", "-z").split(b"\0")[:-1]
    for item in entries:
        meta, raw = item.split(b"\t", 1)
        mode, oid, stage = meta.split()
        path = raw.decode()
        if mode not in (b"100644", b"100755") or stage != b"0" or not allowed(path):
            rejected.append(path)
            continue
        data = git("cat-file", "blob", oid.decode())
        if len(data) > 1024 * 1024 or b"\0" in data or SENSITIVE.search(data):
            rejected.append(path)
    if rejected:
        raise SystemExit("Review blocked files: " + ", ".join(rejected))
    print(f"Public index check passed ({len(entries)} files)")


if __name__ == "__main__":
    main()
