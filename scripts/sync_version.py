"""Synchronize application version across backend/version.py and frontend/index.html."""
from __future__ import annotations

import os
import re
import sys


def sync_version(raw_version: str) -> str:
    ver = raw_version.strip()
    if ver.startswith(("v", "V")):
        ver = ver[1:]
    if not ver:
        raise ValueError("Version string must not be empty")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ver_py_path = os.path.join(repo_root, "backend", "version.py")
    html_path = os.path.join(repo_root, "frontend", "index.html")

    with open(ver_py_path, "r", encoding="utf-8") as f:
        ver_content = f.read()
    new_ver_content, n1 = re.subn(
        r'APP_VERSION\s*=\s*["\'][^"\']+["\']',
        f'APP_VERSION = "{ver}"',
        ver_content,
    )
    if n1 == 0:
        raise RuntimeError(f"APP_VERSION pattern not found in {ver_py_path}")
    with open(ver_py_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(new_ver_content)

    with open(html_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    new_html_content, n2 = re.subn(
        r'(<span\s+class="brand-badge"[^>]*>)v[^<]+(</span>)',
        rf"\g<1>v{ver} MIT\g<2>",
        html_content,
    )
    if n2 == 0:
        raise RuntimeError(f"brand-badge version element not found in {html_path}")
    with open(html_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(new_html_content)

    return ver


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python scripts/sync_version.py <version>", file=sys.stderr)
        sys.exit(1)
    ver = sync_version(sys.argv[1])
    print(f"Synced application version to {ver}")


if __name__ == "__main__":
    main()
