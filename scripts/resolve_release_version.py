"""Resolve target build/release version and release flag for GitHub Actions CI."""
from __future__ import annotations

import os
import re
import subprocess


def read_base_version(repo_root: str) -> str:
    ver_py = os.path.join(repo_root, "backend", "version.py")
    with open(ver_py, "r", encoding="utf-8") as f:
        m = re.search(r'APP_VERSION\s*=\s*["\']([^"\']+)["\']', f.read())
    if not m:
        raise RuntimeError("Could not parse APP_VERSION from backend/version.py")
    return m.group(1).strip().lstrip("vV")


def parse_semver(ver: str) -> tuple[int, int, int] | None:
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", ver.strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def get_existing_tags(repo_root: str) -> set[str]:
    proc = subprocess.run(
        ["git", "tag", "-l", "v*"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=True,
    )
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def next_available_version(preferred: str, existing_tags: set[str]) -> str:
    pref_tuple = parse_semver(preferred) or (1, 0, 0)
    semver_tags = [t for tag in existing_tags if (t := parse_semver(tag)) is not None]
    highest = max(semver_tags) if semver_tags else pref_tuple
    cur = max(pref_tuple, highest)
    while f"v{cur[0]}.{cur[1]}.{cur[2]}" in existing_tags:
        cur = (cur[0], cur[1], cur[2] + 1)
    return f"{cur[0]}.{cur[1]}.{cur[2]}"


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_version = read_base_version(repo_root)
    existing_tags = get_existing_tags(repo_root)

    event_name = os.environ.get("GH_EVENT_NAME", "").strip()
    ref = os.environ.get("GH_REF", "").strip()
    ref_name = os.environ.get("GH_REF_NAME", "").strip()
    input_publish = os.environ.get("INPUT_PUBLISH_RELEASE", "").strip().lower()
    input_tag = os.environ.get("INPUT_TAG_NAME", "").strip()

    if ref.startswith("refs/tags/v"):
        tag = ref_name or ref.removeprefix("refs/tags/")
        version = tag.lstrip("vV")
        should_release = "true"
    elif event_name == "workflow_dispatch":
        should_release = "false" if input_publish == "false" else "true"
        if input_tag:
            version = input_tag.lstrip("vV")
            tag = f"v{version}"
        else:
            version = next_available_version(base_version, existing_tags)
            tag = f"v{version}"
    elif ref == "refs/heads/main":
        version = next_available_version(base_version, existing_tags)
        tag = f"v{version}"
        should_release = "true"
    else:
        version = base_version
        tag = f"v{base_version}"
        should_release = "false"

    print(f"Resolved version={version}, tag={tag}, should_release={should_release}")

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"version={version}\n")
            f.write(f"tag={tag}\n")
            f.write(f"should_release={should_release}\n")


if __name__ == "__main__":
    main()
