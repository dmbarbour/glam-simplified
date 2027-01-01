#!/usr/bin/env python3
"""Antigravity PreToolUse hook: deny file writes/edits outside the active workspace or artifact dir."""

import json
import os
import sys

PATH_KEYS = (
    "Path",
    "path",
    "TargetFile",
    "targetFile",
    "target_file",
    "AbsolutePath",
    "absolutePath",
    "file_path",
    "filePath",
)


def is_within(target: str, root: str) -> bool:
    try:
        return os.path.commonpath([root, target]) == root
    except ValueError:
        return False


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print(json.dumps({}))
        return

    tool_call = payload.get("toolCall") or {}
    tool_name = tool_call.get("name") or "file_tool"
    args = tool_call.get("args") or {}

    raw_path = None
    for key in PATH_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            raw_path = val.strip()
            break

    if not raw_path:
        print(json.dumps({"decision": "allow"}))
        return

    allowed_roots = []
    for ws in payload.get("workspacePaths") or []:
        if isinstance(ws, str) and ws.strip():
            allowed_roots.append(os.path.realpath(os.path.expanduser(ws.strip())))

    cwd = payload.get("cwd")
    if not allowed_roots and isinstance(cwd, str) and cwd.strip():
        allowed_roots.append(os.path.realpath(os.path.expanduser(cwd.strip())))

    artifact_dir = payload.get("artifactDirectoryPath")
    if isinstance(artifact_dir, str) and artifact_dir.strip():
        allowed_roots.append(os.path.realpath(os.path.expanduser(artifact_dir.strip())))

    if not allowed_roots:
        print(json.dumps({"decision": "allow"}))
        return

    expanded = os.path.expanduser(raw_path)
    if not os.path.isabs(expanded):
        base = (
            os.path.realpath(os.path.expanduser(cwd.strip()))
            if isinstance(cwd, str) and cwd.strip()
            else allowed_roots[0]
        )
        expanded = os.path.join(base, expanded)

    resolved = os.path.realpath(expanded)

    if any(is_within(resolved, root) for root in allowed_roots):
        print(json.dumps({"decision": "allow"}))
        return

    print(
        json.dumps(
            {
                "decision": "deny",
                "reason": (
                    f"Workspace write guard blocked {tool_name}: '{raw_path}' "
                    f"(resolved: '{resolved}') is outside allowed roots "
                    f"[{', '.join(allowed_roots)}]. "
                    "Check for a mistyped or truncated path (e.g. missing repo or crates/ segment) "
                    "and retry inside the workspace."
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
