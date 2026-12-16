"""MCP entry points for the small persisted Project3D boundary."""

import json
import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).parent


def _node_command(command: str, project: Path) -> dict:
    node = os.environ.get("REFERENCE_NODE") or shutil.which("node")
    if not node:
        raise ValueError("Node.js is required for Project3D validation")
    result = subprocess.run(
        [node, str(ROOT / "project-3d-cli.mjs"), command, str(project)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        detail = next(
            (line.strip() for line in result.stderr.splitlines() if line.strip()),
            "Project3D validation failed",
        )
        raise ValueError(detail)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("Project3D validator returned invalid JSON") from error


def _project_path(work, value: str) -> Path:
    path = work.path(value)
    if not path.is_file():
        raise ValueError("Choose an existing Project3D JSON file in the workspace")
    return path


def register_kernel_tools(mcp, work):
    @mcp.resource("reference-materials://guide/project-3d", mime_type="text/markdown")
    def project_3d_guide() -> str:
        return (ROOT / "KERNEL-GUIDE.md").read_text(encoding="utf-8")

    @mcp.tool()
    def inspect_animweaver_3d_project(path: str) -> dict:
        """Validate a Project3D file and list its source assets, instances and shots."""
        return _node_command("inspect", _project_path(work, path))

    @mcp.tool()
    def normalize_animweaver_3d_project(path: str, output: str) -> dict:
        """Validate Project3D and write deterministic JSON without changing its decisions."""
        source = _project_path(work, path)
        destination = work.path(output)
        if not destination.parent.is_dir() or destination.is_dir():
            raise ValueError("Output parent must be an existing workspace directory")
        result = _node_command("normalize", source)
        work.put(destination, result["serialized"].encode("utf-8"))
        return {
            **result["summary"],
            "path": work.rel(destination),
            "sha256": work.digest(destination),
        }
