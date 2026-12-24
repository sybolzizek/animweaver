"""Workspace project creation and Project3D inspection over MCP."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import PACKAGE_ROOT


def _node_command(command: str, project: Path) -> dict:
    node = os.environ.get("REFERENCE_NODE") or shutil.which("node")
    if not node:
        raise ValueError("Node.js is required for Project3D validation")
    result = subprocess.run(
        [
            node,
            str(Path(__file__).with_name("project-3d-cli.mjs")),
            command,
            str(project),
        ],
        cwd=PACKAGE_ROOT,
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


def _source_path(work, value: str) -> Path:
    path = work.path(value)
    if not path.is_file():
        raise ValueError("Choose an existing source file in the workspace")
    return path


def register_kernel_tools(mcp, work):
    def run(*args, report=None):
        node = os.environ.get("REFERENCE_NODE") or shutil.which("node")
        if not node:
            raise ValueError("Node.js is required for AnimWeaver")
        result = subprocess.run(
            [node, str(PACKAGE_ROOT / "reference-materials.mjs"), *map(str, args)],
            cwd=work.root,
            env={
                **os.environ,
                "ANIMWEAVER_SCENE_STORE": str(work.store),
                "ANIMWEAVER_ASSET_ROOT": str(work.root),
            },
            capture_output=True,
            encoding="utf-8",
        )
        if result.returncode:
            raise ValueError(result.stderr.strip() or "AnimWeaver operation failed")
        if report is not None:
            return json.loads(report.read_text(encoding="utf-8"))
        data = json.loads(result.stdout)
        for key in ("entry", "directory", "blend", "glb"):
            if key in data:
                data[key] = work.rel(Path(data[key]))
        return data

    def destination(output):
        path = work.path(output)
        if path.is_relative_to(work.store):
            raise ValueError("Create the production outside the material store")
        return path

    def asset_options(source, asset_root):
        if asset_root is None:
            return ()
        if source is None or source.suffix.lower() not in (".gltf", ".glb"):
            raise ValueError("asset_root requires a GLB or glTF source")
        folder = work.path(asset_root)
        if (
            not asset_root.strip()
            or not folder.is_dir()
            or not source.is_relative_to(folder)
        ):
            raise ValueError(
                "asset_root must be a workspace folder containing the source"
            )
        return ("--asset-root", folder)

    @mcp.tool()
    def animation_runtime() -> dict:
        """Check local Python, portrait dependencies, model files, Blender, FFmpeg and Chromium."""
        return run("doctor")

    @mcp.tool()
    def inspect_animation_asset(path: str, asset_root: str | None = None) -> dict:
        """Inspect a workspace .blend, GLB/glTF, wardrobe cut NPZ or staged 3D production.

        For glTF dependencies in sibling folders, set asset_root to their shared workspace folder.
        """
        source = work.path(path)
        return run("inspect", source, *asset_options(source, asset_root))

    @mcp.tool()
    def build_portrait(
        source: str, output: str, budget: float = 300, require_dense: bool = False
    ) -> dict:
        """Fit a three-column portrait sheet with the configured lab. Return a library for assemble_character."""
        folder = destination(output)
        report = run(
            "portrait",
            _source_path(work, source),
            folder,
            "--budget",
            str(budget),
            *(["--require-dense"] if require_dense else []),
            report=folder / "timing.json",
        )
        return {
            "portrait": work.rel(folder / "Portrait.blend"),
            "elapsed": report["elapsed"],
            "warnings": report.get("warnings", []),
            "report": work.rel(folder / "timing.json"),
        }

    @mcp.tool()
    def assemble_character(source: str, parts: str, output: str) -> dict:
        """Combine a rigged .blend and bindings JSON into editable Blender, GLB and Three.js files."""
        return run(
            "assemble",
            _source_path(work, source),
            "--parts",
            _source_path(work, parts),
            "--out",
            destination(output),
        )

    @mcp.tool()
    def init_animation(
        output: str, source: str | None = None, asset_root: str | None = None
    ) -> dict:
        """Create an editable production from a cutout scene ID, scene.json, artwork, GLB or glTF.

        For glTF dependencies in sibling folders, set asset_root to their shared workspace folder.
        """
        args = ["init"]
        asset = None
        if source is not None:
            asset = work.path(source)
            if not asset.is_file() and re.fullmatch(r"[0-9a-f]{24}", source):
                record = work.load(source)
                if record.get("kind") != "cutout_scene":
                    raise ValueError("Expected a cutout scene ID")
                asset = work.path(record["files"]["scene.json"])
            if not asset.is_file():
                raise ValueError("Choose a source file in the workspace")
            args.append(str(asset))
        return run(
            *args, *asset_options(asset, asset_root), "--out", destination(output)
        )

    @mcp.resource("reference-materials://guide/project-3d", mime_type="text/markdown")
    def project_3d_guide() -> str:
        return (PACKAGE_ROOT / "docs" / "KERNEL-GUIDE.md").read_text(encoding="utf-8")

    @mcp.tool()
    def inspect_animweaver_3d_project(path: str) -> dict:
        """Validate a Project3D file and list its source assets, instances and shots."""
        return _node_command("inspect", _source_path(work, path))

    @mcp.tool()
    def normalize_animweaver_3d_project(path: str, output: str) -> dict:
        """Validate Project3D and write deterministic JSON without changing its decisions."""
        source = _source_path(work, path)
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
