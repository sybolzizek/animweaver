"""Check the actual MCP server and CLI against the same tool index."""

from contextlib import chdir, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(os.environ.get("ANIMWEAVER_TEST_ROOT", Path(__file__).resolve().parents[1]))


class RuntimeTest(unittest.TestCase):
    def test_setup_keeps_explicit_paths_after_client_changes_directory(self):
        spec = spec_from_file_location(
            "install_mcp", ROOT / "runtime" / "install_mcp.py"
        )
        installer = module_from_spec(spec)
        spec.loader.exec_module(installer)
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            python = Path(".venv") / (
                "Scripts/python.exe" if os.name == "nt" else "bin/python"
            )
            python.parent.mkdir(parents=True)
            python.touch()
            env = {
                "REFERENCE_RUNTIME_DIR": folder,
                "ANIMWEAVER_CONFIG": "runtime.json",
                "ANIMWEAVER_PYTHON": str(python),
                "AW_MOGE": "models/depth.onnx",
            }
            stdout = StringIO()
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(
                    sys,
                    "argv",
                    ["install_mcp.py", "--workspace", ".", "--materials-only"],
                ),
                patch.object(subprocess, "run") as install,
                redirect_stdout(stdout),
            ):
                installer.main()
            install.assert_called_once()
            entry = json.loads(stdout.getvalue())["mcpServers"]["reference-materials"]
            self.assertEqual(entry["command"], str(python.absolute()))
            self.assertEqual(entry["args"][0], str(ROOT.resolve() / "server.py"))
            for key in ("ANIMWEAVER_CONFIG", "ANIMWEAVER_PYTHON", "AW_MOGE"):
                self.assertEqual(entry["env"][key], str(Path(env[key]).absolute()))

    def test_portrait_probe_under_shallow_install_without_dependencies(self):
        # Exercise the installed path layout without writing at filesystem root.
        probe = """
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import sys
spec = spec_from_file_location('portrait', sys.argv[1])
module = module_from_spec(spec)
module.__file__ = str(Path(Path.cwd().anchor) / 'operators/portrait_run/run.py')
spec.loader.exec_module(module)
module.check_runtime()
"""
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "model.onnx"
            model.touch()
            lab = Path(folder) / "missing"
            result = subprocess.check_output(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-c",
                    probe,
                    str(ROOT / "operators/portrait_run/run.py"),
                ],
                env={**os.environ, "ANIMWEAVER_LAB": str(lab), "AW_MOGE": str(model)},
                cwd=folder,
            )
            report = json.loads(result)
            self.assertEqual(Path(report["lab"]), lab.resolve())
            self.assertTrue(report["dense_models"][str(model)])
            self.assertIn("lab", report["portrait_errors"])


class EntryTest(unittest.IsolatedAsyncioTestCase):
    async def test_multipart_gltf_requires_an_enclosing_workspace_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace"
            models = workspace / "actor" / "models"
            buffers = workspace / "actor" / "buffers"
            models.mkdir(parents=True)
            buffers.mkdir()
            triangle = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
            (buffers / "mesh.bin").write_bytes(triangle)
            document = {
                "asset": {"version": "2.0"},
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                "accessors": [
                    {
                        "bufferView": 0,
                        "componentType": 5126,
                        "count": 3,
                        "type": "VEC3",
                        "min": [0, 0, 0],
                        "max": [1, 1, 0],
                    }
                ],
                "bufferViews": [{"buffer": 0, "byteLength": len(triangle)}],
                "buffers": [
                    {"uri": "../buffers/mesh.bin", "byteLength": len(triangle)}
                ],
            }
            source = "actor/models/scene.gltf"
            (workspace / source).write_text(json.dumps(document))
            params = StdioServerParameters(
                command=sys.executable,
                args=[str(ROOT / "server.py"), "--workspace", str(workspace)],
                env={"ANIMWEAVER_CONFIG": str(workspace / "runtime.json")},
            )
            async with (
                stdio_client(params) as streams,
                ClientSession(*streams) as client,
            ):
                await client.initialize()
                for options in [
                    {},
                    {"asset_root": ""},
                    {"asset_root": ".."},
                    {"asset_root": "actor/buffers"},
                    {"asset_root": source},
                ]:
                    blocked = await client.call_tool(
                        "init_animation",
                        {"output": "blocked", "source": source, **options},
                    )
                    self.assertTrue(blocked.isError, str(blocked.content))
                    self.assertFalse((workspace / "blocked").exists())
                info = await client.call_tool(
                    "inspect_animation_asset", {"path": source, "asset_root": "actor"}
                )
                self.assertFalse(info.isError, str(info.content))
                self.assertEqual(
                    json.loads(info.content[0].text)["source"], "models/scene.gltf"
                )
                result = await client.call_tool(
                    "init_animation",
                    {"output": "shot", "source": source, "asset_root": "actor"},
                )
                self.assertFalse(result.isError, str(result.content))
                self.assertEqual(
                    (workspace / "shot/assets/buffers/mesh.bin").read_bytes(), triangle
                )
                self.assertEqual(
                    (workspace / "shot/assets/models/scene.gltf").read_bytes(),
                    (workspace / source).read_bytes(),
                )
                (Path(directory) / "escape.bin").write_bytes(triangle)
                document["buffers"][0]["uri"] = "../../../escape.bin"
                (workspace / source).write_text(json.dumps(document))
                escaped = await client.call_tool(
                    "init_animation",
                    {"output": "escaped", "source": source, "asset_root": "."},
                )
                self.assertTrue(escaped.isError)
                self.assertFalse((workspace / "escaped").exists())

    @unittest.skipUnless(os.getenv("ANIMWEAVER_BLENDER"), "needs Blender")
    async def test_character_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            subprocess.run(
                [
                    os.environ["ANIMWEAVER_BLENDER"],
                    "--background",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(Path(__file__).with_name("check_character_flow.py")),
                    "--",
                    directory,
                ],
                stdout=subprocess.PIPE,
                check=True,
                timeout=90,
            )
            params = StdioServerParameters(
                command=sys.executable,
                args=[str(ROOT / "server.py"), "--workspace", directory],
                env={"ANIMWEAVER_BLENDER": os.environ["ANIMWEAVER_BLENDER"]},
            )
            async with (
                stdio_client(params) as streams,
                ClientSession(*streams) as client,
            ):
                await client.initialize()

                async def call(name, **options):
                    response = await client.call_tool(name, options)
                    self.assertFalse(response.isError, str(response.content))
                    return json.loads(response.content[0].text)

                actor = await call("animation_tools", area="body")
                brief = await call("animation_tools", area="body", brief=True)
                self.assertEqual(brief, {"root": actor["root"], "area": "body", **actor["start"]})
                inspected = await call("inspect_animation_asset", path="body.blend")
                self.assertTrue(
                    any(
                        o["name"] == actor["bindings"]["body"]
                        for o in inspected["objects"]
                    )
                )
                (folder / "衣服.json").write_text(json.dumps(actor["bindings"]))
                result = await call(
                    "assemble_character",
                    source="body.blend",
                    parts="衣服.json",
                    output="角色",
                )
                for key in ("entry", "blend", "glb"):
                    self.assertFalse(Path(result[key]).is_absolute())
                    self.assertTrue((folder / result[key]).is_file())
                shot = await call("inspect_animation_asset", path=result["directory"])
                self.assertEqual(shot["shots"][0]["fps"], 24)
                self.assertEqual(
                    {p["part"] for p in shot["parts"]},
                    {"body", "groom", "face", "shirt", "trim"},
                )
                for path in ("../outside.blend", "nonexistent.glb"):
                    failed = await client.call_tool(
                        "inspect_animation_asset", {"path": path}
                    )
                    self.assertTrue(failed.isError)

    async def test_discovery_and_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = str(Path(directory) / "fresh workspace")
            params = StdioServerParameters(
                command=sys.executable,
                args=[str(ROOT / "server.py"), "--workspace", directory],
            )
            async with (
                stdio_client(params) as streams,
                ClientSession(*streams) as client,
            ):
                await client.initialize()
                names = {tool.name for tool in (await client.list_tools()).tools}
                index = await client.call_tool("animation_tools", {})
                cli = subprocess.check_output(
                    [
                        shutil.which("node"),
                        str(ROOT / "reference-materials.mjs"),
                        "tools",
                    ]
                )
                self.assertEqual(json.loads(index.content[0].text), json.loads(cli))
                report = await client.call_tool("inspect_animweaver_kernel", {})
                for module in json.loads(report.content[0].text)["modules"]:
                    for path in module["module"].split(" + "):
                        self.assertTrue((ROOT / path).is_file(), path)
                declared = {"animation_tools"}
                resources = set()
                for key in json.loads(cli)["areas"]:
                    response = await client.call_tool("animation_tools", {"area": key})
                    route = json.loads(response.content[0].text)
                    declared.update(route.get("mcp", []))
                    resources.update(route.get("resources", []))
                    for path in route["guides"] + route["modules"]:
                        self.assertTrue((ROOT / path).exists(), path)
                self.assertEqual(names, declared)
                published = (await client.list_resources()).resources
                self.assertEqual(resources, {str(r.uri) for r in published})
                for resource in published:
                    result = await client.read_resource(resource.uri)
                    self.assertTrue(result.contents[0].text.strip(), str(resource.uri))
                response = await client.call_tool("init_animation", {"output": "场景"})
                self.assertFalse(response.isError, str(response.content))
                entry = json.loads(response.content[0].text)["entry"]
                self.assertTrue((Path(directory) / entry).is_file())
                duplicate = await client.call_tool("init_animation", {"output": "场景"})
                self.assertTrue(duplicate.isError)
                from test_render_flow import Materials, scene

                material = scene(Materials(Path(directory)))
                project = await client.call_tool(
                    "init_animation", {"output": "复合镜头", "source": material["id"]}
                )
                self.assertFalse(project.isError, str(project.content))
                self.assertTrue((Path(directory) / "复合镜头" / "bg.png").is_file())
