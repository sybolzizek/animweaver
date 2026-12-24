"""Check the actual MCP server and CLI against the same tool index."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(os.environ.get("ANIMWEAVER_TEST_ROOT", Path(__file__).resolve().parents[1]))


class EntryTest(unittest.IsolatedAsyncioTestCase):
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
                self.assertEqual(
                    resources,
                    {str(r.uri) for r in (await client.list_resources()).resources},
                )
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
