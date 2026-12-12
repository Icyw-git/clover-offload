"""Offline integration checks on the five original dllm.cpp files we modify."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from zipfile import ZipFile

import stage_patch


FIXTURES = Path(__file__).parent / "fixtures"


class UpstreamPatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads((FIXTURES / "upstream.json").read_text())
        cls.commit = manifest["commit"]
        cls.files = {}
        with ZipFile(FIXTURES / "dllm-src.zip") as src:
            for path, sha in manifest["blobs"].items():
                data = src.read(path)
                obj = f"blob {len(data)}\0".encode() + data
                if hashlib.sha1(obj).hexdigest() != sha:
                    raise ValueError(f"Source fixture differs from upstream: {path}")
                cls.files[path] = data

    def check_patch(self, cpu_control):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        before = {p: self.files[p] for p in stage_patch.paths(cpu_control)}
        preview = root / "preview"
        stage_patch.render(before, preview, self.commit, cpu_control)
        name = "dllm-control.patch" if cpu_control else "dllm-stage.patch"
        patch = preview / name
        self.assertEqual(patch.read_bytes(), (FIXTURES.parents[1] / "patches" / name).read_bytes())

        body = (preview / stage_patch.STEP).read_text(encoding="utf-8")
        events = [
            "control.draft(",
            "llama_set_causal_attn(ctx, false)",
            "llama_set_causal_attn(ctx, true)",
            "checkpoint();",
            "restore(ctx, state, pos);",
            "control.verify();",
            "const bool device_selected = self_decode(",
            "control.accept(",
            "if (n + 1 < width)",
            "common_self_decode(ctx, { block.begin()",
            "control.commit();",
        ]
        offset = body.index("control.draft(")
        for event in events:
            offset = body.index(event, offset) + len(event)

        if not shutil.which("git"):
            self.skipTest("Git needed to apply patches")
        work = root / "upstream"
        for path, data in self.files.items():
            target = work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        cmd = ["git", "-C", str(work), "apply", "--no-index", "--whitespace=error"]
        subprocess.run([*cmd, "--check", str(patch)], check=True)
        subprocess.run([*cmd, str(patch)], check=True)
        for target in preview.rglob("*"):
            if target.is_file() and target.parent != preview:
                actual = work / target.relative_to(preview)
                self.assertEqual(
                    actual.read_text(encoding="utf-8"), target.read_text(encoding="utf-8")
                )
        if cpu_control:
            for path in (stage_patch.CPU, stage_patch.CMAKE):
                self.assertEqual((work / path).read_bytes(), self.files[path])

    def test_cpu_control(self):
        self.check_patch(True)

    def test_cuda_staging(self):
        self.check_patch(False)
