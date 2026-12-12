"""Offline integration checks on the seven original dllm.cpp files we modify."""

from contextlib import redirect_stdout
import io
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from clover_offload.runtime import stage_patch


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
            "kv.visit(ctx, control);",
            "llama_set_n_expert_used(ctx, control.draft_k());",
            "llama_set_causal_attn(ctx, false)",
            "llama_set_causal_attn(ctx, true)",
            "checkpoint();",
            "restore(ctx, state, pos);",
            "control.verify();",
            "kv.visit(ctx, control);",
            "llama_set_n_expert_used(ctx, opt.verify_experts);",
            "common_self_decode(ctx, part, pos + begin, true);",
            "control.verify_chunks(",
            "const bool device_selected = self_decode(",
            "control.accept(",
            "if (n + 1 < control.verify_end())",
            "restore(ctx, state, pos);",
            "kv.visit(ctx, control);",
            "common_self_decode(ctx, { block.begin()",
            "control.commit();",
            "kv.visit(ctx, control);",
        ]
        offset = body.index("control.draft(")
        for event in events:
            offset = body.index(event, offset) + len(event)

        runner = (preview / stage_patch.RUNNER).read_text(encoding="utf-8")
        self.assertIn("--clover-control-check", runner)
        self.assertIn("control.ar(pos);", runner)
        self.assertIn("committed_prefix", runner)
        self.assertIn("CLOVER_VERIFY_CHUNK", runner)
        self.assertIn("CLOVER_DRAFT_K", runner)
        self.assertIn("verify_experts != 8", runner)
        self.assertEqual(body.count("llama_set_n_expert_used("), 2)
        self.assertIn("control.stats().rows", runner)
        self.assertIn("global_row < 0 ? row : global_row", body)
        self.assertIn("if (begin) kv.visit(ctx, control);", body)
        self.assertIn("clover::KvProbe kv(", runner)
        self.assertIn("hinted_bytes", runner)
        self.assertEqual(runner.count("kv.visit(ctx, control);"), 2)
        if cpu_control:
            self.assertNotIn("clover_set_stage", patch.read_text(encoding="utf-8"))
        else:
            self.assertIn("step_opt, &penalties, control, kv", runner)
            self.assertLess(
                runner.index("Session::step_width"), runner.index("common_self_spec_step(")
            )
            self.assertLess(
                runner.index("common_self_spec_step("), runner.index("Session::end_step")
            )
            self.assertIn("history.choose(s.chunks)", patch.read_text(encoding="utf-8"))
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

    def test_commit_audit_preserves_original_decoder(self):
        def git(cmd, **kwargs):
            if cmd[-1] == "HEAD":
                return self.commit
            revision, path = cmd[-1].split(":", 1)
            self.assertEqual(revision, self.commit)
            data = self.files[path]
            return data.decode() if kwargs.get("text") else data

        with patch.object(stage_patch.subprocess, "check_output", side_effect=git), redirect_stdout(
            io.StringIO()
        ):
            root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "preview"
            stage_patch.preview(Path("source"), root)
            self.assertEqual((root / "revision.txt").read_text().strip(), self.commit)
        runner = self.files[stage_patch.RUNNER].decode()
        with self.assertRaises(ValueError):
            stage_patch.check_hooks(
                runner.replace("common_self_spec_step", "removed"),
                self.files[stage_patch.CPU].decode(),
            )

    def test_missing_replay_anchor(self):
        body = self.files[stage_patch.STEP].decode()
        with self.assertRaises(ValueError):
            stage_patch.patch_step(
                body.replace("common_self_decode(ctx, { block.begin()", "removed(")
            )
