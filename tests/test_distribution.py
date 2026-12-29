"""Offline package checks. No network, full-size model or GPU is needed."""

import contextlib
import io
import sys
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


models = module("model_setup", "scripts/models.py")
cli = module("h3_cli_launcher", "engine/run.py")


class TestPackage(TestCase):
    def test_workflows(self):
        files = sorted((ROOT / "workflows").glob("*.json"))
        self.assertEqual(
            [p.name for p in files], ["01-motion-transfer.json", "02-motion-transfer-hq.json"]
        )
        for p in files:
            graph = json.loads(p.read_text())
            nodes = {n["id"]: n for n in graph["nodes"]}
            self.assertEqual(nodes[1]["widgets_values_named"]["image"], "reference.png")
            self.assertEqual(nodes[2]["widgets_values_named"]["file"], "motion.mp4")
            settings = nodes[3]["widgets_values_named"]
            self.assertEqual(
                (settings["steps"], settings["turbo"], settings["attention"]), (8, True, "preview4")
            )
            self.assertIn(settings["frames"], cli.GENERATION_FRAMES)
            if p == files[1]:
                self.assertEqual(nodes[6]["mode"], 2)
                self.assertFalse(nodes[7]["widgets_values_named"]["enable"])
                self.assertEqual(nodes[5]["widgets_values_named"]["steps"], 2)

    def test_manifest(self):
        all_files = models.selected("all")
        basic = models.selected("basic")
        hq = models.selected("hq")
        dit = [p for p in all_files if p.parent.name == "transformer" and p.suffix == ".safetensors"]
        self.assertEqual(dit, [Path("engine/models") / cli.CHECKPOINT_RELATIVE])
        self.assertEqual(all_files[dit[0]]["bytes"], cli.CHECKPOINT_BYTES)
        self.assertEqual(
            set(hq) - set(basic), {p for p, e in all_files.items() if e["role"] == "upscaler"}
        )
        self.assertEqual({e["role"] for p, e in all_files.items() if p not in hq}, {"turbo4", "style"})
        self.assertEqual({e["role"] for e in basic.values()}, {"core", "motion", "turbo8"})
        for e in all_files.values():
            self.assertRegex(e["url"], r"/resolve/[a-f0-9]{40}/")
            self.assertRegex(e["sha256"], r"^[a-f0-9]{64}$")

    def test_launcher(self):
        config, keys = cli.load_config(cli.DEFAULT_CONFIG)
        args = cli.build_parser().parse_args(
            ["--frames", "49", "--turbo", "8", "--lora", "a", "0.3", "--lora", "b", "-0.4"]
        )
        settings = cli.resolve_settings(args, config, keys)
        self.assertEqual([x["weight"] for x in settings["loras"]], [0.3, -0.4, 1.0])
        self.assertEqual((settings["frames"], settings["steps"]), (56, 8))
        args.steps = 4
        with self.assertRaises(cli.LauncherError):
            cli.resolve_settings(args, config, keys)


class TestModelSetup(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.root = self.tmp / "plugin"
        self.root.mkdir()
        override = patch.object(models, "ROOT", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.path = Path("engine/models/Ref2VA/transformer/mock.safetensors")
        self.dest = self.root / self.path
        self.data = b"test weights"
        self.entry = dict(
            bytes=len(self.data),
            sha256=hashlib.sha256(self.data).hexdigest(),
            url="https://huggingface.co/mock/example",
        )

    def test_check_only_lists_missing_files(self):
        before = set(self.tmp.rglob("*"))
        with (
            patch.object(models, "selected", return_value={self.path: self.entry}),
            patch.object(sys, "argv", ["models.py", "--check"]),
            patch.object(models.subprocess, "run") as curl,
            contextlib.redirect_stdout(io.StringIO()) as report,
        ):
            self.assertEqual(models.main(), 1)
            self.assertIn("Missing", report.getvalue())
            curl.assert_not_called()
        self.assertEqual(before, set(self.tmp.rglob("*")))

    def test_no_download_through_external_link(self):
        source = self.tmp / "other-models"
        source.mkdir()
        (self.root / "engine").mkdir()
        (self.root / "engine" / "models").symlink_to(source)
        with patch.object(models.subprocess, "run") as curl:
            with self.assertRaises(ValueError):
                models.download(self.dest, self.entry)
            curl.assert_not_called()
        self.assertFalse(list(source.iterdir()))

    def test_local_links_and_alias(self):
        source = self.tmp / "existing"
        original = source / self.path.relative_to("engine/models")
        original.parent.mkdir(parents=True)
        original.write_bytes(self.data)
        models.link_local(self.path, self.entry, source, None)
        self.assertTrue(self.dest.is_symlink())
        models.alias(True)
        models.alias(False)
        self.assertTrue(models.matches(self.dest, self.entry, True))
        self.assertFalse((source / "FL2VA").exists())

    def test_never_replace_an_existing_directory(self):
        (self.root / "engine/models/FL2VA").mkdir(parents=True)
        (self.root / "engine/models/Ref2VA").mkdir()
        with self.assertRaises(ValueError):
            models.alias(True)
        self.assertFalse((self.root / "engine/models/FL2VA").is_symlink())

    def test_resume_and_publish(self):
        self.dest.parent.mkdir(parents=True)
        part = models.partial_file(self.dest)
        part.write_bytes(self.data[:4])

        def finish(cmd, check):
            self.assertTrue(check)
            self.assertIn("--continue-at", cmd)
            self.assertEqual(Path(cmd[cmd.index("--output") + 1]), part)
            with part.open("ab") as stream:
                stream.write(self.data[4:])

        with patch.object(models.subprocess, "run", side_effect=finish):
            models.download(self.dest, self.entry)
        self.assertFalse(part.exists())
        self.assertEqual(self.dest.read_bytes(), self.data)

    def test_corrupt_payload_does_not_replace_existing_file(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(b"existing")
        part = models.partial_file(self.dest)
        part.write_bytes(b"!" * len(self.data))
        with self.assertRaises(ValueError):
            models.download(self.dest, self.entry)
        part.write_bytes(self.data)
        with self.assertRaises(FileExistsError):
            models.download(self.dest, self.entry)
        self.assertEqual(self.dest.read_bytes(), b"existing")

    def test_partial_symlink_is_rejected(self):
        self.dest.parent.mkdir(parents=True)
        models.partial_file(self.dest).symlink_to(self.tmp / "unrelated")
        with self.assertRaises(ValueError):
            models.download(self.dest, self.entry)
