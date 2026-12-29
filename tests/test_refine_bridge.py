"""Local CPU-side contract checks for the Comfy video / clean AV split."""

from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
COMFY = Path(os.environ.get("COMFYUI_ROOT", ROOT.parent.parent))
sys.path.insert(0, str(COMFY))
import folder_paths
from comfy.cli_args import args

args.cpu = True

sys.path.insert(0, str(ROOT))
from h3_nodes import refine as plugin


class TestRefineBridge(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        for filename in ("guide.mp4", "first.mp4", "clean.av", "ref.png"):
            (self.directory / filename).touch()
        env = patch.object(folder_paths, "get_temp_directory", return_value=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.node = plugin.H3MetalRefine()
        args = [
            "--prompt=motion_transfer:\nA performer turns.",
            "--width",
            "608",
            "--height",
            "352",
            "--frames",
            "56",
            "--steps",
            "8",
            "--seed",
            "42",
            "--attention",
            "preview4",
            "--turbo",
            "8",
            "--turbo-weight",
            "0.85",
            "--reference",
            str(self.directory / "ref.png"),
            "--lora",
            str(plugin.base.LORAS / plugin.base.MOTION),
            "0.9",
        ]
        for name in plugin.base.extra_loras()[:1]:
            args.extend(["--lora", str(plugin.base.LORAS / name), "0.35"])
        config, keys = plugin.base.launcher.load_config(plugin.base.launcher.DEFAULT_CONFIG)
        settings = plugin.base.launcher.resolve_settings(
            plugin.base.launcher.build_parser().parse_args(args), config, keys
        )
        self.take = plugin.Take(
            settings,
            self.directory / "guide.mp4",
            self.directory / "clean.av",
            self.directory / "first.mp4",
            "aligned",
            "generate",
            0.9,
        )
        self.params = dict(
            take=self.take,
            width=1216,
            height=704,
            upscale="lbh",
            tier=2,
            steps=2,
            sigma=0.28,
            guide_grid="source",
            sampler="euler",
            audio="first_pass",
            extra_prompt="Detailed eyes.",
        )

    def simulate(self, **overrides):
        actual = self.params | overrides

        def resize(command, env, path, bar):
            self.assertEqual(Path(command[2]), self.take.latent)
            self.assertEqual(
                command[-4:], ["--method", actual["upscale"], "--tier", str(actual["tier"])]
            )
            Path(command[3]).touch()

        with (
            patch.object(plugin.base, "run_process", side_effect=resize) as worker,
            patch.object(plugin, "run_engine", return_value=self.take.video) as renderer,
            patch.object(plugin.mm, "unload_all_models"),
            patch.object(plugin.mm, "soft_empty_cache"),
        ):
            self.node.refine(**actual)
            self.assertEqual(worker.call_count, int((actual["width"], actual["height"]) != (608, 352)))
            if not renderer.called:
                return None
            call = renderer.call_args
            self.assertEqual(call.args[2]["H3_GUIDE_MODE"], "aligned")
            self.assertEqual(call.args[0]["seed"], 42)
            self.assertEqual(call.args[0]["scheduler"], "simple")
            self.assertTrue(call.kwargs["remux"])
            return call.args[0], call.args[4], call.args[5]

    def test_source_guide_preserves_adapter_set_and_audio(self):
        cfg, extra, audio = self.simulate()
        self.assertEqual(cfg["loras"], self.take.settings["loras"])
        self.assertTrue(any("8step" in str(item) for item in cfg["loras"]))
        self.assertEqual(extra[-4:], ["--guide-width", "608", "--guide-height", "352"])
        self.assertIn("--guide-clip", extra)
        self.assertEqual(extra[extra.index("--refine-sigma") + 1], "0.28")
        self.assertEqual(audio, self.take.video)
        self.assertTrue(cfg["prompt"].endswith("Detailed eyes."))
        self.assertFalse(self.take.settings["prompt"].endswith("Detailed eyes."))

    def test_full_and_disabled_reference(self):
        _, full, _ = self.simulate(guide_grid="full", take=self.take._replace(audio_mode="guide"))
        self.assertNotIn("--guide-width", full)
        self.assertIn("--guide-clip-audio", full)
        cfg, extra, audio = self.simulate(guide_grid="off", audio="resample")
        self.assertNotIn("--guide-clip", extra)
        self.assertNotIn("motion_transfer:", cfg["prompt"])
        self.assertFalse(any(plugin.base.MOTION in str(x) for x in cfg["loras"]))
        self.assertTrue(any(plugin.base.MOTION in str(x) for x in self.take.settings["loras"]))
        self.assertEqual(len(cfg["loras"]), len(self.take.settings["loras"]) - 1)
        self.assertIsNone(audio)

    def test_zero_steps_and_native_resolution(self):
        cfg, extra, audio = self.simulate(steps=0)
        self.assertEqual(extra[0], "--decode-av")
        self.assertEqual(cfg["reference"], [])
        self.assertFalse(cfg["loras"])
        self.assertEqual(audio, self.take.video)
        self.assertIsNone(self.simulate(width=608, height=352, steps=0))
        _, extra, _ = self.simulate(width=608, height=352)
        self.assertEqual(Path(extra[1]), self.take.latent)

    def test_reject_invalid_conditions(self):
        for overrides in (
            {"width": 1024},
            {"height": 704 + 1},
            {"width": 1344, "height": 800},
            {"steps": -1},
            {"steps": 13},
            {"sigma": 0},
            {"sigma": float("nan")},
            {"extra_prompt": "Invalid\0text"},
            {"take": None},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.node.refine(**(self.params | overrides))
        self.take.latent.unlink()
        with self.assertRaises(ValueError):
            self.node.refine(**self.params)

    def test_interrupt_worker_group(self):
        logfile = self.directory / "interrupt.log"

        def stop():
            if logfile.exists() and logfile.stat().st_size:
                raise plugin.mm.InterruptProcessingException()

        with patch.object(plugin.mm, "throw_exception_if_processing_interrupted", side_effect=stop):
            with self.assertRaises(plugin.mm.InterruptProcessingException):
                plugin.base.run_process(
                    [
                        sys.executable,
                        "-c",
                        "import os,time;print(os.getpid(),flush=True);time.sleep(10)",
                    ],
                    os.environ.copy(),
                    logfile,
                    None,
                )
        with self.assertRaises(ProcessLookupError):
            os.kill(int(logfile.read_text()), 0)


if __name__ == "__main__":
    unittest.main()
