"""Exercise the Hermes entry point without Docker, GPU access, or site configuration."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from spark_ergo.config import REPO_ROOT, load_cluster_config
from spark_ergo.render import EXL3_HERMES_PROFILE


class HermesRecipeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        docker = self.home / "docker"
        docker.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$HOME/calls"\nexit 125\n')
        docker.chmod(0o755)
        self.env = {
            "HOME": str(self.home),
            "PATH": os.pathsep.join((tmp.name, str(Path(sys.executable).parent), os.defpath)),
            "PYTHONDONTWRITEBYTECODE": "1",
            "SPARK_ERGO_DRY_RUN": "1",
            "SPARK_ERGO_NODES": str(REPO_ROOT / "config/nodes.example.json"),
        }

    def launch(self, rank, **env):
        return subprocess.run(
            [str(REPO_ROOT / "scripts/launch-hermes-tp4.sh"), str(rank)],
            env={**self.env, **env}, capture_output=True, text=True, timeout=15,
        )

    def test_rank_commands(self):
        profile = load_cluster_config()["profiles"][EXL3_HERMES_PROFILE]
        self.assertEqual(profile["kv_pool_gib_per_rank"], 9.5)
        self.assertEqual(profile["transport"], "oneshot-ring4")
        for rank in range(4):
            result = self.launch(rank)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = shlex.split(result.stdout)
            self.assertEqual(args[:3], ["docker", "run", "-d"])
            for token in (
                "--pull=never", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
                "--enable-prefix-caching", "--enable-auto-tool-choice",
            ):
                self.assertIn(token, args)
            for flag, value in {
                "--name": f"spark-ergo-r{rank}", "--restart": "no",
                "--node-rank": str(rank), "--kv-cache-memory-bytes": "10200547328",
                "--kv-cache-dtype": "fp8", "--max-model-len": "262144",
                "--max-num-batched-tokens": "8192", "--max-num-seqs": "16",
                "--tool-call-parser": "ergo", "--tool-strict-level": "function",
            }.items():
                self.assertEqual(args[args.index(flag) + 1], value)
            names = args[args.index("--served-model-name") + 1:args.index("--tensor-parallel-size")]
            self.assertEqual(names, ["ergo-1.1t", "GLM-5.3-Flash-EXL3"])
            spec = json.loads(args[args.index("--speculative-config") + 1])
            self.assertEqual((spec["method"], spec["num_speculative_tokens"]), ("dspark", 7))
            graphs = json.loads(args[args.index("--compilation-config") + 1])
            self.assertEqual(graphs["decode_cudagraph_capture_request_sizes"], [1, 2, 4, 8])
            if rank:
                self.assertIn("--headless", args)
                self.assertNotIn("--host", args)
                self.assertNotIn("--port", args)
            else:
                self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
                self.assertEqual(args[args.index("--port") + 1], "8888")
        self.assertFalse((self.home / "calls").exists())
        self.assertFalse((self.home / ".cache").exists())

    def test_bind_override_and_rejections(self):
        result = self.launch(0, SPARK_ERGO_API_HOST="127.0.0.2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--host 127.0.0.2", result.stdout)
        self.assertNotEqual(self.launch(0, SPARK_ERGO_API_HOST="0.0.0.0").returncode, 0)
        self.assertNotEqual(self.launch(4).returncode, 0)
        self.assertNotEqual(self.launch(0, SPARK_ERGO_DRY_RUN="typo").returncode, 0)
        self.assertFalse((self.home / "calls").exists())

    def test_docker_failure_does_not_remove_existing_rank(self):
        result = self.launch(0, SPARK_ERGO_DRY_RUN="0")
        self.assertEqual(result.returncode, 125)
        self.assertEqual((self.home / "calls").read_text().splitlines(), ["run"])
