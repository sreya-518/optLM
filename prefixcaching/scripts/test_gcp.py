"""Check generated cloud commands without contacting GCP."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class GCPTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.script = scripts / "gcp.sh"
        shutil.copyfile(Path(__file__).with_name("gcp.sh"), self.script)
        self.log = self.root / "commands.jsonl"
        stub = self.root / "gcloud"
        stub.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
with open(os.environ["COMMAND_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
args = " ".join(sys.argv[1:])
if os.environ.get("FAIL_LIST") and "routers list" in args:
    print("permission denied", file=sys.stderr)
    sys.exit(1)
if os.environ.get("EXISTING_VM") and "instances list" in args:
    print(os.environ.get("VM_ZONE", os.environ["GCP_ZONE"]))
elif "instances list" in args and os.path.exists(os.environ["VM_STATE"]):
    with open(os.environ["VM_STATE"]) as state:
        print(state.read())
if os.environ.get("EXISTING_NETWORK") and "list" in sys.argv and "instances" not in sys.argv:
    print("nat-c")
if "instances create" in args:
    zone = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--zone="))
    if os.environ.get("CREATE_ERROR"):
        print(os.environ["CREATE_ERROR"], file=sys.stderr)
        sys.exit(1)
    if (os.environ.get("FAIL_ALL_CAPACITY") or zone in os.environ.get("FAIL_ZONES", "").split()
            or (os.environ.get("FAIL_SPOT") and "--provisioning-model=SPOT" in sys.argv)):
        print("ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS resource_availability", file=sys.stderr)
        sys.exit(1)
    with open(os.environ["VM_STATE"], "w") as state:
        state.write(zone)
''')
        stub.chmod(0o755)
        self.env = {**os.environ, "PATH": str(self.root) + os.pathsep + os.environ["PATH"],
                    "COMMAND_LOG": str(self.log), "VM_STATE": str(self.root / "vm-zone"),
                    "GCP_PROJECT_ID": "my-test-project",
                    "GCP_ZONE": "us-west4-a"}
        for name in ("EXISTING_VM", "EXISTING_NETWORK", "FAIL_LIST", "VM_ZONE",
                     "FAIL_ALL_CAPACITY", "FAIL_ZONES", "CREATE_ERROR", "FAIL_SPOT", "GCP_VM_NAME"):
            self.env.pop(name, None)

    def run_script(self, action):
        result = subprocess.run(["bash", str(self.script), action], env=self.env,
                                text=True, capture_output=True, cwd=self.root)
        commands = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return result, commands

    def test_create_uses_explicit_project_and_four_hour_stop(self):
        result, commands = self.run_script("create")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all(command[0] == "--project=my-test-project" for command in commands))
        create = next(command for command in commands if "instances" in command and "create" in command)
        for flag in ("--no-address", "--machine-type=g2-standard-8", "--max-run-duration=4h",
                     "--instance-termination-action=STOP", "--provisioning-model=SPOT"):
            self.assertIn(flag, create)
        self.assertFalse(any("delete" in command or "login" in command for command in commands))
        nat_list = next(command for command in commands if "nats" in command and "list" in command)
        self.assertFalse(any(flag.startswith("--filter") for flag in nat_list))

    def test_reuses_existing_network_resources(self):
        self.env["EXISTING_NETWORK"] = "1"
        result, commands = self.run_script("create")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sum("create" in command for command in commands), 1)

    def test_permission_failure_does_not_create_vm(self):
        self.env["FAIL_LIST"] = "1"
        result, commands = self.run_script("create")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("permission denied", result.stderr)
        self.assertFalse(any("instances" in command and "create" in command for command in commands))

    def test_existing_vm_is_preserved(self):
        self.env["EXISTING_VM"] = "1"
        result, commands = self.run_script("create")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("create" in command for command in commands))

    def test_missing_project_and_unknown_action_make_no_requests(self):
        self.env.pop("GCP_PROJECT_ID")
        for action in ("stop", "delete"):
            result, commands = self.run_script(action)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(commands, [])

    def test_dotenv_and_zone_apply_without_global_configuration(self):
        self.env["EXISTING_VM"] = "1"
        (self.root / ".env").write_text("GCP_PROJECT_ID=dotenv-project\nGCP_ZONE=us-central1-a\n")
        result, commands = self.run_script("stop")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(commands[-1], ["--project=dotenv-project", "compute", "instances", "stop",
                                       "optlm", "--zone=us-central1-a"])

    def test_tunnel_binds_only_to_localhost(self):
        self.env["EXISTING_VM"] = "1"
        result, commands = self.run_script("tunnel")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--tunnel-through-iap", commands[-1])
        self.assertIn("127.0.0.1:8000:127.0.0.1:8000", commands[-1])
        self.assertIn("ExitOnForwardFailure=yes", commands[-1])

    def test_capacity_failure_falls_back_and_stop_discovers_winning_zone(self):
        self.env["FAIL_ZONES"] = "us-west4-a"
        result, commands = self.run_script("create")
        self.assertEqual(result.returncode, 0, result.stderr)
        attempts = [c for c in commands if "instances" in c and "create" in c]
        self.assertEqual([next(a for a in c if a.startswith("--zone=")) for c in attempts],
                         ["--zone=us-west4-a", "--zone=us-west4-c"])
        self.assertEqual(sum("routers" in c and "nats" not in c and "list" in c for c in commands), 1)
        result, commands = self.run_script("stop")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--zone=us-west4-c", commands[-1])

    def test_other_regions_prepare_their_own_nat(self):
        self.env["FAIL_ZONES"] = "us-west4-a us-west4-c"
        result, commands = self.run_script("create")
        self.assertEqual(result.returncode, 0, result.stderr)
        nat_creates = [c for c in commands if "nats" in c and "create" in c]
        self.assertEqual(len(nat_creates), 2)
        self.assertTrue(any("--region=us-central1" in c for c in nat_creates))

    def test_global_quota_and_creation_permission_errors_do_not_retry(self):
        for error in ("Quota GPUS_ALL_REGIONS exceeded", "PERMISSION_DENIED"):
            with self.subTest(error=error):
                self.log.unlink(missing_ok=True)
                self.env["CREATE_ERROR"] = error
                result, commands = self.run_script("create")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(sum("instances" in c and "create" in c for c in commands), 1)

    def test_all_zones_exhausted_returns_failure_without_duplicate_attempts(self):
        self.env["FAIL_ALL_CAPACITY"] = "1"
        result, commands = self.run_script("create")
        self.assertNotEqual(result.returncode, 0)
        attempts = [(next(a for a in c if a.startswith("--zone=")),
                     next(a for a in c if a.startswith("--provisioning-model=")))
                    for c in commands if "instances" in c and "create" in c]
        self.assertEqual(len(attempts), 24)
        self.assertEqual(len(attempts), len(set(attempts)))
        self.assertTrue(all(model.endswith("=SPOT") for _, model in attempts[:12]))
        self.assertTrue(all(model.endswith("=STANDARD") for _, model in attempts[12:]))

    def test_standard_only_after_all_spot_zones_fail_and_nat_is_reused(self):
        self.env["FAIL_SPOT"] = "1"
        result, commands = self.run_script("create")
        self.assertEqual(result.returncode, 0, result.stderr)
        attempts = [c for c in commands if "instances" in c and "create" in c]
        self.assertEqual(len(attempts), 13)
        self.assertTrue(all("--provisioning-model=SPOT" in c for c in attempts[:12]))
        self.assertIn("--provisioning-model=STANDARD", attempts[-1])
        self.assertIn("--zone=us-west4-a", attempts[-1])
        self.assertEqual(sum("nats" in c and "create" in c for c in commands), 5)
        self.assertTrue(all("--instance-termination-action=STOP" in c and "--max-run-duration=4h" in c
                            for c in attempts))

    def test_zone_reports_existing_vm_location(self):
        self.env.update(EXISTING_VM="1", VM_ZONE="us-east1-b")
        result, _ = self.run_script("zone")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "us-east1-b")

    def test_migrated_vm_can_be_selected_without_changing_original(self):
        self.env.update(EXISTING_VM="1", VM_ZONE="us-west1-a", GCP_VM_NAME="optlm-migrated")
        result, commands = self.run_script("stop")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("name=optlm-migrated", " ".join(commands[0]))
        self.assertIn("optlm-migrated", commands[-1])
        self.assertIn("--zone=us-west1-a", commands[-1])


if __name__ == "__main__":
    unittest.main()
