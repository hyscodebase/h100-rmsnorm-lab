"""Prepare the reviewed immutable three-way registration and source pin."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CURRENT_C_PUBLICATION_REVISION = "2e785a79f2ed131354838d0a4a20355c879f88e7"
sys.path.insert(0, str(ROOT / "experiments/packing-three-way-2048-replication"))
import design
import preparation


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True, timeout=30).stdout.strip()


def git_bytes(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, timeout=30).stdout


def main_revision():
    branch = git("branch", "--show-current")
    if branch != "main":
        raise ValueError("Registration must begin from the published main branch")
    revision = git("rev-parse", "HEAD")
    remotes = git("branch", "-r", "--contains", revision)
    if "origin/main" not in remotes.splitlines():
        raise ValueError("Registration inputs must be present on origin/main")
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                    CURRENT_C_PUBLICATION_REVISION, revision], check=True,
                   capture_output=True, timeout=30)
    protected = (*preparation.CONTROL_NAMES, "experiments/packing-three-way-2048-replication/design.json",
                 "results/packing-three-way-2048-replication/SOURCE_PIN.json")
    if git("status", "--porcelain", "--", *protected):
        raise ValueError("Registration controller/plan files have local modifications")
    return revision


def registration_from_main(plan, revision):
    selection_evidence = plan.get("selection_evidence")
    if not isinstance(selection_evidence, list) or len(selection_evidence) != 1:
        raise ValueError("The completed prior 2048-row cohort must be the sole selection evidence")
    for item in selection_evidence:
        path = item["path"]
        selected = (ROOT / path).read_bytes()
        published = git_bytes("cat-file", "blob", item["publication_revision"] + ":" + path)
        summary = json.loads(selected)
        if (sha(selected) != item["sha256"] or selected != published
                or summary.get("study_id") != item["expected_study_id"]
                or summary.get("dataset_state") != "complete"
                or summary.get("successful_timing_units") != item["successful_timing_units"]
                or summary.get("observed_admitted_periods") != item["observed_admitted_periods"]):
            raise ValueError("The published prior 2048-row selection evidence differs")
        subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                        item["publication_revision"], revision], check=True,
                       capture_output=True, timeout=30)
    parent_path = "results/packing-current-c-rows/summary.json"
    parent = (ROOT / parent_path).read_bytes()
    parent_obj = json.loads(parent)
    if (parent_obj.get("dataset_state") != "complete" or parent_obj.get("registered") is not True
            or parent_obj.get("successful_timing_units") != 18
            or parent_obj.get("observed_admitted_periods") != 144):
        raise ValueError("Published current-C parent is not the closed 18/144 cohort")
    parent_revision = CURRENT_C_PUBLICATION_REVISION
    retained = preparation.published_blobs(
        ROOT, parent_revision, parent_obj.get("inputs_sha256", {}))
    for relative, raw in retained.items():
        if sha(raw) != parent_obj["inputs_sha256"][relative]:
            raise ValueError("Retained current-C input differs from its published SHA256: " + relative)
    parent_publication = git_bytes("cat-file", "blob", parent_revision + ":" + parent_path)
    preparation.validate_parent_summary_bytes(parent, sha(parent), parent_publication, retained)
    qualifications = {}
    for kind, folder in (("four_physical", "current-four-physical-qualification"),
                         ("two_physical", "current-two-physical-qualification")):
        base = ROOT / "results" / folder
        summary_bytes = (base / "summary.json").read_bytes()
        pin_bytes = (base / "SOURCE_PIN.json").read_bytes()
        manifest_bytes = (base / "BUILD_MANIFEST.json").read_bytes()
        summary, pin, manifest = map(json.loads, (summary_bytes, pin_bytes, manifest_bytes))
        expected = preparation.EXPECTED_QUALIFICATIONS[kind]
        if (summary.get("dataset_state") != "complete" or summary.get("qualification_passed") is not True
                or summary.get("performance_collection") is not False
                or summary.get("unit_outcomes") != {"qualified": 16}
                or pin.get("qualification_revision") != expected["qualification_revision"]
                or manifest.get("extension", {}).get("sha256") != preparation.EXTENSION_SHA256):
            raise ValueError("Published " + kind + " package is not the expected complete positive qualification")
        qualifications[kind] = {
            "summary_path": "results/" + folder + "/summary.json",
            "summary_sha256": sha(summary_bytes), "summary_publication_revision": revision,
            "pin_path": "results/" + folder + "/SOURCE_PIN.json",
            "pin_sha256": sha(pin_bytes), "pin_publication_revision": revision,
            "manifest_path": "results/" + folder + "/BUILD_MANIFEST.json",
            "manifest_sha256": sha(manifest_bytes),
            "extension_sha256": manifest["extension"]["sha256"],
            "device_uuid": manifest["gpu"]["uuid"], "driver": manifest["gpu"]["driver"],
        }
        pin_object = json.loads(pin_bytes)
        controller_bytes = {
            relative: git_bytes("cat-file", "blob", expected["qualification_revision"] + ":" + relative)
            for relative in pin_object.get("controller", {})
        }
        binding = qualifications[kind]
        expected_package = dict(
            summary_sha256=binding["summary_sha256"], pin_sha256=binding["pin_sha256"],
            manifest_sha256=binding["manifest_sha256"], extension_sha256=binding["extension_sha256"],
            summary_publication_revision=revision, pin_publication_revision=revision,
            device_uuid=binding["device_uuid"], driver=binding["driver"])
        if (git_bytes("cat-file", "blob", revision + ":" + binding["summary_path"]) != summary_bytes
                or git_bytes("cat-file", "blob", revision + ":" + binding["pin_path"]) != pin_bytes
                or git_bytes("cat-file", "blob", revision + ":" + binding["manifest_path"]) != manifest_bytes):
            raise ValueError("A qualification package differs from its published Git object")
        preparation.validate_qualification_metadata(
            kind, expected_package, json.loads(summary_bytes), pin_object,
            json.loads(manifest_bytes), controller_bytes)
    preparation.qualified_source_hashes(ROOT)
    return {
        "issue_url": "https://github.com/hyscodebase/h100-rmsnorm-lab/issues/155",
        "selection_evidence": selection_evidence,
        "preceding_current_c": {
            "path": parent_path, "publication_revision": parent_revision, "sha256": sha(parent),
            "complete_units_required": 18, "complete_periods_required": 144,
        },
        "qualifications": qualifications,
        "three_way_source_pin": {
            "path": "results/packing-three-way-2048-replication/SOURCE_PIN.json",
            "sha256": None, "publication_revision": None,
        },
        "pilot_record_path": "results/packing-three-way-2048-replication/pilot/record.json",
        "timing_pin_path": "results/packing-three-way-2048-replication/TIMING_PIN.json",
    }


def prepare_registration():
    revision = main_revision()
    path = ROOT / "experiments/packing-three-way-2048-replication/design.json"
    plan = json.loads(path.read_bytes())
    if (type(plan.get("registered")) is not bool
            or plan.get("phase") != ("registered_runtime" if plan["registered"] else "prospective_design_only")):
        raise ValueError("Registration state and phase must be a valid current plan")
    # Rebuild all publication bindings from current main so merged controller
    # changes can receive a fresh source pin without hand-editing old hashes.
    plan["registered"] = True
    plan["phase"] = "registered_runtime"
    plan["registration"] = registration_from_main(plan, revision)
    design.validate(plan)
    controller = {}
    for relative in preparation.CONTROL_NAMES:
        raw = (ROOT / relative).read_bytes()
        if git_bytes("cat-file", "blob", "HEAD:" + relative) != raw:
            raise ValueError("A controller source is not yet published on main: " + relative)
        controller[relative] = sha(raw)
    pin = {
        "schema_version": 1, "study_id": plan["study_id"],
        "plan_sha256": sha(canonical(preparation._normalized_plan(plan))),
        "controller": dict(sorted(controller.items())),
        "preceding_current_c": plan["registration"]["preceding_current_c"],
        "selection_evidence": plan["registration"]["selection_evidence"],
        "qualifications": plan["registration"]["qualifications"],
    }
    pin_path = ROOT / plan["registration"]["three_way_source_pin"]["path"]
    pin_path.parent.mkdir(parents=True, exist_ok=True)
    pin_bytes = canonical(pin) + b"\n"
    pin_path.write_bytes(pin_bytes)
    plan["registration"]["three_way_source_pin"]["sha256"] = sha(pin_bytes)
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    return dict(status="source-pin-prepared", base_revision=revision,
                source_pin_sha256=sha(pin_bytes), controller_count=len(controller),
                next_step="commit SOURCE_PIN.json and design.json, then bind that commit SHA")


def bind_publication(revision):
    path = ROOT / "experiments/packing-three-way-2048-replication/design.json"
    plan = json.loads(path.read_bytes())
    source_pin = plan.get("registration", {}).get("three_way_source_pin", {})
    pin_path = source_pin.get("path")
    if not pin_path or source_pin.get("sha256") is None:
        raise ValueError("Create and commit the initial source pin before binding its publication")
    if len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
        raise ValueError("Source-pin publication must be a full lowercase Git commit SHA")
    pin_bytes = (ROOT / pin_path).read_bytes()
    published = git_bytes("cat-file", "blob", revision + ":" + pin_path)
    if published != pin_bytes:
        raise ValueError("Named commit does not contain the exact current source pin")
    source_pin["publication_revision"] = revision
    plan["registration"]["three_way_source_pin"] = source_pin
    design.validate(plan)
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    return dict(status="source-pin-publication-bound", publication_revision=revision,
                source_pin_sha256=sha(pin_bytes),
                normalized_plan_sha256=sha(canonical(preparation._normalized_plan(plan))))


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    bind = sub.add_parser("bind-publication")
    bind.add_argument("revision")
    args = parser.parse_args(argv)
    result = prepare_registration() if args.command == "prepare" else bind_publication(args.revision)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
