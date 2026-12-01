"""Offline, local-byte audit and report generator for the four-warp study.

Uses only preserved files and standard-library parsing; does not invoke Git,
SSH, Torch, Triton, CUDA or a GPU. Report outputs are written only when run
without --verify after all registered inputs are present.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import campaign as c
import contract as k

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/current-four-physical-qualification"
POSITIVE = ROOT / "results/current-vllm-rounding-ablation"
NEGATIVE = ROOT / "results/current-vllm-qualification"
NATIVE = ROOT / "results/wait-replay-factorial"
CONFIG = RESULTS / "transport/campaign-config.json"
MATCHED_SEEDS = (6500, 6501)
FRESH_SEEDS = (6900, 6901)
MAP_STAGES = ("after_environment_query", "after_extension_load", "after_all_fixture_passes")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict_json(data):
    def pairs(items):
        result = {}
        for name, value in items:
            if name in result:
                raise ValueError("Duplicate JSON key: " + name)
            result[name] = value
        return result
    def constant(value):
        raise ValueError("Nonfinite JSON literal: " + value)
    def number(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError("Nonfinite JSON number: " + value)
        return parsed
    return json.loads(data, object_pairs_hook=pairs, parse_constant=constant, parse_float=number)


def label(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


class Inputs:
    def __init__(self, root=None):
        self.root = Path(ROOT if root is None else root).resolve()
        self.inventory = {}

    def path(self, path):
        path = Path(path)
        path = path if path.is_absolute() else self.root / path
        require(".." not in path.parts and path.is_relative_to(self.root),
                "Audit evidence must be inside this checkout: " + str(path))
        for ancestor in (path, *path.parents):
            if ancestor == self.root:
                break
            require(not ancestor.is_symlink(), "Symlink audit evidence ancestor: " + str(ancestor))
        return path

    def read(self, path):
        path = self.path(path)
        require(path.is_file() and path.stat().st_size <= c.MAX_ARCHIVE,
                "Missing/nonregular/oversized audit input: " + str(path))
        data = path.read_bytes()
        self.inventory[label(path)] = dict(sha256=k.sha(data), size_bytes=len(data))
        return data

    def json(self, path):
        return strict_json(self.read(path))


def audit_tree(inputs, root):
    root = inputs.path(root)
    require(root.is_dir() and not root.is_symlink(), "Missing/unsafe audit tree: " + str(root))
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Symlink in preserved audit tree: " + str(path))
        if path.is_file():
            inputs.read(path)
        else:
            require(path.is_dir(), "Nonregular preserved audit tree entry: " + str(path))


def historical_config(data):
    """Validate preserved config metadata without accessing its old local paths."""
    config = strict_json(data)
    c.exact_keys(config, ("schema_version", "reviewed", "review_url", "host", "local", "remote", "runtime_environment"), "config")
    require(type(config["schema_version"]) is int and config["schema_version"] == 1
            and config["reviewed"] is True and config["host"] == c.HOST
            and str(config["review_url"]).startswith("https://github.com/hyscodebase/h100-rmsnorm-lab/"),
            "Preserved configuration is not a reviewed traithon-h100 configuration")
    c.exact_keys(config["local"], ("source_pin", "build_manifest", "source_identity", "state_dir", "results_dir"), "local config")
    for name, value in config["local"].items():
        require(Path(c.clean_text(value, "historical local " + name)).is_absolute() and "REPLACE" not in value,
                "Historical local declarations must be explicit absolute paths")
    local = config["local"]
    require(local["state_dir"] != local["results_dir"] and not any(
        Path(local[name]).is_relative_to(Path(local[out]))
        for name in ("source_pin", "build_manifest", "source_identity") for out in ("state_dir", "results_dir")),
        "Historical inputs overlap mutable outputs")
    c.exact_keys(config["remote"], ("lab", "primary_prefix", "cuda_prefix", "upstream_source", "extension",
                                   "source_pin", "build_manifest", "output_dir"), "remote config")
    remote = config["remote"]
    for name, value in remote.items():
        c.remote_path(value, name)
        require("REPLACE" not in value, "Historical remote placeholders are unsupported")
    require(remote["lab"] == c.LAB and remote["primary_prefix"] == c.PRIMARY,
            "Historical lab or primary environment differs")
    output = c.PurePosixPath(remote["output_dir"])
    require(output.is_relative_to(c.DATA / "qualification") and output != c.DATA / "qualification",
            "Historical remote output is not a dedicated qualification child")
    require(c.PurePosixPath(remote["extension"]).name.startswith("_C_stable_libtorch") and remote["extension"].endswith(".so"),
            "Historical stable-LibTorch extension path differs")
    require(config["runtime_environment"] == c.expected_environment(remote), "Historical runtime environment differs")
    return config


def compare_build_core(current, prior):
    current_core, prior_core = dict(current), dict(prior)
    current_core.pop("source_identity_sha256", None)
    prior_core.pop("source_identity_sha256", None)
    return current_core == prior_core


def validate_sources_and_evidence(args, inputs, config, config_bytes):
    plan = k.load_plan()
    k.require_registered(plan)
    pin = inputs.json(args.source_pin)
    manifest = inputs.json(args.manifest)
    identity_file = inputs.json(args.source_identity)
    identity = identity_file.get("source_identity", identity_file)
    pin_bytes = inputs.read(args.source_pin)
    manifest_bytes = inputs.read(args.manifest)
    identity_bytes = inputs.read(args.source_identity)
    source_identity_sha = k.sha(k.canonical(identity))
    revision = k.hex_value(pin["qualification_revision"], 40, "qualification revision")
    require(pin["study_id"] == plan["study_id"] and pin["upstream_revision"] == k.UPSTREAM,
            "Source pin study/upstream identity differs")
    require(pin["build_manifest_sha256"] == k.sha(manifest_bytes)
            and pin["source_identity_sha256"] == source_identity_sha
            and manifest.get("source_identity_sha256") == source_identity_sha
            and pin["extension_sha256"] == manifest.get("extension", {}).get("sha256")
            and pin["extension_sha256"] == plan["registration"]["prior_ablation_extension_sha256"],
            "Current source pin/manifest/C ELF identity differs")
    require(set(pin["controller"]) == set(k.CONTROL_NAMES), "Frozen controller coverage differs")
    for name, digest in pin["controller"].items():
        require(k.sha(inputs.read(ROOT / name)) == digest, "Frozen controller hash differs: " + name)
    for category in ("candidate", "fixture_origins"):
        definition = dict(revision=plan[category]["revision"], sources=plan[category]["sources"])
        require(identity.get(category) == definition, "Pinned source identity differs: " + category)
        for name, descriptor in definition["sources"].items():
            data = inputs.read(ROOT / name)
            require(k.sha(data) == descriptor["sha256"] and k.blob_sha(data) == descriptor["git_blob"],
                    "Local candidate/fixture source hash differs: " + name)
    upstream = identity.get("upstream", {})
    kernel = upstream.get("critical_sources", {}).get(plan["upstream"]["kernel_path"], {})
    require(upstream.get("revision") == k.UPSTREAM and upstream.get("target") == "_C_stable_libtorch"
            and kernel.get("git_blob") == k.KERNEL_BLOB,
            "Pinned vLLM source identity differs")

    registration = plan["registration"]
    old_summary_bytes = inputs.read(POSITIVE / "summary.json")
    old_pin_bytes = inputs.read(POSITIVE / "SOURCE_PIN.json")
    old_identity_bytes = inputs.read(POSITIVE / "SOURCE_IDENTITY.json")
    old_audit_bytes = inputs.read(POSITIVE / "MATCHED_PREDECESSOR.json")
    old_manifest_bytes = inputs.read(POSITIVE / "BUILD_MANIFEST.json")
    require(k.sha(old_summary_bytes) == registration["prior_ablation_summary_sha256"]
            and k.sha(old_pin_bytes) == registration["prior_ablation_pin_sha256"]
            and k.sha(old_audit_bytes) == registration["prior_ablation_matched_audit_sha256"]
            and k.sha(old_manifest_bytes) == registration["prior_ablation_manifest_sha256"],
            "Published positive predecessor local bytes differ from pinned hashes")
    old_summary, old_pin = strict_json(old_summary_bytes), strict_json(old_pin_bytes)
    old_identity_file = strict_json(old_identity_bytes)
    old_identity = old_identity_file.get("source_identity", old_identity_file)
    old_audit, old_manifest = strict_json(old_audit_bytes), strict_json(old_manifest_bytes)
    k.validate_prior_positive_closure(old_summary, registration, old_audit)
    require(old_summary.get("matched_predecessor") == old_audit
            and k.sha(k.canonical(old_identity)) == old_pin.get("source_identity_sha256")
            and old_pin.get("build_manifest_sha256") == k.sha(old_manifest_bytes)
            and old_summary.get("source", {}).get("controller") == old_pin.get("controller")
            and old_summary.get("source", {}).get("source_identity_sha256") == old_pin.get("source_identity_sha256"),
            "Prior positive source pin/identity/audit relation differs")
    old_identity_inventory = old_summary.get("audit", {}).get("input_inventory", {}).get(
        "results/current-vllm-rounding-ablation/SOURCE_IDENTITY.json")
    require(old_identity_inventory == {"sha256": k.sha(old_identity_bytes), "size_bytes": len(old_identity_bytes)},
            "Prior positive source-identity file differs from its summary input inventory")
    old_candidate = old_identity.get("candidate", {}).get("sources", {}).get(
        "experiments/current-vllm-rounding-ablation/late_round_kernel.py", {})
    old_candidate_bytes = inputs.read(ROOT / "experiments/current-vllm-rounding-ablation/late_round_kernel.py")
    require(old_candidate.get("sha256") == registration["prior_ablation_candidate_sha256"]
            and old_candidate.get("git_blob") == registration["prior_ablation_candidate_blob"]
            and k.sha(old_candidate_bytes) == old_candidate.get("sha256")
            and k.blob_sha(old_candidate_bytes) == old_candidate.get("git_blob"),
            "Prior eight-warp candidate source bytes differ")
    for name, digest in old_pin["controller"].items():
        require(k.sha(inputs.read(ROOT / name)) == digest, "Prior positive controller source differs: " + name)

    negative_bytes = inputs.read(NEGATIVE / "summary.json")
    native_bytes = inputs.read(NATIVE / "summary.json")
    require(k.sha(negative_bytes) == registration["prior_current_summary_sha256"]
            and k.sha(native_bytes) == registration["prior_native_summary_sha256"],
            "Chained negative/native predecessor bytes differ")
    negative, native = strict_json(negative_bytes), strict_json(native_bytes)
    k.validate_prior_current_closure(negative, registration)
    k.validate_native_closure(native)

    require(manifest.get("schema_version") == 1 and manifest.get("build_kind") == "unmodified_vllm_extension"
            and manifest.get("upstream") == {"revision": k.UPSTREAM, "target": "_C_stable_libtorch"}
            and manifest.get("dispatch_expectation") == plan["dispatch_expectation"],
            "Current C build manifest static identity differs")
    require(manifest["extension"]["sha256"] == registration["prior_ablation_extension_sha256"],
            "Current C extension hash differs from authenticated predecessor")
    require(compare_build_core(manifest, old_manifest),
            "Current build manifest differs from the positive baseline beyond source identity")
    rebinding_path = RESULTS / "REBINDING.json"
    rebinding = inputs.json(rebinding_path)
    require(rebinding.get("parent_manifest_sha256") == k.sha(old_manifest_bytes)
            and rebinding.get("new_manifest_sha256") == k.sha(manifest_bytes)
            and rebinding.get("changed_manifest_fields") == ["source_identity_sha256"]
            and rebinding.get("unchanged_C_extension_sha256") == manifest["extension"]["sha256"],
            "Source-identity-only manifest rebind sidecar differs")

    expected_binding_fields = {
        "schema_version": 1,
        "study_id": plan["study_id"],
        "config_sha256": k.sha(config_bytes),
        "plan_sha256": k.sha(inputs.read(ROOT / "experiments/current-four-physical-qualification/plan.json")),
        "pin_sha256": k.sha(pin_bytes),
        "manifest_sha256": k.sha(manifest_bytes),
        "source_identity_file_sha256": k.sha(identity_bytes),
        "source_identity_sha256": source_identity_sha,
        "extension_sha256": pin["extension_sha256"],
        "qualification_revision": revision,
        "prior_native_summary_sha256": k.sha(native_bytes),
        "prior_current_summary_sha256": k.sha(negative_bytes),
        "prior_positive_summary_sha256": k.sha(old_summary_bytes),
        "prior_positive_matched_audit_sha256": k.sha(old_audit_bytes),
        "controller": pin["controller"],
        "source_files": {name: value["sha256"] for category in ("candidate", "fixture_origins")
                          for name, value in plan[category]["sources"].items()},
        "coordinator_sha256": k.sha(inputs.read(ROOT / "experiments/current-four-physical-qualification/campaign.py")),
    }
    return plan, pin, manifest, identity, old_summary, old_audit, old_manifest, expected_binding_fields


def validate_binding(args, inputs, expected):
    binding = inputs.json(Path(args.state_root) / "binding.json")
    require(set(binding) == set(expected) | {"binding_sha256"}, "Campaign binding fields differ")
    unsigned = {name: value for name, value in binding.items() if name != "binding_sha256"}
    require(binding.get("binding_sha256") == k.sha(k.canonical(unsigned)), "Campaign binding self-hash differs")
    require(binding.get("binding_sha256") and all(binding.get(name) == value for name, value in expected.items()),
            "Campaign binding does not match reviewed local evidence")
    return binding


def validate_units(args, inputs, plan, config, binding, manifest, identity, expected):
    jobs = c.jobs(plan)
    records_dir = Path(args.records)
    wanted_records = {c.key(plan, rows, seed) + ".json" for rows, seed in jobs}
    require(records_dir.is_dir() and {p.name for p in records_dir.iterdir()} == wanted_records,
            "Canonical record matrix is incomplete or contains extra files")
    state = Path(args.state_root)
    attempts_dir = state / "attempts"
    require(attempts_dir.is_dir(), "Attempt directory is missing")
    attempts = sorted(p for p in attempts_dir.iterdir())
    require(len(attempts) == len(jobs), "Attempt coverage differs from registered matrix")
    binding_path = state / "binding.json"
    inputs.read(binding_path)
    completed = {}
    evidence = dict(manifest=manifest, identity=identity)
    for attempt in attempts:
        require(attempt.is_dir() and not attempt.is_symlink(), "Unsafe attempt directory")
        receipt = inputs.json(attempt / "receipt.json")
        require(receipt.get("phase") == "accepted" and receipt.get("binding_sha256") == binding["binding_sha256"]
                and receipt.get("attempt") == attempt.name, "Attempt receipt is incomplete or misbound")
        job = (receipt.get("rows"), receipt.get("seed"))
        require(job in jobs and job not in completed, "Attempt is duplicated or outside the matrix")
        require(set(receipt.get("transport_sha256", {})) == {"request.json", "ssh.json", "ssh.stdout.tar.gz", "ssh.stderr"},
                "Transport receipt hash inventory differs")
        for name, digest in receipt["transport_sha256"].items():
            require(k.sha(inputs.read(attempt / name)) == digest, "Raw transport file hash differs: " + name)
        request = inputs.json(attempt / "request.json")
        require(request == c.request_for(plan, config, binding, *job), "Original coordinator request differs")
        ssh_result = inputs.json(attempt / "ssh.json")
        require(ssh_result == {"returncode": 0, "timed_out": False}, "SSH transport did not close cleanly")
        archive = inputs.read(attempt / "ssh.stdout.tar.gz")
        files = c.unpack(archive)
        for name, data in files.items():
            local = attempt / "downloaded" / name
            require(inputs.read(local) == data, "Extracted transport member differs from archive: " + name)
        require(receipt.get("files_sha256") == {name: k.sha(data) for name, data in files.items()},
                "Downloaded-file receipt hashes differ")
        for name in ("record.json", "transport.json", "cli.stdout", "cli.stderr"):
            strict_json(files[name]) if name in ("record.json", "transport.json") else None
        code, record = c.accept_transport(plan, config, binding, evidence, *job, files)
        require(receipt.get("cli_returncode") == code and receipt.get("outcome") == record["status"],
                "Accepted outcome differs from the public supervisor record")
        canonical_path = records_dir / (c.key(plan, *job) + ".json")
        require(inputs.read(canonical_path) == files["record.json"], "Canonical record differs from transported bytes")
        completed[job] = record
    require(set(completed) == set(jobs), "A registered row/seed unit is missing")
    # Audit every preserved file, including the lock receipt, without using it.
    audit_tree(inputs, state)
    audit_tree(inputs, records_dir)
    ordered = [completed[job] for job in jobs]
    for left, right in zip(ordered, ordered[1:]):
        require(datetime.fromisoformat(left["supervisor_closed_utc"]) <= datetime.fromisoformat(right["started_utc"]),
                "Observed unit execution overlaps or violates queue order")
    return ordered


def predecessor_match(inputs, records, plan, prior_summary, prior_audit, old_manifest, new_manifest):
    checks = {}
    for field in ("upstream", "software", "gpu", "toolchain", "dispatch_expectation", "runtime_driver_file", "artifacts"):
        checks["same_C_" + field] = old_manifest.get(field) == new_manifest.get(field)
    checks["same_C_extension"] = old_manifest.get("extension", {}).get("sha256") == new_manifest.get("extension", {}).get("sha256") == plan["registration"]["prior_ablation_extension_sha256"]
    checks["same_manifest_except_source_identity"] = compare_build_core(new_manifest, old_manifest)
    cases, units = [], []
    job_by_key = {(r["rows"], r["seed"]): r for r in records}
    for rows in plan["rows"]:
        for seed in MATCHED_SEEDS:
            record = job_by_key[rows, seed]
            file_name = c.key(plan, rows, seed) + ".json"
            old_path = POSITIVE / "units/records" / file_name
            inventory_key = "results/current-vllm-rounding-ablation/units/records/" + file_name
            raw = inputs.read(old_path)
            descriptor = prior_summary["audit"]["input_inventory"].get(inventory_key)
            authentic = descriptor == {"sha256": k.sha(raw), "size_bytes": len(raw)}
            old = strict_json(raw) if authentic else {}
            identity_checks = {
                "authenticated_positive_predecessor_raw": authentic,
                "same_rows_seed": (old.get("rows"), old.get("seed")) == (rows, seed),
                "predecessor_positive_and_closed": old.get("status") == "qualified" and old.get("gate_passed") is True
                    and old.get("supervisor_closed") is True and old.get("supervisor_returncode") == 0,
                "same_extension": old.get("extension_sha256") == record.get("extension_sha256") == plan["registration"]["prior_ablation_extension_sha256"],
                "same_upstream": old.get("source_identity", {}).get("upstream") == record.get("source_identity", {}).get("upstream"),
                "same_environment": old.get("environment") == record.get("environment"),
                "same_loaded_schema": old.get("loaded_schema") == record.get("loaded_schema"),
                "same_tensor_contract": all(old.get(key) == record.get(key) for key in ("rows", "width", "dtype", "epsilon")),
                "same_four_physical_source_pin_scope": old.get("qualification_proof", {}).get("qualification_revision") == plan["registration"]["prior_ablation_qualification_revision"],
            }
            units.append(dict(rows=rows, seed=seed, checks=identity_checks, all_checks_pass=all(identity_checks.values())))
            old_cases = {case["fixture"]: case for case in old.get("fixtures", []) if isinstance(case, dict)}
            for current_case in record["fixtures"]:
                fixture = current_case["fixture"]
                previous = old_cases.get(fixture)
                input_match = previous is not None and previous.get("input_sha256") == current_case.get("input_sha256")
                pass_rows = []
                for index, current_pass in enumerate(current_case["passes"]):
                    old_passes = previous.get("passes", []) if previous else []
                    old_pass = old_passes[index] if len(old_passes) == plan["passes_per_fixture"] else {}
                    c_hashes = old_pass.get("output_sha256", {}).get("baseline") == current_pass.get("output_sha256", {}).get("baseline")
                    old_cand_hashes = old_pass.get("output_sha256", {}).get("candidate")
                    new_cand_hashes = current_pass.get("output_sha256", {}).get("candidate")
                    prior_candidate_match = old_cand_hashes == new_cand_hashes
                    mismatch = current_pass.get("bit_mismatches", {})
                    pass_rows.append(dict(pass_index=index, baseline_output_pair_matches=c_hashes,
                        eight_warp_candidate_output_pair_matches=prior_candidate_match,
                        eight_warp_mismatches=old_pass.get("bit_mismatches") if authentic else None,
                        four_physical_mismatches=mismatch,
                        four_physical_exact_to_C=(mismatch == {"normalized_output": 0, "updated_residual": 0})))
                cases.append(dict(rows=rows, seed=seed, fixture=fixture, input_triplet_matches=input_match,
                    predecessor_raw_authenticated=authentic, baseline_output_passes=pass_rows,
                    identity_unit_passed=all(identity_checks.values()),
                    c_reference_case_passed=all(identity_checks.values()) and input_match and all(x["baseline_output_pair_matches"] for x in pass_rows),
                    new_candidate_inputs_match=input_match and authentic,
                    new_candidate_outputs_exact_to_C=all(x["four_physical_exact_to_C"] for x in pass_rows)))
    expected_units = len(plan["rows"]) * len(MATCHED_SEEDS)
    expected_cases = expected_units * len(plan["fixtures"])
    expected_passes = expected_cases * plan["passes_per_fixture"]
    c_reference_all = bool(checks) and all(checks.values()) and len(units) == expected_units and all(x["all_checks_pass"] for x in units) and len(cases) == expected_cases and all(x["c_reference_case_passed"] for x in cases)
    candidate_inputs_all = len(cases) == expected_cases and all(x["new_candidate_inputs_match"] for x in cases)
    candidate_exact_all = candidate_inputs_all and all(x["new_candidate_outputs_exact_to_C"] for x in cases)
    contrasts = [] if c_reference_all else None
    if c_reference_all:
        for fixture in plan["fixtures"]:
            for pass_index in range(plan["passes_per_fixture"]):
                subset = [case["baseline_output_passes"][pass_index] for case in cases if case["fixture"] == fixture]
                contrasts.append(dict(fixture=fixture, pass_index=pass_index, paired_cases=len(subset),
                    eight_warp_normalized_mismatches=sum(x["eight_warp_mismatches"]["normalized_output"] for x in subset),
                    four_physical_normalized_mismatches=sum(x["four_physical_mismatches"]["normalized_output"] for x in subset),
                    eight_warp_residual_mismatches=sum(x["eight_warp_mismatches"]["updated_residual"] for x in subset),
                    four_physical_residual_mismatches=sum(x["four_physical_mismatches"]["updated_residual"] for x in subset)))
    return dict(all_matched=c_reference_all,
        C_reference_all_matched=c_reference_all,
        new_candidate_all_matched=candidate_exact_all,
        new_candidate_inputs_all_matched=candidate_inputs_all,
        paired_analysis_admissible=c_reference_all,
        expected_matched_units=expected_units, observed_matched_units=len(units),
        expected_input_triplets=expected_cases, matching_input_triplets=sum(x["input_triplet_matches"] for x in cases),
        expected_baseline_output_pair_arrays=expected_passes,
        matching_baseline_output_pair_arrays=sum(x["baseline_output_pair_matches"] for cse in cases for x in cse["baseline_output_passes"]),
        eight_warp_candidate_output_pair_arrays_matching=sum(x["eight_warp_candidate_output_pair_matches"] for cse in cases for x in cse["baseline_output_passes"]),
        identity_checks=checks, unit_checks=units, cases=cases, paired_fixture_pass_contrasts=contrasts,
        scope="C-reference matching authenticates predecessor raw/source/environment, shared inputs, and both C baseline output hashes; four-physical candidate exactness is recorded separately and a negative remains visible")


def fixture_totals(plan, records):
    rows = []
    for fixture in plan["fixtures"]:
        for pass_index in range(plan["passes_per_fixture"]):
            observed = [next(case for case in record["fixtures"] if case["fixture"] == fixture)["passes"][pass_index] for record in records]
            rows.append(dict(fixture=fixture, pass_index=pass_index,
                phase="first_pass" if pass_index == 0 else "matched_recheck", comparisons=len(observed),
                passed=sum(item["passed"] for item in observed), failed=sum(not item["passed"] for item in observed),
                normalized_output_bit_mismatches=sum(item["bit_mismatches"]["normalized_output"] for item in observed),
                updated_residual_bit_mismatches=sum(item["bit_mismatches"]["updated_residual"] for item in observed)))
    return rows


def repeated_agreement(plan, records):
    pairs = Counter()
    n = len(records) * len(plan["fixtures"])
    for record in records:
        for case in record["fixtures"]:
            first, second = case["passes"]
            pairs["mismatch_counts"] += first["bit_mismatches"] == second["bit_mismatches"]
            pairs["first_differences"] += first["first_differences"] == second["first_differences"]
            pairs["baseline_output_hashes"] += first["output_sha256"]["baseline"] == second["output_sha256"]["baseline"]
            pairs["candidate_output_hashes"] += first["output_sha256"]["candidate"] == second["output_sha256"]["candidate"]
            pairs["candidate_cubin_hashes"] += first["candidate_cubin_sha256"] == second["candidate_cubin_sha256"]
    return dict(paired_cases=n, matching_cases=dict(pairs), all_pairs_identical=all(x == n for x in pairs.values()),
                scope="Same-input rechecks validate repeated output/codegen identity; they are not independent samples")


def audit_maps(records, manifest, extension_path):
    observations = []
    for record in records:
        maps = record.get("runtime_library_maps", {})
        require(set(maps) == set(MAP_STAGES), "Runtime map stages are missing")
        for stage in MAP_STAGES:
            block = maps[stage]
            libraries = block.get("libraries", []) if block.get("status") == "recorded" else []
            stub = any("/stubs/" in item.get(key, "") for item in libraries for key in ("mapped_path", "resolved_path"))
            drivers = [item for item in libraries if Path(item.get("mapped_path", "")).name.startswith("libcuda.so")]
            expected = manifest["runtime_driver_file"]
            driver_ok = (len(drivers) == 1 and not stub and drivers[0].get("pathname_matches_maps_identity") is True
                and drivers[0].get("resolved_path") == expected["resolved_path"]
                and drivers[0].get("size_bytes") == expected["size_bytes"]
                and drivers[0].get("pathname_file_sha256") == expected["sha256"])
            require(stage not in MAP_STAGES[:2] or (block.get("status") == "recorded" and driver_ok),
                    "Recorded runtime-driver guard evidence differs")
            ext = [item for item in libraries if item.get("resolved_path") == extension_path]
            observations.append(dict(rows=record["rows"], seed=record["seed"], stage=stage,
                status=block.get("status"), libraries=len(libraries), driver_identity_matches=driver_ok,
                extension_mapping_matches=(len(ext) == 1 and ext[0].get("pathname_matches_maps_identity") is True) if stage != MAP_STAGES[0] else None,
                stub_path_present=stub, metadata_unavailable=sum("metadata_unavailable" in item for item in libraries)))
    return dict(observations=observations,
        runtime_enforced_driver_guard_checks=len(records) * 2,
        driver_identity_matches=sum(x["driver_identity_matches"] for x in observations),
        extension_mapping_matches=sum(x["extension_mapping_matches"] is True for x in observations),
        stub_path_observations=sum(x["stub_path_present"] for x in observations),
        metadata_unavailable_observations=sum(x["metadata_unavailable"] for x in observations),
        scope="Recorded mapped paths and backing-file metadata; not mapped-memory hashes or complete library coverage")


def summarize(plan, config, binding, manifest, pin, records, inputs, matched):
    per_fixture = fixture_totals(plan, records)
    first = [x for x in per_fixture if x["pass_index"] == 0]
    second = [x for x in per_fixture if x["pass_index"] == 1]
    count = len(records) * len(plan["fixtures"])
    calls_base = sum(r["baseline_call_count"] for r in records)
    calls_candidate = sum(r["candidate_call_count"] for r in records)
    units = []
    for record in records:
        units.append(dict(rows=record["rows"], seed=record["seed"], status=record["status"], gate_passed=record["gate_passed"],
            supervisor_closed=record["supervisor_closed"], supervisor_returncode=record["supervisor_returncode"],
            baseline_call_count=record["baseline_call_count"], candidate_call_count=record["candidate_call_count"],
            normalized_output_bit_mismatches=sum(case["passes"][0]["bit_mismatches"]["normalized_output"] for case in record["fixtures"]),
            updated_residual_bit_mismatches=sum(case["passes"][0]["bit_mismatches"]["updated_residual"] for case in record["fixtures"]),
            passed_fixtures=sum(case["passed"] for case in record["fixtures"]),
            candidate_codegen=record["candidate_codegen"], started_utc=record["started_utc"],
            supervisor_closed_utc=record["supervisor_closed_utc"]))
    cohorts = {}
    for name, seeds in (("matched", MATCHED_SEEDS), ("fresh", FRESH_SEEDS)):
        selected = [record for record in records if record["seed"] in seeds]
        cohorts[name] = dict(seeds=list(seeds), units=len(selected),
            qualification_passed=bool(selected) and all(record["gate_passed"] for record in selected),
            baseline_operator_invocations=sum(record["baseline_call_count"] for record in selected),
            candidate_operator_invocations=sum(record["candidate_call_count"] for record in selected),
            normalized_output_bit_mismatches=sum(x["normalized_output_bit_mismatches"] for x in units if x["seed"] in seeds),
            updated_residual_bit_mismatches=sum(x["updated_residual_bit_mismatches"] for x in units if x["seed"] in seeds))
    maps = audit_maps(records, manifest, config["remote"]["extension"])
    reporter_label = label(Path(__file__))
    summary = dict(schema_version=1, study_id=plan["study_id"], dataset_state="complete", registered=True,
        registered_units=len(c.jobs(plan)), observed_units=len(records), qualification_passed=all(r["gate_passed"] for r in records),
        unit_outcomes=dict(sorted(Counter(r["status"] for r in records).items())),
        scope="Finite exact-output qualification of the source-pinned four-physical-warp candidate against the reviewed current vLLM C operator; no timing/serving-engine result",
        counts=dict(first_pass_fixture_comparisons=count, matched_recheck_comparisons=count,
            paired_comparisons_including_rechecks=2*count, baseline_operator_invocations=calls_base,
            candidate_operator_invocations=calls_candidate, combined_norm_operator_invocations=calls_base+calls_candidate,
            scope="Explicit norm implementation invocations, not profiler counts of all CUDA kernels"),
        per_fixture_pass=per_fixture,
        totals=dict(first_pass={field:sum(x[field] for x in first) for field in ("comparisons","passed","failed","normalized_output_bit_mismatches","updated_residual_bit_mismatches")},
            matched_recheck={field:sum(x[field] for x in second) for field in ("comparisons","passed","failed","normalized_output_bit_mismatches","updated_residual_bit_mismatches")}),
        repeated_pass_agreement=repeated_agreement(plan, records), units=units, cohorts=cohorts,
        environment=records[0]["environment"], loaded_schema=records[0]["loaded_schema"],
        candidate_codegen_by_unit=[dict(rows=r["rows"],seed=r["seed"],**r["candidate_codegen"]) for r in records],
        candidate_binary_identities=sorted({r["candidate_codegen"]["artifact_sha256"]["cubin"] for r in records}),
        source=dict(qualification_revision=pin["qualification_revision"], upstream_revision=pin["upstream_revision"],
            candidate_revision=plan["candidate"]["revision"], pin_sha256=binding["pin_sha256"],
            manifest_sha256=binding["manifest_sha256"], extension_sha256=binding["extension_sha256"],
            source_identity_sha256=binding["source_identity_sha256"], controller=pin["controller"],
            reporter_sha256=inputs.inventory[reporter_label]["sha256"],
            prior_positive_summary_sha256=binding["prior_positive_summary_sha256"],
            prior_positive_matched_audit_sha256=binding["prior_positive_matched_audit_sha256"],
            prior_current_summary_sha256=binding["prior_current_summary_sha256"],
            prior_native_summary_sha256=binding["prior_native_summary_sha256"]),
        matched_predecessor=matched, performance_collection=False,
        eligible_for_separate_future_performance_review=all(r["gate_passed"] for r in records) and matched["C_reference_all_matched"],
        interpretation=dict(numerical_gate="Every one of 16 units must pass both-output bitwise equality; negative units remain included",
            C_reference_matching="The matched positive predecessor relation is admitted only by exact authenticated raw, source/environment, input and C-baseline output identity",
            four_physical_matching="Candidate output exactness is a distinct result from C-reference provenance; mismatches are retained and do not erase a valid baseline pairing",
            followup="This exactness qualification does not collect performance or authorize a later benchmark automatically"),
        runtime_library_audit=maps, audit=dict(git_invoked=False, ssh_invoked=False, gpu_invoked=False,
            torch_or_triton_imported=False, build_elf_rehashed=False,
            limits="Offline local-byte audit. The extension hash is linked to the published build manifest, not re-read from remote ELF bytes. Runtime maps are observations captured by the qualification workers.",
            input_inventory=dict(sorted(inputs.inventory.items()))))
    return summary


def markdown(summary):
    first = summary["totals"]["first_pass"]
    units = summary["units"]
    lines = ["# Four-physical-warp current-vLLM exact-output qualification", "",
        f"Dataset state: **{summary['dataset_state']}**; observed units: **{summary['observed_units']}/{summary['registered_units']}**; exact-output qualification passed: **{summary['qualification_passed']}**.",
        "This is a numerical qualification only. It is not a timing or serving-engine result.", "",
        f"The study recorded {summary['counts']['first_pass_fixture_comparisons']} first-pass comparisons and {summary['counts']['matched_recheck_comparisons']} same-input rechecks: {summary['counts']['baseline_operator_invocations']} C-baseline calls and {summary['counts']['candidate_operator_invocations']} four-physical candidate calls, {summary['counts']['combined_norm_operator_invocations']} total.",
        f"First-pass normalized-output mismatches: **{first['normalized_output_bit_mismatches']:,}**; residual mismatches: **{first['updated_residual_bit_mismatches']:,}**. Rechecks are summarized separately, not counted as independent observations.", "",
        "## Per-fixture results", "", "| Fixture | First-pass exact cases / 16 | Normalized mismatches | Residual mismatches |", "|---|---:|---:|---:|"]
    for row in summary["per_fixture_pass"]:
        if row["pass_index"] == 0:
            lines.append(f"| {row['fixture']} | {row['passed']} / {row['comparisons']} | {row['normalized_output_bit_mismatches']:,} | {row['updated_residual_bit_mismatches']:,} |")
    lines += ["", "## Row/seed units", "", "| Rows | Seed | Status | C / candidate calls | First-pass normalized mismatches | Passed fixtures / 8 |", "|---:|---:|---|---:|---:|---:|"]
    for unit in units:
        lines.append(f"| {unit['rows']} | {unit['seed']} | {unit['status']} | {unit['baseline_call_count']} / {unit['candidate_call_count']} | {unit['normalized_output_bit_mismatches']:,} | {unit['passed_fixtures']} |")
    matched = summary["matched_predecessor"]
    lines += ["", "## Matched eight-warp predecessor", "",
        f"C-reference match: **{matched['C_reference_all_matched']}** across {matched['matching_input_triplets']}/{matched['expected_input_triplets']} shared-input triplets and {matched['matching_baseline_output_pair_arrays']}/{matched['expected_baseline_output_pair_arrays']} two-output baseline hash pairs.",
        f"Four-physical candidate exact on this matched subset: **{matched['new_candidate_all_matched']}**. Candidate mismatches are preserved even when the C-reference pairing is valid.",
        "A valid C-reference match requires predecessor raw-record authentication, identical source/environment/schema and tensor contract, same input hashes, and identical hashes for both C-baseline outputs. Candidate output equality is a separate numerical outcome.", ""]
    if matched["paired_fixture_pass_contrasts"] is not None:
        lines += ["| Fixture | Pass | Cases | Eight-warp norm mismatches | Four-physical norm mismatches | Eight-warp residual | Four-physical residual |", "|---|---:|---:|---:|---:|---:|---:|"]
        for row in matched["paired_fixture_pass_contrasts"]:
            lines.append(f"| {row['fixture']} | {row['pass_index']} | {row['paired_cases']} | {row['eight_warp_normalized_mismatches']:,} | {row['four_physical_normalized_mismatches']:,} | {row['eight_warp_residual_mismatches']:,} | {row['four_physical_residual_mismatches']:,} |")
    else:
        lines.append("**Paired interpretation is blocked by C-reference identity/input/hash checks.** Failed checks remain in the JSON audit; the new candidate’s numerical results are retained.")
    lines += ["", "## Boundaries", "", f"Candidate cubin identities observed: {len(summary['candidate_binary_identities'])}. Per-unit compilation metadata is in `summary.json`; this report does not assume a specific register or spill count.",
        "The C ELF hash is linked through the source-pinned manifest and predecessor publication; this offline report does not re-read remote ELF bytes. Runtime library maps are recorded worker observations, not mapped-memory hashes. No timing, speedup, utilization, power, VRAM peak, energy, default compiled-engine dispatch, or model-serving result is claimed.",
        "The summary records every input file’s SHA-256 and size. This audit uses local bytes only and invokes no Git, SSH, Torch, Triton, CUDA, or GPU.", ""]
    return "\n".join(lines).encode()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--state-root", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--source-pin", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--source-identity", type=Path)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    try:
        inputs = Inputs()
        args.config = inputs.path(args.config)
        config_bytes = inputs.read(args.config)
        config = historical_config(config_bytes)
        args.state_root = inputs.path(args.state_root or RESULTS / "transport")
        args.records = inputs.path(args.records or RESULTS / "units/records")
        args.source_pin = inputs.path(args.source_pin or RESULTS / "SOURCE_PIN.json")
        args.manifest = inputs.path(args.manifest or RESULTS / "BUILD_MANIFEST.json")
        args.source_identity = inputs.path(args.source_identity or RESULTS / "SOURCE_IDENTITY.json")
        args.output = inputs.path(args.output)
        inputs.read(Path(__file__))
        plan, pin, manifest, identity, old_summary, old_audit, old_manifest, expected_binding = validate_sources_and_evidence(args, inputs, config, config_bytes)
        binding = validate_binding(args, inputs, expected_binding)
        records = validate_units(args, inputs, plan, config, binding, manifest, identity, expected_binding)
        matched = predecessor_match(inputs, records, plan, old_summary, old_audit, old_manifest, manifest)
        summary = summarize(plan, config, binding, manifest, pin, records, inputs, matched)
        # Complete finite data collection is reportable even when exactness fails.
        generated = {
            "summary.json": json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n",
            "REPORT.md": markdown(summary),
            "MATCHED_PREDECESSOR.json": json.dumps(matched, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n",
        }
        for name, data in generated.items():
            path = args.output / name
            if args.verify:
                require(path.is_file() and not path.is_symlink() and path.read_bytes() == data, "Generated report differs: " + str(path))
            else:
                c.atomic(path, data)
        print(json.dumps(dict(status="verified" if args.verify else "written", dataset_state=summary["dataset_state"],
            qualification_passed=summary["qualification_passed"], units=summary["observed_units"],
            C_reference_all_matched=matched["C_reference_all_matched"],
            new_candidate_all_matched=matched["new_candidate_all_matched"],
            audited_input_files=len(inputs.inventory), output=str(args.output))))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status="audit_refused", type=type(exc).__name__, reason=str(exc))), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
