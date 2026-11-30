"""Offline rounding-ablation audit/report. No runtime, network or Git calls.

The original campaign configuration is historical transport evidence. Its local
Mac paths are not opened or required to belong to the current checkout.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys

import campaign as c
import contract as k

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/current-vllm-rounding-ablation"
PREDECESSOR = ROOT / "results/current-vllm-qualification"
MATCHED_SEEDS = (6500, 6501)
FRESH_SEEDS = (6700, 6701)
STAGES = ("after_environment_query", "after_extension_load", "after_all_fixture_passes")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    def nonfinite(value):
        raise ValueError("Nonfinite JSON literal: " + value)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=nonfinite)


def label(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


class Inputs:
    def __init__(self):
        self.inventory = {}

    def read(self, path):
        path = Path(path)
        require(path.is_file() and not path.is_symlink(), "Missing/nonregular audit input: " + str(path))
        data = path.read_bytes()
        self.inventory[label(path)] = dict(sha256=k.sha(data), size_bytes=len(data))
        return data

    def json(self, path):
        return strict_json(self.read(path))


def validate_inputs(args, inputs):
    plan = k.load_plan()
    k.require_registered(plan)
    config_bytes = inputs.read(args.transport_root / "campaign-config.json")
    config = strict_json(config_bytes)
    c.exact_keys(config, ("schema_version", "reviewed", "review_url", "host", "local", "remote", "runtime_environment"), "historical config")
    require(config["schema_version"] == 1 and config["reviewed"] is True and config["host"] == c.HOST,
            "Historical reviewed config/host differs")
    require(str(config["review_url"]).startswith("https://github.com/hyscodebase/h100-rmsnorm-lab/"), "Missing config review link")
    c.exact_keys(config["local"], ("source_pin", "build_manifest", "source_identity", "state_dir", "results_dir"), "historical local config")
    c.exact_keys(config["remote"], ("lab", "primary_prefix", "cuda_prefix", "upstream_source", "extension", "source_pin", "build_manifest", "output_dir"), "historical remote config")
    for name, value in config["remote"].items():
        c.remote_path(value, name)
    require(config["remote"]["lab"] == c.LAB and config["remote"]["primary_prefix"] == c.PRIMARY, "Unexpected lab/environment")
    require(config["runtime_environment"] == c.expected_environment(config["remote"]), "Historical runtime environment differs")
    require(c.PurePosixPath(config["remote"]["output_dir"]).is_relative_to(c.DATA / "qualification")
            and config["remote"]["output_dir"] != str(c.DATA / "qualification"), "Unexpected remote output directory")
    binding = inputs.json(args.transport_root / "binding.json")
    unhashed = {name: value for name, value in binding.items() if name != "binding_sha256"}
    require(binding["binding_sha256"] == k.sha(k.canonical(unhashed)), "Campaign binding self-hash differs")
    pin_bytes, manifest_bytes, identity_bytes = (inputs.read(path) for path in (args.source_pin, args.manifest, args.source_identity))
    pin, manifest, identity_file = (strict_json(data) for data in (pin_bytes, manifest_bytes, identity_bytes))
    identity = identity_file.get("source_identity", identity_file)
    expected = dict(study_id=plan["study_id"], config_sha256=k.sha(config_bytes), pin_sha256=k.sha(pin_bytes),
                    manifest_sha256=k.sha(manifest_bytes), source_identity_file_sha256=k.sha(identity_bytes),
                    source_identity_sha256=k.sha(k.canonical(identity)), qualification_revision=pin["qualification_revision"],
                    extension_sha256=pin["extension_sha256"], controller=pin["controller"])
    require(all(binding.get(name) == value for name, value in expected.items()), "Public campaign binding/input identity differs")
    k.hex_value(pin["qualification_revision"], 40, "qualification revision")
    require(pin["study_id"] == plan["study_id"] and pin["upstream_revision"] == k.UPSTREAM
            and pin["build_manifest_sha256"] == k.sha(manifest_bytes)
            and pin["source_identity_sha256"] == k.sha(k.canonical(identity))
            and manifest["source_identity_sha256"] == pin["source_identity_sha256"]
            and manifest["extension"]["sha256"] == pin["extension_sha256"], "Pin/manifest identity differs")
    require(set(pin["controller"]) == set(k.CONTROL_NAMES), "Frozen controller coverage differs")
    for name, digest in pin["controller"].items():
        require(k.sha(inputs.read(ROOT / name)) == digest, "Current frozen controller bytes differ: " + name)
    plan_name = "experiments/current-vllm-rounding-ablation/plan.json"
    coordinator_name = "experiments/current-vllm-rounding-ablation/campaign.py"
    require(binding["plan_sha256"] == pin["controller"][plan_name]
            and binding["coordinator_sha256"] == pin["controller"][coordinator_name], "Frozen plan/coordinator binding differs")
    source_files = {}
    for category in ("candidate", "fixture_origins"):
        definition = dict(revision=plan[category]["revision"], sources=plan[category]["sources"])
        require(identity[category] == definition, "Source category differs: " + category)
        for name, descriptor in definition["sources"].items():
            data = inputs.read(ROOT / name)
            require(k.sha(data) == descriptor["sha256"] and k.blob_sha(data) == descriptor["git_blob"], "Pinned candidate/fixture bytes differ: " + name)
            source_files[name] = descriptor["sha256"]
    require(binding["source_files"] == source_files and identity["upstream"]["revision"] == k.UPSTREAM,
            "Source transport identity differs")
    native_bytes = inputs.read(ROOT / "results/wait-replay-factorial/summary.json")
    require(k.sha(native_bytes) == binding["prior_native_summary_sha256"] == plan["registration"]["prior_native_summary_sha256"],
            "Reviewed native closure hash differs")
    k.validate_native_closure(strict_json(native_bytes))
    prior_bytes = inputs.read(ROOT / plan["registration"]["prior_current_summary_path"])
    require(k.sha(prior_bytes) == binding["prior_current_summary_sha256"] == plan["registration"]["prior_current_summary_sha256"],
            "Reviewed current-qualification closure hash differs")
    k.validate_prior_current_closure(strict_json(prior_bytes), plan["registration"])
    require(manifest["schema_version"] == 1 and manifest["build_kind"] == "unmodified_vllm_extension"
            and manifest["upstream"] == dict(revision=k.UPSTREAM, target="_C_stable_libtorch")
            and manifest["dispatch_expectation"] == plan["dispatch_expectation"], "Manifest static identity differs")
    require(manifest["software"]["torch"] == plan["environment"]["torch"]
            and manifest["software"]["torch_cuda"] == plan["environment"]["torch_cuda"]
            and manifest["toolchain"]["nvcc_release"] == plan["environment"]["cuda_toolkit_release"], "Manifest software/compiler lane differs")
    require(set(k.ARTIFACTS).issubset(manifest["artifacts"]), "Required reviewed build artifact descriptor missing")
    for name in k.ARTIFACTS:
        c.exact_keys(manifest["artifacts"][name], ("path", "sha256"), "build artifact descriptor")
        k.hex_value(manifest["artifacts"][name]["sha256"], 64, name + " hash")
    return plan, config, binding, dict(manifest=manifest, identity=identity, prior_summary=strict_json(prior_bytes)), pin


def validate_attempts(args, inputs, plan, config, binding, evidence):
    expected = c.jobs(plan)
    expected_names = {c.key(plan, rows, seed) + ".json" for rows, seed in expected}
    require({path.name for path in args.records.iterdir()} == expected_names, "Canonical record matrix is incomplete or has extra files")
    attempts = args.transport_root / "attempts"
    directories = sorted(attempts.iterdir())
    require(len(directories) == len(expected), "Attempt coverage is incomplete/ambiguous")
    by_job = {}
    for directory in directories:
        require(directory.is_dir() and not directory.is_symlink(), "Nonregular attempt directory")
        receipt = inputs.json(directory / "receipt.json")
        require(receipt["phase"] == "accepted" and receipt["binding_sha256"] == binding["binding_sha256"], "Unclosed/ambiguous receipt")
        job = receipt["rows"], receipt["seed"]
        require(job in expected and job not in by_job, "Duplicate/unregistered attempt")
        c.exact_keys(receipt["transport_sha256"], ("request.json", "ssh.json", "ssh.stdout.tar.gz", "ssh.stderr"), "transport hash inventory")
        for name, digest in receipt["transport_sha256"].items():
            require(k.sha(inputs.read(directory / name)) == digest, "Raw transport hash differs: " + name)
        request = inputs.json(directory / "request.json")
        require(request == c.request_for(plan, config, binding, *job), "Original public-CLI request differs")
        require(inputs.json(directory / "ssh.json") == dict(returncode=0, timed_out=False), "SSH transport did not close successfully")
        files = c.unpack(inputs.read(directory / "ssh.stdout.tar.gz"))
        strict_json(files["record.json"])
        strict_json(files["transport.json"])
        require(receipt["files_sha256"] == {name: k.sha(data) for name, data in files.items()}, "Downloaded file inventory differs")
        for name, data in files.items():
            require(inputs.read(directory / "downloaded" / name) == data, "Extracted member differs from raw archive: " + name)
        code, record = c.accept_transport(plan, config, binding, evidence, *job, files)
        require(receipt["cli_returncode"] == code and receipt["outcome"] == record["status"], "Closing receipt outcome differs")
        canonical = args.records / (c.key(plan, *job) + ".json")
        require(inputs.read(canonical) == files["record.json"], "Canonical record differs from transported actual JSON")
        by_job[job] = record
    # Include every preserved transport file, including the intentionally empty
    # coordinator lock; the audit never uses it to acquire or resume anything.
    for path in sorted(args.transport_root.rglob("*")):
        if path.is_file():
            inputs.read(path)
        else:
            require(path.is_dir() and not path.is_symlink(), "Unsafe transport tree entry")
    ordered = [by_job[job] for job in expected]
    for previous, current in zip(ordered, ordered[1:]):
        require(datetime.fromisoformat(previous["supervisor_closed_utc"]) <= datetime.fromisoformat(current["started_utc"]),
                "Observed remote unit chronology overlaps or violates registered order")
    return ordered


def audit_maps(records, manifest, extension_path):
    windows, critical = [], defaultdict(lambda: dict(observations=0, matched_maps_identity=0))
    expected_driver = manifest["runtime_driver_file"]
    for record in records:
        observation = record["runtime_library_maps"]
        require(set(observation) == set(STAGES), "Runtime map stage coverage differs")
        for stage in STAGES:
            block = observation[stage]
            enforced = stage in STAGES[:2]
            if block.get("status") != "recorded":
                require(not enforced and block.get("status") == "unavailable" and bool(block.get("reason")),
                        "Required driver-guard maps unavailable or malformed optional observation")
                windows.append(dict(rows=record["rows"], seed=record["seed"], stage=stage, status="unavailable",
                                    reason=block["reason"], runtime_guard_enforced=False, driver_identity_matches=None,
                                    libraries=0, metadata_unavailable=0, pathname_identity_matches=0, pathname_file_hashes=0))
                continue
            libraries = block["libraries"]
            stub_present = any("/stubs/" in item.get(field, "") for item in libraries for field in ("mapped_path", "resolved_path"))
            drivers = [item for item in libraries if Path(item["mapped_path"]).name.startswith("libcuda.so")]
            driver = drivers[0] if len(drivers) == 1 else {}
            driver_matches = (not stub_present and driver.get("pathname_matches_maps_identity") is True
                    and driver.get("resolved_path") == expected_driver["resolved_path"]
                    and driver.get("size_bytes") == expected_driver["size_bytes"]
                    and driver.get("pathname_file_sha256") == expected_driver["sha256"])
            require(not enforced or driver_matches, "Reviewed runtime-enforced driver-file identity differs")
            extension_matches = None
            if stage != "after_environment_query":
                extension = [item for item in libraries if item.get("resolved_path") == extension_path]
                extension_matches = len(extension) == 1 and extension[0].get("pathname_matches_maps_identity") is True
            windows.append(dict(rows=record["rows"], seed=record["seed"], stage=stage, status="recorded", libraries=len(libraries),
                                metadata_unavailable=sum("metadata_unavailable" in item for item in libraries),
                                pathname_identity_matches=sum(item.get("pathname_matches_maps_identity") is True for item in libraries),
                                pathname_file_hashes=sum("pathname_file_sha256" in item for item in libraries),
                                runtime_guard_enforced=enforced, driver_identity_matches=driver_matches,
                                extension_mapping_matches=extension_matches, stub_path_present=stub_present))
            for item in libraries:
                name = Path(item["mapped_path"]).name
                kind = next((prefix for prefix in ("libcuda.so", "libcudart.so", "libstdc++.so") if name.startswith(prefix)), None)
                if kind:
                    identity = (kind, item.get("resolved_path", item["mapped_path"]), item.get("pathname_file_sha256"), item.get("size_bytes"))
                    entry = critical[identity]
                    entry["observations"] += 1
                    entry["matched_maps_identity"] += item.get("pathname_matches_maps_identity") is True
    return dict(stage_observations=windows,
                reviewed_driver_file=expected_driver, recorded_driver_identity_matches=sum(item["driver_identity_matches"] is True for item in windows),
                runtime_enforced_driver_guard_stages=list(STAGES[:2]),
                runtime_enforced_driver_guard_checks=len(records) * 2,
                final_recorded_driver_identity_matches=sum(item["stage"] == STAGES[2] and item["driver_identity_matches"] is True for item in windows),
                unavailable_stage_observations=sum(item["status"] == "unavailable" for item in windows),
                stub_path_observations=sum(item.get("stub_path_present", False) for item in windows),
                extension_mapping_matches=sum(item.get("extension_mapping_matches") is True for item in windows),
                metadata_unavailable_observations=sum(item["metadata_unavailable"] for item in windows),
                critical_libraries=[dict(kind=key[0], resolved_path=key[1], pathname_file_sha256=key[2], size_bytes=key[3], **value)
                                    for key, value in sorted(critical.items(), key=lambda item: tuple(str(value) for value in item[0]))],
                scope="Mapped paths and pathname-file metadata; incomplete backing-file coverage, not mapped-memory hashes")


def cohort_summary(plan, records):
    rows = []
    for name in plan["fixtures"]:
        for index in range(plan["passes_per_fixture"]):
            observed = [next(case for case in record["fixtures"] if case["fixture"] == name)["passes"][index] for record in records]
            rows.append(dict(fixture=name, pass_index=index, comparisons=len(observed),
                             passed=sum(item["passed"] for item in observed), failed=sum(not item["passed"] for item in observed),
                             normalized_output_bit_mismatches=sum(item["bit_mismatches"]["normalized_output"] for item in observed),
                             updated_residual_bit_mismatches=sum(item["bit_mismatches"]["updated_residual"] for item in observed)))
    return dict(seeds=sorted({record["seed"] for record in records}), units=len(records),
                qualification_passed=bool(records) and all(record["gate_passed"] for record in records),
                unit_outcomes=dict(sorted(Counter(record["status"] for record in records).items())),
                baseline_operator_invocations=sum(record["baseline_call_count"] for record in records),
                candidate_operator_invocations=sum(record["candidate_call_count"] for record in records),
                per_fixture_pass=rows,
                totals={phase: {field: sum(row[field] for row in rows if row["pass_index"] == index)
                                for field in ("comparisons", "passed", "failed", "normalized_output_bit_mismatches", "updated_residual_bit_mismatches")}
                        for index, phase in enumerate(("first_pass", "matched_recheck"))})


def match_predecessor(args, inputs, plan, evidence, records):
    """Retain failed matches without suppressing the new numerical-grid result."""
    prior = evidence["prior_summary"]
    checks, errors = {}, []
    old_manifest = None
    try:
        old_pin_bytes = inputs.read(args.predecessor_root / "SOURCE_PIN.json")
        old_pin = strict_json(old_pin_bytes)
        checks["predecessor_pin_matches_reviewed_summary"] = k.sha(old_pin_bytes) == prior["source"]["pin_sha256"]
        old_manifest_bytes = inputs.read(args.predecessor_root / "BUILD_MANIFEST.json")
        old_manifest = strict_json(old_manifest_bytes)
        checks["predecessor_manifest_matches_reviewed_summary"] = k.sha(old_manifest_bytes) == prior["source"]["manifest_sha256"] == old_pin["build_manifest_sha256"]
        current_manifest = evidence["manifest"]
        for name in ("upstream", "software", "gpu", "toolchain", "dispatch_expectation", "runtime_driver_file", "artifacts"):
            checks["same_C_reference_" + name] = current_manifest.get(name) == old_manifest.get(name)
        checks["same_C_extension_sha256"] = current_manifest["extension"]["sha256"] == old_manifest["extension"]["sha256"] == prior["source"]["extension_sha256"]
        checks["parent_manifest_binding"] = current_manifest.get("parent_build_manifest_sha256") == k.sha(old_manifest_bytes)
        binding_only = {"source_identity_sha256", "scope", "candidate_binding_note", "parent_build_manifest_sha256"}
        checks["manifest_changes_are_candidate_binding_metadata_only"] = (
            {key: value for key, value in current_manifest.items() if key not in binding_only}
            == {key: value for key, value in old_manifest.items() if key not in binding_only})
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append("Predecessor identity evidence unavailable/invalid: " + str(exc))
        checks["predecessor_identity_available"] = False
    cases, unit_checks = [], []
    for record in records:
        if record["seed"] not in MATCHED_SEEDS:
            continue
        name = c.key(plan, record["rows"], record["seed"]) + ".json"
        file = args.predecessor_root / "units/records" / name
        authentic = False
        old = None
        reason = None
        try:
            data = inputs.read(file)
            reviewed = prior["audit"]["input_inventory"]["results/current-vllm-qualification/units/records/" + name]
            authentic = reviewed == dict(sha256=k.sha(data), size_bytes=len(data))
            if authentic:
                old = strict_json(data)
            else:
                reason = "Predecessor raw does not match the reviewed SHA256/size inventory"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reason = "Predecessor raw unavailable/invalid: " + str(exc)
        identity = dict(authenticated_predecessor_raw=authentic)
        if old is not None:
            identity.update(
                same_row_seed=(old.get("rows"), old.get("seed")) == (record["rows"], record["seed"]),
                same_C_extension=old.get("extension_sha256") == record["extension_sha256"] == prior["source"]["extension_sha256"],
                same_upstream=old.get("source_identity", {}).get("upstream") == record["source_identity"]["upstream"],
                same_runtime_environment=old.get("environment") == record["environment"],
                same_loaded_C_schema=old.get("loaded_schema") == record["loaded_schema"],
                same_tensor_contract=all(old.get(field) == record[field] for field in ("rows", "width", "dtype", "epsilon")),
                prior_closed=old.get("supervisor_closed") is True and old.get("supervisor_returncode") == 2,
                prior_source_revision=old.get("qualification_proof", {}).get("qualification_revision") == prior["source"]["qualification_revision"])
        identity_valid = old is not None and all(identity.values())
        unit_checks.append(dict(rows=record["rows"], seed=record["seed"], checks=identity, all_checks_pass=identity_valid, error=reason))
        old_cases = old.get("fixtures", []) if isinstance(old, dict) else []
        for case in record["fixtures"]:
            old_cases_named = [item for item in old_cases if isinstance(item, dict) and item.get("fixture") == case["fixture"]]
            previous = old_cases_named[0] if len(old_cases_named) == 1 else None
            input_matches = previous is not None and previous.get("input_sha256") == case["input_sha256"]
            passes = []
            for index, current in enumerate(case["passes"]):
                old_passes = previous.get("passes", []) if previous is not None else []
                old_pass = old_passes[index] if len(old_passes) == plan["passes_per_fixture"] else None
                baseline_matches = (isinstance(old_pass, dict)
                                    and old_pass.get("output_sha256", {}).get("baseline") == current["output_sha256"]["baseline"])
                passes.append(dict(pass_index=index, baseline_output_hash_pair_matches=baseline_matches,
                                   predecessor_candidate_mismatches=old_pass.get("bit_mismatches") if isinstance(old_pass, dict) and authentic else None,
                                   ablation_candidate_mismatches=current["bit_mismatches"]))
            cases.append(dict(rows=record["rows"], seed=record["seed"], fixture=case["fixture"],
                              input_hash_triplet_matches=input_matches, predecessor_raw_authenticated=authentic,
                              baseline_output_passes=passes,
                              all_case_checks_pass=identity_valid and input_matches and all(item["baseline_output_hash_pair_matches"] for item in passes)))
    expected_cases = len(plan["rows"]) * len(MATCHED_SEEDS) * len(plan["fixtures"])
    expected_passes = expected_cases * plan["passes_per_fixture"]
    all_matched = (bool(checks) and all(checks.values()) and len(unit_checks) == len(plan["rows"]) * len(MATCHED_SEEDS)
                   and len(cases) == expected_cases and all(case["all_case_checks_pass"] for case in cases))
    contrasts = None
    if all_matched:
        contrasts = []
        for name in plan["fixtures"]:
            for index in range(plan["passes_per_fixture"]):
                subset = [case["baseline_output_passes"][index] for case in cases if case["fixture"] == name]
                contrasts.append(dict(fixture=name, pass_index=index, paired_cases=len(subset),
                                      predecessor_normalized_mismatches=sum(item["predecessor_candidate_mismatches"]["normalized_output"] for item in subset),
                                      ablation_normalized_mismatches=sum(item["ablation_candidate_mismatches"]["normalized_output"] for item in subset),
                                      predecessor_residual_mismatches=sum(item["predecessor_candidate_mismatches"]["updated_residual"] for item in subset),
                                      ablation_residual_mismatches=sum(item["ablation_candidate_mismatches"]["updated_residual"] for item in subset)))
    return dict(all_matched=all_matched, predecessor_publication_revision=plan["registration"]["prior_current_publication_revision"],
                predecessor_summary_sha256=plan["registration"]["prior_current_summary_sha256"],
                matched_seeds=list(MATCHED_SEEDS), expected_units=len(plan["rows"]) * len(MATCHED_SEEDS),
                expected_fixture_cases=expected_cases, compared_input_hash_triplets=len(cases),
                matching_input_hash_triplets=sum(case["input_hash_triplet_matches"] for case in cases),
                expected_baseline_output_hash_pairs=expected_passes,
                compared_baseline_output_hash_pairs=sum(len(case["baseline_output_passes"]) for case in cases),
                matching_baseline_output_hash_pairs=sum(item["baseline_output_hash_pair_matches"] for case in cases for item in case["baseline_output_passes"]),
                reference_identity_checks=checks, identity_errors=errors, unit_checks=unit_checks, cases=cases,
                paired_fixture_pass_contrasts=contrasts,
                scope="Cross-study pairing admitted only after exact raw provenance, input and both baseline-output hash checks; failed matches remain explicit")


def summarize(plan, config, binding, evidence, pin, records, inputs, matched):
    fixture_rows = []
    for name in plan["fixtures"]:
        for index in range(plan["passes_per_fixture"]):
            passes = [next(case for case in record["fixtures"] if case["fixture"] == name)["passes"][index] for record in records]
            fixture_rows.append(dict(fixture=name, pass_index=index,
                                     phase="first_pass" if index == 0 else "matched_recheck", comparisons=len(passes),
                                     passed=sum(item["passed"] for item in passes), failed=sum(not item["passed"] for item in passes),
                                     compared_elements_per_output=sum(record["rows"] * record["width"] for record in records),
                                     normalized_output_bit_mismatches=sum(item["bit_mismatches"]["normalized_output"] for item in passes),
                                     updated_residual_bit_mismatches=sum(item["bit_mismatches"]["updated_residual"] for item in passes)))
    same = Counter()
    unit_rows = []
    for record in records:
        for case in record["fixtures"]:
            first, second = case["passes"]
            same["mismatch_counts"] += first["bit_mismatches"] == second["bit_mismatches"]
            same["first_differences"] += first["first_differences"] == second["first_differences"]
            same["baseline_output_hashes"] += first["output_sha256"]["baseline"] == second["output_sha256"]["baseline"]
            same["candidate_output_hashes"] += first["output_sha256"]["candidate"] == second["output_sha256"]["candidate"]
            same["candidate_cubin_hashes"] += first["candidate_cubin_sha256"] == second["candidate_cubin_sha256"]
        unit_rows.append(dict(rows=record["rows"], seed=record["seed"], status=record["status"], gate_passed=record["gate_passed"],
                              supervisor_closed=record["supervisor_closed"], supervisor_returncode=record["supervisor_returncode"],
                              baseline_call_count=record["baseline_call_count"], candidate_call_count=record["candidate_call_count"],
                              first_pass_normalized_output_bit_mismatches=sum(case["passes"][0]["bit_mismatches"]["normalized_output"] for case in record["fixtures"]),
                              first_pass_updated_residual_bit_mismatches=sum(case["passes"][0]["bit_mismatches"]["updated_residual"] for case in record["fixtures"]),
                              passed_fixtures=sum(case["passed"] for case in record["fixtures"]),
                              started_utc=record["started_utc"], supervisor_closed_utc=record["supervisor_closed_utc"]))
    totals = {}
    for index, phase in enumerate(("first_pass", "matched_recheck")):
        values = [row for row in fixture_rows if row["pass_index"] == index]
        totals[phase] = {field: sum(row[field] for row in values) for field in
                         ("comparisons", "passed", "failed", "compared_elements_per_output", "normalized_output_bit_mismatches", "updated_residual_bit_mismatches")}
    count = len(records) * len(plan["fixtures"])
    maps = audit_maps(records, evidence["manifest"], config["remote"]["extension"])
    return dict(schema_version=1, study_id=plan["study_id"], dataset_state="complete",
                registered=True, registered_units=len(c.jobs(plan)), observed_units=len(records),
                qualification_passed=all(record["gate_passed"] for record in records),
                unit_outcomes=dict(sorted(Counter(record["status"] for record in records).items())),
                scope="Source-defined normalization-rounding ablation against the same current eager C operator; no timing or serving-engine result",
                counts=dict(first_pass_fixture_comparisons=count, matched_recheck_comparisons=count,
                            paired_comparisons_including_rechecks=2 * count,
                            baseline_operator_invocations=sum(record["baseline_call_count"] for record in records),
                            candidate_operator_invocations=sum(record["candidate_call_count"] for record in records),
                            combined_norm_operator_invocations=sum(record["baseline_call_count"] + record["candidate_call_count"] for record in records),
                            scope="Explicit norm implementation invocations, not a profiler count of every CUDA kernel"),
                totals=totals, per_fixture_pass=fixture_rows,
                repeated_pass_agreement=dict(paired_cases=count, matching_cases=dict(same),
                                             all_pairs_identical=all(value == count for value in same.values()),
                                             scope="Same-input binary rechecks, not independent samples"),
                units=unit_rows, environment=records[0]["environment"], loaded_schema=records[0]["loaded_schema"],
                candidate_codegen=records[0]["candidate_codegen"],
                candidate_binary_identities=sorted({record["candidate_codegen"]["artifact_sha256"]["cubin"] for record in records}),
                source=dict(qualification_revision=pin["qualification_revision"], upstream_revision=pin["upstream_revision"],
                            candidate_revision=plan["candidate"]["revision"], pin_sha256=binding["pin_sha256"],
                            manifest_sha256=binding["manifest_sha256"], extension_sha256=binding["extension_sha256"],
                            source_identity_sha256=binding["source_identity_sha256"], controller=pin["controller"],
                            prior_current_summary_sha256=binding["prior_current_summary_sha256"]),
                cohorts=dict(matched_seed_values=cohort_summary(plan, [record for record in records if record["seed"] in MATCHED_SEEDS]),
                             fresh_seed_values=cohort_summary(plan, [record for record in records if record["seed"] in FRESH_SEEDS])),
                matched_predecessor=matched,
                eligible_for_separate_future_performance_review=all(record["gate_passed"] for record in records) and matched["all_matched"],
                runtime_library_audit=maps, performance_collection=False,
                continuous_telemetry_collected=False,
                interpretation=dict(numerical_gate="All registered units must pass both-output exactness; no failed fixture may be skipped",
                                    source_hypothesis="When predecessor matching is admitted, the source-defined cast-boundary intervention is compared descriptively on authenticated matched inputs; it does not isolate every compiler/reduction difference or establish a sole cause",
                                    followup="Future performance-protocol review requires every one of 16 units exact and every predecessor match valid; it never follows automatically from report creation"),
                audit=dict(checks="Full matrix, strict raw JSON, closed supervisor, exact transported canonical bytes, source/pin/manifest/controller binding, requests/receipts/archive/artifact SHA and actual driver-map identities",
                           git_invoked=False, gpu_invoked=False, model_runtime_imported=False,
                           build_binary_rehashed=False,
                           limits="No new Linux ELF/library byte reads or Git-object revalidation; immutable manifest/pin and recorded runtime hashes are cross-checked against the preserved evidence",
                           input_inventory=dict(sorted(inputs.inventory.items()))))


def markdown(summary):
    first = summary["totals"]["first_pass"]
    same = summary["repeated_pass_agreement"]
    rejected = summary["unit_outcomes"].get("numerical_rejection", 0)
    conclusion = "completed negative result" if not summary["qualification_passed"] else "completed exact-output grid"
    lines = ["# Current-vLLM normalization-rounding ablation: " + conclusion, "",
             f"All **{summary['observed_units']}/{summary['registered_units']} registered units completed** with numerical rejection. "
             if rejected == summary["observed_units"] else
             f"All **{summary['observed_units']}/{summary['registered_units']} registered units completed**; {rejected} were numerical rejections. ",
             ("The late-rounding candidate did not pass" if not summary["qualification_passed"] else "The late-rounding candidate passed")
             + " the registered current eager C-operator compatibility gate. "
             "Completion of data collection is separate from passing numerical qualification.", "",
             f"There are **{summary['counts']['first_pass_fixture_comparisons']} first-pass fixture comparisons** and "
             f"{summary['counts']['matched_recheck_comparisons']} same-input rechecks: "
             f"**{summary['counts']['baseline_operator_invocations']} baseline and {summary['counts']['candidate_operator_invocations']} candidate norm invocations, "
             f"{summary['counts']['combined_norm_operator_invocations']} combined**. "
             "These counters are explicit implementation calls, not a profiler count of all CUDA kernels.", "",
             f"First-pass normalized-output mismatches total **{first['normalized_output_bit_mismatches']:,}**; "
             f"updated-residual mismatches total **{first['updated_residual_bit_mismatches']:,}**. "
             "The matched recheck totals are reported separately and are not added as independent observations.", "",
             "## Fixture results", "",
             f"| Fixture | First-pass cases passed / {summary['observed_units']} | Normalized mismatches, first pass | Normalized mismatches, recheck | Residual mismatches, each pass |",
             "|---|---:|---:|---:|---:|"]
    for row in summary["per_fixture_pass"]:
        if row["pass_index"] != 0:
            continue
        other = next(item for item in summary["per_fixture_pass"] if item["fixture"] == row["fixture"] and item["pass_index"] == 1)
        lines.append(f"| {row['fixture']} | {row['passed']} / {row['comparisons']} | {row['normalized_output_bit_mismatches']:,} | {other['normalized_output_bit_mismatches']:,} | {row['updated_residual_bit_mismatches']:,} / {other['updated_residual_bit_mismatches']:,} |")
    agreement = (f"All **{same['paired_cases']}/{same['paired_cases']}** fixture pairs have identical mismatch counts, first-difference records "
                 "and baseline/candidate output hashes plus candidate cubin hashes across the two passes." if same["all_pairs_identical"] else
                 "Pass agreement is partial: " + "; ".join(f"{name}: {count}/{same['paired_cases']}" for name, count in same["matching_cases"].items()) + ".")
    lines.extend(["", agreement + " This is a repeated binary-bound check, not an independent replication count.", "",
                  "## Complete row/seed matrix", "", "| Rows | Seed | Outcome | Baseline / candidate calls | First-pass normalized mismatches | Passed fixtures |",
                  "|---:|---:|---|---:|---:|---:|"])
    for unit in summary["units"]:
        lines.append(f"| {unit['rows']} | {unit['seed']} | {unit['status']} | {unit['baseline_call_count']} / {unit['candidate_call_count']} | {unit['first_pass_normalized_output_bit_mismatches']:,} | {unit['passed_fixtures']} / 8 |")
    lines.extend(["", "## Reused and fresh seed cohorts", "",
                  "| Cohort | Seeds | Units | Numerical grid passed | First-pass normalized / residual mismatches | Baseline / candidate calls |",
                  "|---|---|---:|---|---:|---:|"])
    for name, cohort in summary["cohorts"].items():
        values = cohort["totals"]["first_pass"]
        lines.append(f"| {name} | {', '.join(str(value) for value in cohort['seeds'])} | {cohort['units']} | {cohort['qualification_passed']} | "
                     f"{values['normalized_output_bit_mismatches']:,} / {values['updated_residual_bit_mismatches']:,} | "
                     f"{cohort['baseline_operator_invocations']} / {cohort['candidate_operator_invocations']} |")
    matched = summary["matched_predecessor"]
    lines.extend(["", "The 6500/6501 seed values are reused for a proposed paired ablation; 6700/6701 are fresh confirmation seed values. "
                  "These labels do not make repeated passes or the single GPU independent samples.", "",
                  "## Authenticated predecessor matching", "",
                  f"Paired-comparison admission: **{matched['all_matched']}**. "
                  f"Input-hash triplets match in {matched['matching_input_hash_triplets']}/{matched['expected_fixture_cases']} fixture cases; "
                  f"baseline-output hash pairs match in {matched['matching_baseline_output_hash_pairs']}/{matched['expected_baseline_output_hash_pairs']} passes. "
                  "Each output pair covers both normalized output and updated residual. Predecessor raw SHA256/size must match its reviewed summary inventory before any paired claim.", "",
                  "The reference identity checks require the same C-extension bytes, upstream source, software/toolchain, GPU/driver and build-evidence descriptors. "
                  "When those checks pass, the manifest difference is limited to candidate-inclusive source binding and explanatory metadata, with no changed C binary/build evidence. "
                  "A failed reference check blocks paired interpretation and remains visible in the summary. "
                  "Whole candidate source identities and manifest hashes are not required to be equal.", ""])
    if matched["all_matched"]:
        lines.extend(["| Fixture | Pass | Paired cases | Original normalized mismatches | Late-rounding normalized mismatches | Original / late residual mismatches |",
                      "|---|---:|---:|---:|---:|---:|"])
        for row in matched["paired_fixture_pass_contrasts"]:
            lines.append(f"| {row['fixture']} | {row['pass_index']} | {row['paired_cases']} | {row['predecessor_normalized_mismatches']:,} | "
                         f"{row['ablation_normalized_mismatches']:,} | {row['predecessor_residual_mismatches']:,} / {row['ablation_residual_mismatches']:,} |")
    else:
        lines.extend(["**Paired inference is blocked.** Failed identity/input/baseline matches remain in `summary.json`; "
                      "the new numerical results and raw records are retained. No paired aggregate contrast is emitted.", ""])
    source = summary["source"]
    maps = summary["runtime_library_audit"]
    lines.extend(["", "## Provenance and actual runtime observations", "",
                  f"- Qualification controller revision: `{source['qualification_revision']}`; all eight frozen controller files match the pin.",
                  f"- Upstream: `{source['upstream_revision']}`; ablation candidate: `{source['candidate_revision']}`.",
                  f"- Source pin SHA256: `{source['pin_sha256']}`.", f"- Manifest SHA256: `{source['manifest_sha256']}`.",
                  f"- Reviewed extension SHA256: `{source['extension_sha256']}`.",
                  "- The single H100/driver and Torch/Python/Triton environment match the embedded reviewed manifest in every unit.",
                  f"- The reviewed actual CUDA driver pathname-file hash and maps identity match in {maps['recorded_driver_identity_matches']}/{len(maps['stage_observations'])} stage observations; "
                  f"{maps['stub_path_observations']} observations contain CUDA stub paths. "
                  f"The runtime enforces {maps['runtime_enforced_driver_guard_checks']} guards at the first two stages; the final stage is an additional recorded observation.",
                  f"- The loaded extension mapping matches pathname/maps identity in {maps['extension_mapping_matches']}/{2 * summary['observed_units']} post-load/final observations.",
                  f"- Other native-library metadata has **{maps['metadata_unavailable_observations']} unavailable observations**, including container-inaccessible host-overlay `/raid/...` paths. "
                  f"There are {maps['unavailable_stage_observations']} wholly unavailable stages. The raw failures remain preserved; full native-library backing-file coverage is not claimed.", "",
                  "Pathname-file hashes identify observed backing-file metadata, not mapped-memory bytes. "
                  "The reporter cross-checks preserved hashes and does not newly read remote ELF/library bytes.", "",
                  "## Interpretation and limits", "",
                  "Fixtures with failure in every first-pass unit: "
                  + (", ".join("`" + row["fixture"] + "`" for row in summary["per_fixture_pass"] if row["pass_index"] == 0 and row["failed"] == row["comparisons"]) or "none")
                  + ". Fixtures passing every first-pass unit: "
                  + (", ".join("`" + row["fixture"] + "`" for row in summary["per_fixture_pass"] if row["pass_index"] == 0 and row["passed"] == row["comparisons"]) or "none") + ". "
                  "All registered fixtures remain in the decision. An exact updated residual does not override a failed normalized output.", "",
                  "This study tests a source-defined intervention that retains the historical residual update/reduction helpers and delays normalization rounding until the final BF16 store. "
                  "Authenticated matched outcomes describe whether this change repairs exactness on the observed fixtures; they do not establish a sole cause, isolate every compiler/reduction effect, "
                  "or establish default compiled/native-IR or serving-engine behavior.", "",
                  "No latency, throughput, speedup, continuous GPU utilization, power, VRAM-peak or energy measurement was collected by this qualification. "
                  "Point-in-time setup/device metadata does not establish campaign utilization. "
                  f"Prerequisites for separate future performance-protocol review: **{summary['eligible_for_separate_future_performance_review']}**. "
                  "This requires all 16 numerical units and all predecessor matches; it never authorizes or launches a performance study.", "",
                  "## Offline verification", "", "```sh", "python3 -B experiments/current-vllm-rounding-ablation/report.py --verify", "```", "",
                  "The standard-library reporter verifies the complete matrix, supervisor closes, original public-CLI requests, "
                  "raw SSH archives, extracted records/artifacts, transport receipts, source/manifest/pin bindings and driver observations. "
                  "Its summary includes SHA256/size inventory for every transport file and other input it reads. "
                  "It does not invoke Git, SSH, CUDA, Torch or Triton. Original Mac paths in the preserved config are historical metadata; they are not accessed.", ""])
    return "\n".join(lines).encode()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport-root", type=Path, default=RESULTS / "transport")
    parser.add_argument("--records", type=Path, default=RESULTS / "units/records")
    parser.add_argument("--source-pin", type=Path, default=RESULTS / "SOURCE_PIN.json")
    parser.add_argument("--manifest", type=Path, default=RESULTS / "BUILD_MANIFEST.json")
    parser.add_argument("--source-identity", type=Path, default=RESULTS / "SOURCE_IDENTITY.json")
    parser.add_argument("--predecessor-root", type=Path, default=PREDECESSOR)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    try:
        inputs = Inputs()
        inputs.read(Path(__file__))
        plan, config, binding, evidence, pin = validate_inputs(args, inputs)
        records = validate_attempts(args, inputs, plan, config, binding, evidence)
        matched = match_predecessor(args, inputs, plan, evidence, records)
        summary = summarize(plan, config, binding, evidence, pin, records, inputs, matched)
        generated = {"summary.json": json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n",
                     "REPORT.md": markdown(summary)}
        for name, data in generated.items():
            path = args.output / name
            if args.verify:
                require(path.is_file() and path.read_bytes() == data, "Generated report differs: " + str(path))
            else:
                c.atomic(path, data)
        print(json.dumps(dict(status="verified" if args.verify else "written", dataset_state=summary["dataset_state"],
                              qualification_passed=summary["qualification_passed"], units=summary["observed_units"],
                              all_predecessor_matches=matched["all_matched"],
                              audited_input_files=len(inputs.inventory), output=str(args.output))))
        return 0
    except Exception as exc:
        print(json.dumps(dict(status="audit_refused", type=type(exc).__name__, reason=str(exc))), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
