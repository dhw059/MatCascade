from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .screening import class_counts, split_final


EXPECTED = {
    "candidate_1251": 1251,
    "candidate_124": 124,
    "final_pass": 97,
    "final_fail": 27,
    "efs_structures": 916,
    "efs_force_components": 1470372,
    "efs_stress_components": 5496,
}

FUNNEL_CONFIG_KEYS = {
    "generated_space": "generated",
    "formation_energy_screen": "formation_energy",
    "static_property_screen": "static_properties",
    "electrochemical_mechanical_screen": "electrochemical_mechanical",
    "transport_prescreen": "transport_prescreen",
    "final_conductivity_consensus": "final_pass",
}

EXPECTED_MAIN_FIGURES = {
    "Figure_1_hierarchical_screening_framework.jpg",
    "Figure_2_model_selection_ablation.png",
    "Figure_3_MP_common_SSE.png",
    "Figure_4_workflow.png",
    "Figure_5_Alex_filter_transport_landscape.png",
    "Figure_6_literature_consistency.png",
    "Figure_7_representative_mechanisms_only.png",
    "Figure_8_Li3BO3_derived_completed_results.png",
}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_ids(rows: Iterable[dict[str, str]], field: str = "ids") -> tuple[list[str], bool]:
    values = [str(row.get(field, "")) for row in rows]
    return values, len(values) == len(set(values)) and all(values)


def _cif_map(folder: Path) -> tuple[dict[str, Path], list[str]]:
    result: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in sorted(folder.glob("*.cif")):
        material_id = path.name.split("_", 1)[0]
        if material_id in result:
            duplicates.append(material_id)
        result[material_id] = path
    return result, duplicates


def _same_number(left: Any, right: Any, *, atol: float = 1.0e-12) -> bool:
    try:
        a = float(left)
        b = float(right)
    except (TypeError, ValueError):
        return False
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=0.0, abs_tol=atol)


def _check_checksum_inventory(root: Path, errors: list[str]) -> int:
    checksum_path = root / "checksums.sha256"
    listed: dict[str, str] = {}
    for line_number, line in enumerate(checksum_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            digest, relative = line.split("  ", 1)
        except ValueError:
            errors.append(f"invalid checksum line {line_number}")
            continue
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            errors.append(f"invalid SHA-256 on checksum line {line_number}")
            continue
        if relative in listed:
            errors.append(f"duplicate checksum path: {relative}")
        listed[relative] = digest

    actual = {
        path.relative_to(root).as_posix()
        for folder_name in ("data", "figures")
        for path in (root / folder_name).rglob("*")
        if path.is_file()
    }
    missing = sorted(actual - set(listed))
    extra = sorted(set(listed) - actual)
    if missing:
        errors.append(f"files missing from checksum inventory: {missing[:5]}")
    if extra:
        errors.append(f"checksum paths not present in release: {extra[:5]}")
    for relative in sorted(actual & set(listed)):
        if sha256(root / relative) != listed[relative]:
            errors.append(f"checksum mismatch: {relative}")
    return len(listed)


def _check_model_artifacts(
    root: Path,
    errors: list[str],
    warnings: list[str],
) -> tuple[int, int, int]:
    """Validate upstream revision pins and external-artifact identities."""
    manifest = _json(root / "environment/model_artifacts.json")
    software = manifest.get("software", {})
    artifacts = manifest.get("external_artifacts", {})
    if not isinstance(software, dict) or not software:
        errors.append("model artifact manifest has no software entries")
        software = {}
    if not isinstance(artifacts, dict) or not artifacts:
        errors.append("model artifact manifest has no external-artifact entries")
        artifacts = {}

    for name, record in software.items():
        if not isinstance(record, dict):
            errors.append(f"invalid software artifact record: {name}")
            continue
        commit = str(record.get("commit", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            errors.append(f"invalid pinned commit for {name}")
        repository = str(record.get("repository", ""))
        if not repository.startswith("https://"):
            errors.append(f"non-HTTPS repository URL for {name}")
        patch_relative = record.get("compatibility_patch")
        patch_digest = record.get("compatibility_patch_sha256")
        if patch_relative or patch_digest:
            patch_path = root / str(patch_relative)
            if not patch_path.is_file():
                errors.append(f"missing compatibility patch for {name}: {patch_relative}")
            elif not re.fullmatch(r"[0-9a-f]{64}", str(patch_digest)):
                errors.append(f"invalid compatibility-patch digest for {name}")
            elif sha256(patch_path) != patch_digest:
                errors.append(f"compatibility-patch digest mismatch for {name}")

    for name, record in artifacts.items():
        if not isinstance(record, dict):
            errors.append(f"invalid external artifact record: {name}")
            continue
        if not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256", ""))):
            errors.append(f"invalid external-artifact digest for {name}")
        try:
            valid_size = int(record.get("size_bytes", 0)) > 0
        except (TypeError, ValueError):
            valid_size = False
        if not valid_size:
            errors.append(f"invalid external-artifact size for {name}")
        if record.get("distributed_here") is not False:
            errors.append(f"external artifact must declare distributed_here=false: {name}")
    unresolved = manifest.get("unresolved_for_end_to_end_rerun", [])
    if not isinstance(unresolved, list):
        errors.append("model artifact manifest unresolved list is invalid")
        unresolved = []
    if unresolved:
        warnings.append(
            f"end-to-end rerun still has {len(unresolved)} unresolved external inputs; "
            "see environment/model_artifacts.json"
        )
    return len(software), len(artifacts), len(unresolved)


def _check_markdown_links(root: Path, errors: list[str]) -> None:
    link_pattern = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
    for path in sorted(root.rglob("*.md")):
        if ".git" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for target in link_pattern.findall(text):
            clean = target.strip().strip("<>").split("#", 1)[0]
            if not clean or clean.startswith(("http://", "https://", "mailto:")):
                continue
            if not (path.parent / clean).resolve().exists():
                errors.append(f"broken Markdown link in {path.relative_to(root)}: {target}")


def audit_release(repo: str | Path) -> dict[str, Any]:
    root = Path(repo).resolve()
    errors: list[str] = []
    warnings: list[str] = []

    manifest_1251 = _csv(root / "data/candidates/node_1251_manifest.csv")
    candidates = _json(root / "data/candidates/candidates_124.json")
    final = _json(root / "data/candidates/final_97.json")
    failed = _json(root / "data/candidates/below_threshold_27.json")

    manifest_ids, manifest_unique = _unique_ids(manifest_1251)
    if len(manifest_1251) != EXPECTED["candidate_1251"]:
        errors.append(f"node_1251_manifest: {len(manifest_1251)}")
    if not manifest_unique:
        errors.append("node_1251_manifest IDs are empty or duplicated")
    for row in manifest_1251:
        expected_name = f"{row.get('ids')}_{row.get('formula')}.cif"
        if row.get("inventory_filename") != expected_name:
            errors.append(f"1,251 manifest filename mismatch: {row.get('ids')}")
            break

    if not isinstance(candidates, dict) or len(candidates) != EXPECTED["candidate_124"]:
        errors.append(f"candidates_124: {len(candidates) if isinstance(candidates, dict) else 'not-a-dict'}")

    config = _json(root / "configs/submission_workflow.json")
    threshold = float(config["thresholds"]["final_conductivity_strictly_greater_than_mS_cm"])
    field = str(config["canonical_final_field"])
    recomputed_pass, recomputed_fail = split_final(candidates, threshold, field)
    if len(recomputed_pass) != EXPECTED["final_pass"] or len(recomputed_fail) != EXPECTED["final_fail"]:
        errors.append(f"final split: {len(recomputed_pass)}/{len(recomputed_fail)}")
    if set(final) != set(recomputed_pass):
        errors.append("final_97 IDs differ from the recomputed strict split")
    if set(failed) != set(recomputed_fail):
        errors.append("below_threshold_27 IDs differ from the recomputed split")
    if any(final.get(mid) != candidates.get(mid) for mid in final):
        errors.append("final_97 contains records that differ from candidates_124")
    if any(failed.get(mid) != candidates.get(mid) for mid in failed):
        errors.append("below_threshold_27 contains records that differ from candidates_124")
    for material_id, record in candidates.items():
        expected_flag = material_id in recomputed_pass
        if record.get("conductivity_300K_pass_0p1") is not expected_flag:
            errors.append(f"stored final-pass flag mismatch: {material_id}")
            break

    for stem, records in (
        ("candidates_124", candidates),
        ("final_97", final),
        ("below_threshold_27", failed),
    ):
        rows = _csv(root / f"data/candidates/{stem}.csv")
        row_ids, unique = _unique_ids(rows)
        if not unique or row_ids != list(records):
            errors.append(f"{stem}.csv ID order differs from canonical JSON")
        if any(row.get("formula") != str(records[row["ids"]].get("formula")) for row in rows if row.get("ids") in records):
            errors.append(f"{stem}.csv formula differs from canonical JSON")

    cif124, duplicate_cif124 = _cif_map(root / "data/structures/candidates_124")
    cif97, duplicate_cif97 = _cif_map(root / "data/structures/final_97")
    if duplicate_cif124 or set(cif124) != set(candidates):
        errors.append(f"candidate CIF ID coverage mismatch: files={len(cif124)} duplicates={duplicate_cif124}")
    if duplicate_cif97 or set(cif97) != set(final):
        errors.append(f"final CIF ID coverage mismatch: files={len(cif97)} duplicates={duplicate_cif97}")
    for material_id, final_path in cif97.items():
        if material_id in cif124 and final_path.read_bytes() != cif124[material_id].read_bytes():
            errors.append(f"final CIF differs from candidate CIF: {material_id}")
            break

    transport = _csv(root / "data/validation/transport/conductivity124_diagnostics.csv")
    transport_ids, transport_unique = _unique_ids(transport)
    if not transport_unique or set(transport_ids) != set(candidates):
        errors.append("transport diagnostics do not cover the 124 candidate IDs exactly")
    for row in transport:
        material_id = row.get("ids", "")
        if material_id in candidates and not _same_number(
            row.get("conductivity_300K_mS_cm"), candidates[material_id].get(field)
        ):
            errors.append(f"transport/candidate conductivity mismatch: {material_id}")
            break

    bvse = _csv(root / "data/validation/bvse/final97_status_and_results.csv")
    bvse_ids, bvse_unique = _unique_ids(bvse)
    if len(bvse) != 97 or not bvse_unique or set(bvse_ids) != set(final):
        errors.append("final BVSE table does not cover final_97 exactly")
    status = Counter(row.get("status", "") for row in bvse)
    if status.get("not_applicable") != 1 or status.get("ok", 0) + status.get("bvse_only_ok", 0) != 96:
        errors.append(f"unexpected BVSE status counts: {dict(status)}")

    broad_bvse = _csv(root / "data/validation/bvse/broad_pool_results_123.csv")
    broad_ids, broad_unique = _unique_ids(broad_bvse)
    broad_success = sum(row.get("status") in {"ok", "bvse_only_ok"} for row in broad_bvse)
    if len(broad_bvse) != 123 or broad_success != 123 or not broad_unique:
        errors.append(f"broad BVSE coverage: rows={len(broad_bvse)} successful={broad_success}")
    if not set(broad_ids).issubset(candidates):
        errors.append("broad BVSE table contains IDs outside candidates_124")

    metrics = _json(root / "data/validation/efs/metrics.json")
    for key, expected in (
        ("n_structures", EXPECTED["efs_structures"]),
        ("n_force_components", EXPECTED["efs_force_components"]),
        ("n_stress_components", EXPECTED["efs_stress_components"]),
    ):
        if int(metrics.get(key, -1)) != expected:
            errors.append(f"EFS {key}: {metrics.get(key)}")
    prediction_manifest = _csv(root / "data/validation/efs/prediction_manifest.csv")
    manifest_indices = [row.get("index", "") for row in prediction_manifest]
    if len(prediction_manifest) != EXPECTED["efs_structures"] or len(set(manifest_indices)) != len(manifest_indices):
        errors.append("EFS prediction manifest count/index uniqueness mismatch")
    try:
        force_components = sum(int(row["n_atoms"]) * 3 for row in prediction_manifest)
    except (KeyError, ValueError):
        force_components = -1
    if force_components != EXPECTED["efs_force_components"]:
        errors.append(f"EFS manifest-implied force components: {force_components}")
    level_counts = Counter(row.get("construction_level", "") for row in prediction_manifest)
    metric_level_counts = {str(key): int(value) for key, value in metrics.get("level_counts", {}).items()}
    if dict(level_counts) != metric_level_counts:
        errors.append("EFS construction-level counts differ between manifest and metrics")
    grouped_levels = {
        row.get("construction_level", ""): int(row.get("n_structures", -1))
        for row in _csv(root / "data/validation/efs/group_by_level.csv")
    }
    if grouped_levels != dict(level_counts):
        errors.append("EFS group_by_level counts differ from prediction manifest")

    funnel = _json(root / "data/funnel/screening_funnel.json")
    funnel_csv = _csv(root / "data/funnel/screening_funnel.csv")
    stages = funnel.get("stages", [])
    if [str(row.get("stage")) for row in stages] != [row.get("stage") for row in funnel_csv]:
        errors.append("funnel JSON/CSV stage order differs")
    for row in stages:
        stage = str(row.get("stage"))
        config_key = FUNNEL_CONFIG_KEYS.get(stage)
        if config_key and int(row.get("candidate_count", -1)) != int(config["screening_counts"][config_key]):
            errors.append(f"funnel/config count mismatch: {stage}")

    checksum_entries = _check_checksum_inventory(root, errors)
    software_pins, external_artifacts, unresolved_inputs = _check_model_artifacts(
        root, errors, warnings
    )
    _check_markdown_links(root, errors)

    main_figures = {
        path.name for path in (root / "figures/main").iterdir() if path.is_file()
    }
    if main_figures != EXPECTED_MAIN_FIGURES:
        errors.append(
            "main-figure set differs from the eight manuscript figures: "
            f"missing={sorted(EXPECTED_MAIN_FIGURES - main_figures)} "
            f"extra={sorted(main_figures - EXPECTED_MAIN_FIGURES)}"
        )

    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project_version = str(project.get("project", {}).get("version", ""))
    citation_text = (root / "CITATION.cff").read_text(encoding="utf-8")
    citation_version = re.search(r"^version:\s*([^\s]+)\s*$", citation_text, re.MULTILINE)
    if citation_version is None or citation_version.group(1) != project_version:
        errors.append("CITATION.cff version differs from pyproject.toml")
    citation_author_block = citation_text.split("\nauthors:\n", 1)[-1].split(
        "\nkeywords:\n", 1
    )[0]
    citation_authors = [
        f"{given} {family}"
        for family, given in re.findall(
            r"^\s*- family-names:\s*([^\n]+)\n\s+given-names:\s*([^\n]+)$",
            citation_author_block,
            re.MULTILINE,
        )
    ]
    project_authors = [
        str(author.get("name", "")) for author in project.get("project", {}).get("authors", [])
    ]
    if citation_authors != project_authors:
        errors.append("CITATION.cff authors differ from pyproject.toml")

    # Build these strings in pieces so this audit source does not flag itself.
    local_markers = ("/" + "vepfs-", "C:" + "/paper8", "D:" + "/deep")
    secret_patterns = (
        re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
        re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"AIza[0-9A-Za-z_-]{35}"),
        re.compile(
            r"(?i)(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*"
            r"['\"][A-Za-z0-9_./+=-]{16,}['\"]"
        ),
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    )
    text_suffixes = (
        "*.json",
        "*.csv",
        "*.md",
        "*.py",
        "*.yml",
        "*.yaml",
        "*.toml",
        "*.txt",
        "*.example",
        "*.cfg",
        "*.ini",
        "*.patch",
        "*.ps1",
        "*.sh",
        "*.cff",
        ".env",
        ".env.*",
        ".gitignore",
        "Dockerfile",
        "Makefile",
    )
    for suffix in text_suffixes:
        for path in root.rglob(suffix):
            if ".git" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if any(marker in text for marker in local_markers):
                errors.append(f"local absolute path leaked into {path.relative_to(root)}")
            if any(pattern.search(text) for pattern in secret_patterns):
                errors.append(f"credential-like text found in {path.relative_to(root)}")

    symlinks = [path for path in root.rglob("*") if path.is_symlink() and ".git" not in path.parts]
    if symlinks:
        errors.extend(f"release symlink not allowed: {path.relative_to(root)}" for path in symlinks)
    large = [
        path
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts and path.stat().st_size >= 95_000_000
    ]
    if large:
        errors.extend(f"GitHub-size risk: {path.relative_to(root)}" for path in large)

    forbidden_patterns = (
        "*.pth",
        "*.pt",
        "*.ckpt",
        "*.onnx",
        "*.pem",
        "*.key",
        "*.p12",
        "*.pfx",
        ".env",
        "id_rsa*",
        "id_ed25519*",
        "POTCAR*",
    )
    forbidden = {
        path
        for pattern in forbidden_patterns
        for path in root.rglob(pattern)
        if ".git" not in path.parts and path.is_file()
    }
    allowed_env_templates = {".env.example", ".env.sample", ".env.template"}
    forbidden.update(
        path
        for path in root.rglob(".env*")
        if ".git" not in path.parts
        and path.is_file()
        and path.name not in allowed_env_templates
    )
    if forbidden:
        errors.extend(
            f"private/heavy artifact included: {path.relative_to(root)}"
            for path in sorted(forbidden)
        )

    if not any((root / name).is_file() for name in ("LICENSE", "LICENSE.txt", "LICENSE.md")):
        warnings.append("no public license has been selected")

    final_classes = class_counts(final.values())
    if final_classes != {"halide": 94, "oxide": 2, "borohydride": 1}:
        warnings.append(f"final chemistry counts: {final_classes}")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "node_1251": len(manifest_ids),
            "candidates_124": len(candidates),
            "final_pass": len(recomputed_pass),
            "final_fail": len(recomputed_fail),
            "candidate_cifs": len(cif124),
            "final_cifs": len(cif97),
            "transport_rows": len(transport),
            "bvse_status": dict(status),
            "broad_bvse_success": broad_success,
            "efs_manifest_rows": len(prediction_manifest),
            "checksum_entries": checksum_entries,
            "main_figures": len(main_figures),
            "software_pins": software_pins,
            "external_artifact_digests": external_artifacts,
            "unresolved_external_inputs": unresolved_inputs,
            "final_classes": final_classes,
        },
    }
