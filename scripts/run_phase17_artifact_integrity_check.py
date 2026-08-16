#!/usr/bin/env python3
"""Phase 17 -- verify every important frozen artifact's CURRENT sha256
still matches the hash recorded in the manifest that first produced or
consumed it. Explicit label->path mapping (not fuzzy matching) built from
the actual manifest contents. Read-only: never overwrites a reference
artifact; only reports discrepancies.

python scripts/run_phase17_artifact_integrity_check.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LOG_DIR = Path("experiments/logs")
DATA_DIR = Path("data/ramdocs")
OUT_PATH = LOG_DIR / "phase17_artifact_integrity_check.json"

# label (as it appears in one or more manifests' input_files_sha256) -> actual file path
LABEL_TO_PATH = {
    "phase4_agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "phase4_agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "phase4_agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
    "phase5_clustering": LOG_DIR / "phase5_clustering_test_full.jsonl",
    "b1_majority_vote": LOG_DIR / "b1_majority_vote_test.jsonl",
    "b1": LOG_DIR / "b1_majority_vote_test.jsonl",
    "b2_confidence_weighted": LOG_DIR / "b2_confidence_weighted_test.jsonl",
    "b2": LOG_DIR / "b2_confidence_weighted_test.jsonl",
    "b3_evidence_quality": LOG_DIR / "b3_evidence_quality_test.jsonl",
    "b3_evidence_quality_for_diagnostic_only": LOG_DIR / "b3_evidence_quality_test.jsonl",
    "b3_evidence_quality_phase8": LOG_DIR / "b3_evidence_quality_test.jsonl",
    "b3": LOG_DIR / "b3_evidence_quality_test.jsonl",
    "b4_persistent_trust": LOG_DIR / "b4_persistent_trust_test.jsonl",
    "b4": LOG_DIR / "b4_persistent_trust_test.jsonl",
    "b5_challenge": LOG_DIR / "b5_challenge_test.jsonl",
    "b5_challenge_phase10": LOG_DIR / "b5_challenge_test.jsonl",
    "phase11_retrieval": LOG_DIR / "phase11_retrieval_test_full.jsonl",
    "phase12_verification": LOG_DIR / "phase12_verification_test.jsonl",
    "ramdocs_test": DATA_DIR / "RAMDocs_test.jsonl",
    "split": DATA_DIR / "splits_seed42.json",
    "b1_majority_vote_test.jsonl": LOG_DIR / "b1_majority_vote_test.jsonl",
    "b4_persistent_trust_test.jsonl": LOG_DIR / "b4_persistent_trust_test.jsonl",
    "phase4_independent_test_agent_a.jsonl": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "phase4_independent_test_agent_b.jsonl": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "phase4_independent_test_agent_c.jsonl": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
    "phase5_clustering_test_full.jsonl": LOG_DIR / "phase5_clustering_test_full.jsonl",
    "holdout_agent_a": LOG_DIR / "phase16_holdout_agent_agent_a.jsonl",
    "holdout_agent_b": LOG_DIR / "phase16_holdout_agent_agent_b.jsonl",
    "holdout_agent_c": LOG_DIR / "phase16_holdout_agent_agent_c.jsonl",
}


def sha256_of(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest_paths = sorted(LOG_DIR.glob("*manifest*.json"))
    checks = []
    unresolved_labels = set()

    for mpath in manifest_paths:
        try:
            manifest = json.loads(mpath.read_text())
        except json.JSONDecodeError:
            continue
        hash_dicts = {k: v for k, v in manifest.items() if "sha256" in k.lower() and isinstance(v, dict)}
        flat_hash_fields = {k: v for k, v in manifest.items() if "sha256" in k.lower() and isinstance(v, str) and len(v) == 64}

        for field_name, entries in hash_dicts.items():
            for label, recorded_hash in entries.items():
                if not (isinstance(recorded_hash, str) and len(recorded_hash) == 64):
                    continue
                path = LABEL_TO_PATH.get(label)
                if path is None:
                    unresolved_labels.add(label)
                    continue
                current_hash = sha256_of(path)
                checks.append({
                    "manifest": mpath.name, "field": field_name, "label": label, "path": str(path),
                    "recorded_sha256": recorded_hash, "current_sha256": current_hash,
                    "match": current_hash == recorded_hash,
                })

        # split_file_sha256 / other flat top-level hash fields (single file, not a dict)
        for field_name, recorded_hash in flat_hash_fields.items():
            if "split" in field_name.lower():
                path = DATA_DIR / "splits_seed42.json"
                current_hash = sha256_of(path)
                checks.append({
                    "manifest": mpath.name, "field": field_name, "label": field_name, "path": str(path),
                    "recorded_sha256": recorded_hash, "current_sha256": current_hash,
                    "match": current_hash == recorded_hash,
                })

    mismatches = [c for c in checks if not c["match"]]
    summary = {
        "n_manifests_scanned": len(manifest_paths),
        "n_hash_checks": len(checks),
        "n_mismatches": len(mismatches),
        "all_clear": len(mismatches) == 0,
        "unresolved_labels_not_in_lookup_table": sorted(unresolved_labels),
        "mismatches": mismatches,
    }
    OUT_PATH.write_text(json.dumps({**summary, "all_checks": checks}, indent=2))
    print(json.dumps(summary, indent=2))
    if mismatches:
        print(f"\nFAILED: {len(mismatches)} artifact(s) differ from their manifest-recorded hash.")
        sys.exit(1)
    print(f"\nPASSED: all {len(checks)} manifest-recorded hashes match current on-disk files exactly.")
    print(f"Result: {OUT_PATH}")


if __name__ == "__main__":
    main()
