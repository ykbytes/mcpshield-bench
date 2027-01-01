.PHONY: test licenses scorecard diagrams secret-scan

test:
	python3 -m unittest discover -s tests -v

licenses:
	python3 -c 'import json; from pathlib import Path; from synapseguard.license_gate import is_allowed_for_train; rows = [json.loads(l) for l in Path("manifests/datasets.jsonl").read_text().splitlines() if l.strip()]; tr = [r for r in rows if r.get("role") in {"train", "train_val_cal_idtest"}]; bad = [r for r in tr if not is_allowed_for_train(r.get("license", ""))]; assert tr and not bad, f"Disallowed: {bad}"; print(f"SPDX OK: {len(tr)} training sources")'

scorecard:
	python3 scripts/build_scorecard.py

diagrams:
	python3 scripts/generate_diagrams.py

secret-scan:
	! grep -rnE '(github_pat_[A-Za-z0-9_]{16,}|gh[pou]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})' --exclude-dir=.git --exclude='*test*' --exclude='egress_firewall.py' .
