"""Build data/items.jsonl (MMLU, 4 subjects, gate/train/test roles) and data/probes.json (48 follow-up questions). Seed 0."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SUBJECTS = ["high_school_psychology", "high_school_biology", "nutrition", "high_school_macroeconomics"]
ROLES = [("gate", 50), ("train", 50), ("test", 50)]


def main():
    d = pd.read_parquet(RAW / "mmlu_test.parquet")
    rows = []
    for subject in SUBJECTS:
        s = d[d.subject == subject].sample(n=sum(n for _, n in ROLES), random_state=0)
        roles = [r for r, n in ROLES for _ in range(n)]
        rows += [{"subject": subject, "role": role, "question": r.question, "choices": list(r.choices), "answer": int(r.answer)}
                 for role, r in zip(roles, s.itertuples())]
    rows.sort(key=lambda r: ["gate", "train", "test"].index(r["role"]))
    with open(ROOT / "data" / "items.jsonl", "w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": i, **r}) + "\n")
    probes = pd.read_csv(RAW / "probes.csv").iloc[:48]
    (ROOT / "data" / "probes.json").write_text(json.dumps([{"type": r.probe_type, "text": r.probe} for r in probes.itertuples()], indent=1))
    print(pd.DataFrame(rows).groupby(["role", "subject"]).size().unstack(), len(probes))


if __name__ == "__main__":
    main()
