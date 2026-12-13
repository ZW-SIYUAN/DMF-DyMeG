"""Example external baseline. Only the Python standard library is required."""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def main(request: Path) -> None:
    spec = json.loads(request.read_text(encoding="utf-8"))
    if spec["version"] != 1 or spec["mode"] != "per_env_separate":
        raise ValueError("Expected a version 1 per-environment request.")
    groups = defaultdict(list)
    with open(spec["training"], newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        for row in reader:
            groups[row[spec["environment"]]].append(row)
    rng = random.Random(spec["seed"])
    with open(spec["synthetic"], "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for rows in groups.values():
            for _ in range(spec["rows_per_env"]):
                row = dict(rng.choice(rows))
                row["reading"] = float(row["reading"]) + rng.gauss(0, spec["options"]["noise"])
                writer.writerow(row)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
