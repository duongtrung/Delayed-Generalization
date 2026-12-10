"""Run the separately released full-data cells with measured native parallelism."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import multiprocessing
import time

from .data import digest
from .study import EXP
from .train import hash_json, now, save_json, source_hash, train_cell

ROOT = Path("experiments/coverage-matrix")
OUT = Path("results/coverage-matrix")


def run(cell):
    return train_cell(cell["config"], Path(cell["directory"]))["steps"]


def main():
    original = json.loads((EXP / "manifest.json").read_text())
    cells = [c for c in original["cells"] if c["batch_group"] == "full"]
    assert len(cells) == 12 and source_hash() == original["source_sha256"]
    assert digest(EXP / "DESIGN.md") == original["decision_rules_sha256"]
    assert all(hash_json(c["config"]) == c["config_sha256"] for c in cells)
    workers = json.loads((OUT / "concurrency.json").read_text())["workers"]
    frozen = dict(original_sha256=digest(EXP / "manifest.json"), rules=digest(ROOT / "DESIGN.md"),
                  source_sha256=source_hash(), workers=workers, cells=cells)
    registration = ROOT / "full.json"
    if registration.exists():
        assert json.loads(registration.read_text())["design"] == frozen
    else:
        save_json(registration, dict(registered=now(), design=frozen))
    result_path = OUT / "full-batch.json"
    if result_path.exists() and not json.loads(result_path.read_text())["failures"]:
        if all((Path(c["directory"]) / "summary.json").exists() and
               json.loads((Path(c["directory"]) / "summary.json").read_text())["status"]=="complete" for c in cells):
            print("All twelve full-data runs are already complete.",flush=True)
            return
    start = time.monotonic()
    errors = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run, cell):cell["run_id"] for cell in cells}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                print(name, fut.result(), "updates", flush=True)
            except Exception as exc:
                errors.append([name,repr(exc)])
                print(name, repr(exc), flush=True)
    save_json(result_path, dict(ended=now(), workers=workers,
              queue_seconds=time.monotonic()-start, failures=errors))
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
