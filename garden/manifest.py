"""Run state is explicit; a failed stage never seals a successful run."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

from .config import SOURCE_ROOT
from .defaults import STAGES


def file_identity(path):
    p = Path(path)
    stat = p.stat()
    return {"path": str(p), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


class Run:
    def __init__(self, plan):
        self.root = Path(plan.output_dir)
        self.root.mkdir(parents=True, exist_ok=False)
        digest = hashlib.sha256()
        for folder in (SOURCE_ROOT / "garden", SOURCE_ROOT / "third_party"):
            for path in sorted(folder.rglob("*.py")):
                digest.update(path.relative_to(SOURCE_ROOT).as_posix().encode())
                digest.update(path.read_bytes())
        self.data = {"schema_version": 1, "status": "RUNNING", "created_at": datetime.now(timezone.utc).isoformat(), "source_commit": json.loads((SOURCE_ROOT / "provenance.json").read_text())["source_commit"], "python_source_sha256": digest.hexdigest(), "python": platform.python_version(), "plan": plan.to_dict(), "inputs": [file_identity(p) for p in plan.images], "weights": {k: file_identity(p) for k, p in plan.weights.items() if Path(p).is_file()}, "stages": {name: {"status": "NOT_STARTED"} for name in STAGES}}
        self.save()

    def save(self):
        target = self.root / "manifest.json"
        pending = target.with_suffix(".json.tmp")
        pending.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pending.replace(target)

    @contextmanager
    def stage(self, name):
        expected = next((n for n in STAGES if self.data["stages"][n]["status"] != "COMPLETE"), None)
        if name != expected:
            raise ValueError(f"Invalid stage order: expected {expected}, got {name}")
        state = self.data["stages"][name]
        state["status"] = "RUNNING"
        self.save()
        try:
            yield state
        except BaseException as error:
            state.update(status="ERROR", error=f"{type(error).__name__}: {error}")
            self.data["status"] = "INCOMPLETE"
            self.save()
            raise
        state["status"] = "COMPLETE"
        self.save()

    def finish(self, outputs, completing_stage=None):
        if any(s["status"] != "COMPLETE" and not (name == completing_stage == STAGES[-1] and s["status"] == "RUNNING") for name, s in self.data["stages"].items()):
            raise RuntimeError("Cannot complete a run with unfinished stages")
        self.data["outputs"] = {k: file_identity(v) for k, v in outputs.items()}
        if completing_stage is not None:
            self.data["stages"][completing_stage]["status"] = "COMPLETE"
        self.data["status"] = "COMPLETE"
        self.save()

