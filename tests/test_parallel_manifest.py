import hashlib
import json
from pathlib import Path

from packcheck import dataset, manifest


def tree(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "manifest.json"}


def test_parallel_build_is_byte_identical_to_sequential(tmp_path):
    a = dataset.build(tmp_path / "seq", groups=6, seed=3, workers=1)
    b = dataset.build(tmp_path / "par", groups=6, seed=3, workers=3)
    assert a == b
    ta, tb = tree(tmp_path / "seq"), tree(tmp_path / "par")
    assert ta == tb and len(ta) == 6 * 3 + 2      # 18 images + tasks.jsonl + build_report.json


def test_dataset_manifest_records_provenance(tmp_path):
    out = tmp_path / "d"
    dataset.build(out, groups=2, seed=1)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["kind"] == "dataset" and m["config"]["seed"] == 1 and m["config"]["groups"] == 2
    assert m["dataset"]["tasks_jsonl_sha256"] == hashlib.sha256((out / "tasks.jsonl").read_bytes()).hexdigest()
    assert m["libraries"]["numpy"] and m["libraries"]["Pillow"] and m["python"]


def test_manifest_never_stores_secrets():
    m = manifest.build_manifest("evaluation", {"api_key": "sk-x", "GEMINI_API_KEY": "sk-y",
                                               "token": "t", "max_output_tokens": 64, "seed": 1})
    assert m["config"] == {"max_output_tokens": 64, "seed": 1}
    assert "sk-" not in json.dumps(m)
