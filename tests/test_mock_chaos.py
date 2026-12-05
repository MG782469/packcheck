"""Offline end-to-end evaluation through the mock provider, plus fault injection.

No network and no API key: every test drives the real `evaluate.run` loop
(payload building, leak guard, hard deadline, retry/backoff, strict parsing,
scoring, resume) against `packcheck.mock`.
"""
import json
import time
from pathlib import Path
from collections import Counter
from types import SimpleNamespace

import pytest

from packcheck import dataset, evaluate, mock


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    out = tmp_path_factory.mktemp("mockds") / "d"
    dataset.build(out, groups=4, seed=11)        # one group per family, 12 images
    return out


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(evaluate, "BACKOFF", (0, 0, 0))
    mock._attempts.clear()


def args_for(ds, out, model, **kw):
    a = dict(dataset=str(ds), out=str(out), provider="mock", model=model, condition="image",
             tasks=None, families=None, max_requests=10 ** 6, max_output_tokens=256,
             timeout=30, service_retries=3, repeat_id=0, retry_errors=False, dry_run=False,
             prompt_style="standard")
    a.update(kw)
    return SimpleNamespace(**a)


def rows(path):
    return evaluate.read_jsonl(path)


def test_mock_pixel_end_to_end_is_perfect(ds, tmp_path):
    out = tmp_path / "pixel.jsonl"
    evaluate.run(args_for(ds, out, "mock-pixel"))
    r = rows(out)
    assert len(r) == 12
    assert all(x["status"] == "completed" and x["correct"] for x in r)
    m = json.loads(Path(str(out) + ".manifest.json").read_text(encoding="utf-8"))
    assert len(m) == 1 and m[0]["config"]["model"] == "mock-pixel" and m[0]["config"]["planned_requests"] == 12
    rep = evaluate.summarize([out])["reports"]
    assert len(rep) == 1 and rep[0]["accuracy"] == 1.0


def test_mock_facts_and_no_image_conditions(ds, tmp_path):
    evaluate.run(args_for(ds, tmp_path / "f.jsonl", "mock-pixel", condition="facts"))
    assert all(x["correct"] for x in rows(tmp_path / "f.jsonl"))
    evaluate.run(args_for(ds, tmp_path / "n.jsonl", "mock-pixel", condition="no_image"))
    assert {x["status"] for x in rows(tmp_path / "n.jsonl")} == {"abstention"}


def test_resume_never_rerolls_completed_answers(ds, tmp_path):
    out = tmp_path / "r.jsonl"
    evaluate.run(args_for(ds, out, "mock-pixel", max_requests=5))
    assert len(rows(out)) == 5
    evaluate.run(args_for(ds, out, "mock-pixel"))          # picks up the other 7
    assert len(rows(out)) == 12
    res = evaluate.run(args_for(ds, out, "mock-pixel"))
    assert res["planned"] == 0 and len(rows(out)) == 12
    assert len({x["run_key"] for x in rows(out)}) == 12


def test_429_is_retried_then_succeeds(ds, tmp_path):
    out = tmp_path / "429.jsonl"
    evaluate.run(args_for(ds, out, "mock-429"))
    r = rows(out)
    assert all(x["status"] == "completed" and x["correct"] for x in r)
    assert all(x["automatic_retries"] == 1 for x in r)


def test_persistent_503_exhausts_retries_and_can_be_retried_later(ds, tmp_path):
    out = tmp_path / "503.jsonl"
    evaluate.run(args_for(ds, out, "mock-503", max_requests=3))
    r = rows(out)
    assert [x["status"] for x in r] == ["http_error"] * 3
    assert all(x["http_status"] == 503 and x["automatic_retries"] == 3 for x in r)
    assert all(x["correct"] is None for x in r)            # a service failure is not a wrong answer
    plan = evaluate.run(args_for(ds, out, "mock-503", max_requests=3, retry_errors=True, dry_run=True))
    assert plan["planned"] == 3
    plan = evaluate.run(args_for(ds, out, "mock-503", max_requests=3, dry_run=True))
    assert plan["planned"] == 3 and set(plan["tasks"]).isdisjoint({x["task_id"] for x in r})


def test_hanging_provider_hits_hard_deadline(ds, tmp_path):
    out = tmp_path / "hang.jsonl"
    t0 = time.perf_counter()
    evaluate.run(args_for(ds, out, "mock-hang", max_requests=2, timeout=0.3))
    assert time.perf_counter() - t0 < 10
    assert [x["status"] for x in rows(out)] == ["transport_error"] * 2


@pytest.mark.parametrize("model,status", [("mock-malformed", "format_error"),
                                          ("mock-error", "provider_error")])
def test_bad_outputs_are_scored_strictly(ds, tmp_path, model, status):
    out = tmp_path / "bad.jsonl"
    evaluate.run(args_for(ds, out, model, max_requests=4))
    r = rows(out)
    assert {x["status"] for x in r} == {status}
    assert not any(x["correct"] for x in r)


def test_constant_guesser_is_exposed_by_pair_metrics(ds, tmp_path):
    out = tmp_path / "const.jsonl"
    evaluate.run(args_for(ds, out, "mock-constant"))
    r = rows(out)
    by_group = {}
    for x in r:
        by_group.setdefault(x["group_id"], {})[x["variant"]] = x["correct"]
    # counterfactual answers always differ from the original, so a constant answer
    # can never get both images of a counterfactual pair right
    assert not any(g["original"] and g["counterfactual"] for g in by_group.values())


def test_chaos_mix_is_deterministic_and_every_row_is_accounted_for(ds, tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    evaluate.run(args_for(ds, a, "mock-chaos"))
    mock._attempts.clear()
    evaluate.run(args_for(ds, b, "mock-chaos"))
    ra, rb = rows(a), rows(b)
    assert len(ra) == 12
    assert [(x["task_id"], x["status"], x["parsed_answer"]) for x in ra] == \
           [(x["task_id"], x["status"], x["parsed_answer"]) for x in rb]
    seen = Counter(x["status"] for x in ra)
    assert len(seen) >= 2
    assert set(seen) <= {"completed", "format_error", "provider_error", "http_error"}
    # every row is either a scored answer or a service failure, never silently dropped
    for x in ra:
        assert (x["correct"] is None) == (x["status"] in evaluate.SERVICE_FAILURES)


def test_mock_never_receives_hidden_fields(ds, tmp_path, monkeypatch):
    seen = []
    real = mock.respond
    monkeypatch.setattr(mock, "respond", lambda m, p, t: (seen.append(json.dumps(p)), real(m, p, t))[1])
    evaluate.run(args_for(ds, tmp_path / "spy.jsonl", "mock-pixel"))
    assert len(seen) == 12
    for wire in seen:
        for leak in ("expected_answer", '"owner"', "group_seed", "certification", '"scene"'):
            assert leak not in wire
