import json

from variant_report import aggregate, classify, load, parse_log

BAD = "/nix/store/aaa-bad.drv"
DEP = "/nix/store/bbb-dep.drv"
OK = "/nix/store/ccc-ok.drv"

LOG = f"""\
building '{BAD}'...
building '{OK}'...
bad> boom
error: Cannot build '{BAD}'.
       Reason: builder failed with exit code 3.
error: Cannot build '{DEP}'.
       Reason: 1 dependency failed.
bad> building '/nix/store/zzz-fake.drv'
\x1b[31;1merror:\x1b[0m Cannot build '/nix/store/ddd-last.drv'.
"""


def test_parse_log():
    started, errors = parse_log(LOG.splitlines())
    assert started == {"aaa-bad.drv", "ccc-ok.drv"}
    assert errors == {
        "aaa-bad.drv": ("failed", "builder failed with exit code 3"),
        "bbb-dep.drv": ("blocked", "1 dependency failed"),
        "ddd-last.drv": ("failed", ""),
    }


def test_classify():
    names = {"bad": BAD, "dep": DEP, "ok": OK, "hit": "/nix/store/h.drv", "cut": "/nix/store/c.drv", "new": "/nix/store/n.drv"}
    variants = [{"name": n, "drv": d, "out": d[:-4]} for n, d in names.items()]
    started = {"aaa-bad.drv", "ccc-ok.drv", "c.drv"}
    errors = {"aaa-bad.drv": ("failed", "x"), "bbb-dep.drv": ("blocked", "y")}
    invalid = {"/nix/store/aaa-bad", "/nix/store/bbb-dep", "/nix/store/c", "/nix/store/n"}
    states = {r["name"]: r["state"] for r in classify(variants, started, errors, invalid)}
    assert states == {"bad": "failed", "dep": "blocked", "ok": "built", "hit": "cached", "cut": "interrupted", "new": "not-started"}


def test_aggregate(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "r.json").write_text(json.dumps({"arch": "x86_64-linux", "variants": [
        {"name": "torch215-cu132-x86_64-linux", "state": "built"},
        {"name": "torch215-cu134-x86_64-linux", "state": "failed"},
        {"name": "bad | name", "state": "built"},
        {"name": "torch215-cu126-x86_64-linux", "state": "bogus"},
    ]}))
    (tmp_path / "b.json").write_text(json.dumps({"arch": "aarch64-linux", "variants": [
        {"name": "torch215-cu132-aarch64-linux", "state": "not-started"},
    ]}))
    (tmp_path / "c.json").write_text(json.dumps({"arch": "x86; rm", "variants": []}))
    (tmp_path / "d.json").write_text("nope")

    table, desc = aggregate(load(tmp_path))
    assert desc == "1/3 variants built, 1 failed, 1 not-started"
    assert table.splitlines() == [
        "| Variant | aarch64-linux | x86_64-linux |",
        "|---|---|---|",
        "| torch215-cu132 | not-started | built |",
        "| torch215-cu134 | - | failed |",
    ]


def test_aggregate_empty():
    assert aggregate([]) == ("", "")
