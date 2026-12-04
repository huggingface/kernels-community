#!/usr/bin/env python3
"""Per-variant build status.

plan <kernel-dir> <system> <target>   print the variants built by <target> as JSON
finalize <plan> <log> <arch> <out>    classify variants using the nix build log
aggregate <dir>                       combine finalize results of all jobs
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

DRV = r"(/nix/store/[^'\s]+\.drv)"
START = re.compile(rf"^building '{DRV}'")
CANNOT = re.compile(rf"^error: Cannot build '{DRV}'")
REASON = re.compile(r"^\s+Reason: (.*?)\.?$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
NAME = re.compile(r"^[\w.+-]+$")
STATES = ["failed", "blocked", "interrupted", "not-started", "built", "cached"]


def nix(*args, cwd=None):
    return subprocess.run(["nix", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def plan(kernel_dir, system, target):
    redist = json.loads(
        nix(
            "eval",
            "--json",
            f".#packages.{system}.redistributable",
            "--apply",
            "builtins.mapAttrs (n: v: { drv = v.drvPath; out = v.outPath; })",
            cwd=kernel_dir,
        )
    )
    if not target.endswith(".drv"):
        target = nix("eval", "--raw", "--system", system, f"{target}.drvPath", cwd=kernel_dir)
    shown = json.loads(nix("derivation", "show", target, cwd=kernel_dir))
    drv = next(iter(shown.get("derivations", shown).values()))
    inputs = drv.get("inputs", {}).get("drvs") or drv.get("inputDrvs") or {}
    wanted = {Path(d).name for d in inputs} | {Path(target).name}
    variants = [{"name": n, **v} for n, v in sorted(redist.items()) if Path(v["drv"]).name in wanted]
    print("\n".join(v["name"] for v in variants), file=sys.stderr)
    print(json.dumps(variants))


def parse_log(lines):
    started, errors, pending = set(), {}, None
    for line in lines:
        line = ANSI.sub("", line).rstrip()
        if pending:
            m = REASON.match(line)
            reason = m.group(1) if m else ""
            errors[pending] = ("blocked" if "dependenc" in reason else "failed", reason)
            pending = None
            if m:
                continue
        if m := START.match(line):
            started.add(Path(m.group(1)).name)
        elif m := CANNOT.match(line):
            pending = Path(m.group(1)).name
    if pending:
        errors[pending] = ("failed", "")
    return started, errors


def classify(variants, started, errors, invalid):
    results = []
    for v in variants:
        drv = Path(v["drv"]).name
        state, reason = errors.get(drv, (None, ""))
        if state is None and v["out"] in invalid:
            state = "interrupted" if drv in started else "not-started"
        elif state is None:
            state = "built" if drv in started else "cached"
        results.append({"name": v["name"], "state": state, "reason": reason})
    return results


def invalid_paths(paths):
    if not paths:
        return set()
    cmd = ["nix-store", "--check-validity", "--print-invalid", *paths]
    return set(subprocess.run(cmd, capture_output=True, text=True).stdout.split())


def read(path, default):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return default


def summary(text):
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")


def finalize(plan_path, log_path, arch, out_path):
    try:
        variants = json.loads(read(plan_path, "[]"))
    except ValueError:
        variants = []
    started, errors = parse_log(read(log_path, "").splitlines())
    results = classify(variants, started, errors, invalid_paths([v["out"] for v in variants]))
    Path(out_path).write_text(json.dumps({"arch": arch, "variants": results}))
    rows = [f"| {r['name']} | {r['state']} | {r['reason']} |" for r in results]
    summary("\n".join(["| Variant | State | Reason |", "|---|---|---|", *rows]))
    for v, r in zip(variants, results):
        if r["state"] == "failed":
            log = subprocess.run(["nix", "log", v["drv"]], capture_output=True, text=True).stdout
            tail = "\n".join(log.splitlines()[-40:]) or r["reason"]
            tail = tail.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::error title={r['name']} failed::{tail}")


def load(directory):
    results = []
    for path in sorted(Path(directory).rglob("*.json")):
        try:
            data = json.loads(path.read_text())
            arch, variants = data["arch"], data["variants"]
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if not NAME.match(str(arch)):
            continue
        variants = [
            {"name": v["name"], "state": v["state"]}
            for v in variants
            if isinstance(v, dict) and NAME.match(str(v.get("name"))) and v.get("state") in STATES
        ]
        results.append({"arch": arch, "variants": variants})
    return results


def aggregate(results):
    archs = sorted({r["arch"] for r in results})
    rows = {}
    for r in results:
        for v in r["variants"]:
            rows.setdefault(v["name"].removesuffix("-" + r["arch"]), {})[r["arch"]] = v["state"]
    states = [v["state"] for r in results for v in r["variants"]]
    if not states:
        return "", ""
    ok = sum(s in ("built", "cached") for s in states)
    counts = [f"{states.count(s)} {s}" for s in STATES[:4] if s in states]
    desc = ", ".join([f"{ok}/{len(states)} variants built", *counts])
    table = ["| Variant | " + " | ".join(archs) + " |", "|---" * (len(archs) + 1) + "|"]
    table += [f"| {n} | " + " | ".join(row.get(a, "-") for a in archs) + " |" for n, row in sorted(rows.items())]
    return "\n".join(table), desc[:140]


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "plan":
        plan(*args)
    elif cmd == "finalize":
        finalize(*args)
    elif cmd == "aggregate":
        table, desc = aggregate(load(args[0]))
        if table:
            summary(table)
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"description={desc}\n")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
