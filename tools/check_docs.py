"""Pre-flight check for every `run_pipeline.py` command written in the docs.

Why this exists: a decoding re-run once silently used the wrong dropout
convention (the command was missing `--dropout-mode classic`), took hours on the
GPU, and produced numbers that had to be thrown away.  Hand-written commands in
markdown are exactly the kind of thing that rots, so check them mechanically.

    python tools/check_docs.py            # scan every *.md + the html report
    python tools/check_docs.py --strict   # non-zero exit when a problem is found

What it verifies
----------------
1. the command parses (`_parse`) and the config builds (`_cfg_from_args`);
2. stages that rebuild the model from the config (`variability`, `decoding`,
   `figures`) carry the dropout convention that the target checkpoint was
   trained with -- currently `classic` for anything under `results_final/`.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_pipeline as R  # noqa: E402

STAGES = {"train", "variability", "curve", "decoding", "figures", "information",
          "all", "smoke", "sweep"}
MODEL_STAGES = {"variability", "decoding", "figures"}

#: out-dir prefix -> dropout convention the checkpoints there were trained with
#: the reproduction was trained with classic dropout; the extension reads that
#: checkpoint, so any model-rebuilding stage pointed at it must say so too.
TRAINED_AS = {"results_final": "classic"}


def extract(text: str):
    """Pull out `python run_pipeline.py ...` commands, joining continuations."""
    out, buf = [], ""
    for line in text.split("\n"):
        line = re.sub(r"<[^>]+>", "", line)                 # drop html tags
        s = line.strip()
        if s.startswith("python run_pipeline.py"):
            buf = s[len("python run_pipeline.py"):].strip()
            if buf.endswith("\\"):
                buf = buf[:-1].strip()
                continue
            out.append(buf)
            buf = ""
        elif buf:
            buf += " " + (s[:-1].strip() if s.endswith("\\") else s)
            if not s.endswith("\\"):
                out.append(buf)
                buf = ""
    # strip trailing shell comments (the parser would choke on them)
    cleaned = []
    for c in out:
        c = re.split(r"\s+#\s", c)[0].strip()
        c = re.sub(r"\s+#$", "", c)
        cleaned.append(c)
    return [c for c in cleaned if c and c.split()[0] in STAGES]


def check(cmd: str):
    """-> (ok, note)"""
    if "$" in cmd:
        return True, "含 shell 变量，跳过"
    try:
        args = R._parse(shlex.split(cmd.replace("\\", " ")))
    except SystemExit:
        return False, "argparse 解析失败"
    except Exception as exc:                                # noqa: BLE001
        return False, f"解析异常 {type(exc).__name__}"
    try:
        cfg = R._cfg_from_args(args)
        mode = str(cfg.model.dropout_mode)
        out = str(cfg.output.dir).replace("\\", "/")
    except Exception as exc:                                # noqa: BLE001
        # `--config <recipe.yaml>` puts a string into cfg.output; harmless for
        # `sweep` (which rewrites the path) but it blocks inspection here.
        if args.stage == "sweep":
            return True, "sweep recipe（output 在 yaml 里），跳过"
        return False, f"构建配置失败 {type(exc).__name__}: {exc}"

    if args.stage in MODEL_STAGES:
        for prefix, trained in TRAINED_AS.items():
            if prefix in out and mode != trained:
                return False, (f"约定={mode}，但 {prefix}/ 的权重是 {trained} 训练的 —— "
                               f"补 `--dropout-mode {trained}`")
    return True, f"{args.stage}, mode={mode}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.root, "*.md")))
    files += glob.glob(os.path.join(a.root, "report", "*.html"))
    n = bad = skipped = 0
    for path in files:
        if not os.path.isfile(path):
            continue
        text = open(path, encoding="utf-8", errors="ignore").read()
        for cmd in extract(text):
            n += 1
            ok, note = check(cmd)
            if "跳过" in note:
                skipped += 1
            if not ok:
                bad += 1
                print(f"\n✗ {os.path.basename(path)}")
                print(f"  {cmd}")
                print(f"  → {note}")
    print(f"\n扫描 {n} 条命令（跳过 {skipped}），问题 {bad} 条")
    return 1 if (bad and a.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
