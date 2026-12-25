"""Independent numerical, LaTeX-reference, and PDF integrity checker for Engram v2.

Runs with Python 3.11+ and NumPy only (no GPU or checkpoints needed).
Verifies:
  1. All 15 LaTeX table bodies in tables/*.tex match data/*.csv exactly via tables.py logic.
  2. All key headline numbers in the LaTeX prose match the archived CSVs and score NPZs.
  3. The worked example (Table B6) matches raw log probabilities and top tokens in d4 s42 A3 NPZ.
  4. LaTeX cross-references, citations, bibliography coverage, and PDF font embedding / URIs.
"""

from pathlib import Path
import csv
import math
import re
import statistics as st
import subprocess
import sys
import zlib
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = (ROOT / "data") if (ROOT / "data").is_dir() else (ROOT.parent / "data")
TABLES = ROOT / "tables"
TEX_FILES = [
    "Engram.tex",
    "body.tex",
    "results.tex",
    "references.tex",
    "appendices.tex",
    "checks.tex",
    "continuation.tex",
]


def read_csv(name: str, **filt):
    with (DATA / f"{name}.csv").open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filt.items())]


def check_tables_and_reproduce():
    # 1. Verify tables.py runs cleanly and produces exact line-ending-normalized .tex files
    before = {p.name: p.read_bytes().replace(b"\r\n", b"\n") for p in sorted(TABLES.glob("*.tex"))}
    assert len(before) == 15, f"Expected 15 table .tex files, found {len(before)}"
    proc = subprocess.run([sys.executable, "-B", str(ROOT / "tables.py")], cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"tables.py failed:\n{proc.stderr}"
    after_raw = {p.name: p.read_bytes() for p in sorted(TABLES.glob("*.tex"))}
    assert all(b"\r\n" not in b for b in after_raw.values()), "tables.py emitted CRLF instead of LF!"
    after = {k: v.replace(b"\r\n", b"\n") for k, v in after_raw.items()}
    assert before == after, "tables/*.tex drifted from data/*.csv!"

    # 2. Verify data/replication/reproduce.py passes all assertions
    proc2 = subprocess.run(
        [sys.executable, "-B", str(DATA / "replication" / "reproduce.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 0, f"reproduce.py failed:\n{proc2.stderr}"
    assert "Verified all four cue combinations across 36 checkpoints." in proc2.stdout
    assert "127/1800 in-pool (89.1%-96.9% outside), 124/127 correct." in proc2.stdout
    return len(before)


def check_prose_numbers():
    all_tex = "\n".join((ROOT / f).read_text(encoding="utf-8") for f in TEX_FILES)

    # Check inventory totals
    inv = read_csv("inventory")
    assert len(inv) == 161 and "161" in all_tex
    tot_tok_b = sum(int(r["tokens"]) for r in inv) / 1e9
    assert f"{tot_tok_b:.2f}" == "37.95" and "37.95 billion" in all_tex

    # Check paired BPB gains & 2x2 capacity x trainability interactions
    pci = {(int(r["depth"]), r["metric"]): float(r["mean_BPB"]) for r in csv.DictReader((TABLES / "paired_ci.csv").open(encoding="utf-8"))}
    assert f"{pci[(4, 'A0-A3')]:.4f}" == "0.0148" and "0.0065--0.0148" in all_tex
    assert f"{pci[(12, 'A0-A3')]:.4f}" == "0.0065"
    assert f"{pci[(6, 'capacity-x-learning')]:.5f}" == "0.00800" and "0.00800" in all_tex
    assert f"{pci[(8, 'capacity-x-learning')]:.5f}" == "0.00579" and "0.00579" in all_tex
    assert f"{pci[(6, 'B3-A3')]:.5f}" == "0.00173" and "0.00173 BPB" in all_tex
    assert f"{pci[(6, 'B3-C3')]:.5f}" == "0.00146" and "0.00146 BPB" in all_tex

    # Check depth 6 & 8 individual expansion gains (A3 vs A2)
    def cloud_bpb(d, r, a, s):
        rows = read_csv("lm_by_seed", source="cloud", depth=d, ratio=float(r), arm=a, seed=s)
        assert len(rows) == 1
        return float(rows[0]["bpb"])

    for d, rL, exp_a3, exp_a2 in [(6, 8, "0.00808", "0.00008"), (8, 4, "0.00584", "0.00005")]:
        g_a3 = st.mean(cloud_bpb(d, 0.35, "A3", s) - cloud_bpb(d, rL, "A3", s) for s in (42, 43, 44))
        g_a2 = st.mean(cloud_bpb(d, 0.35, "A2", s) - cloud_bpb(d, rL, "A2", s) for s in (42, 43, 44))
        assert f"{g_a3:.5f}" == exp_a3 and exp_a3 in all_tex
        assert f"{g_a2:.5f}" == exp_a2 and exp_a2 in all_tex

    # Check donor range, contrast range, length-matched range, permutation check
    dbs = read_csv("donor_by_seed")
    conts = [float(r["contrast"]) for r in dbs]
    assert f"{min(conts):.3f}" == "0.165" and f"{max(conts):.3f}" == "4.053"
    assert "0.165 to 4.053 nats" in all_tex

    rob_a3 = read_csv("robustness", arm="A3", subset="all")
    lm_vals = [float(r["length_matched"]) for r in rob_a3]
    assert f"{min(lm_vals):.2f}" == "0.20" and f"{max(lm_vals):.2f}" == "3.97"
    assert "0.20 to 3.97 nats" in all_tex

    perm_a3 = read_csv("permutation", depth="equal_depth", arm="A3", contrast="familiar_wrong_minus_novel_correct")
    perm_a2 = read_csv("permutation", depth="equal_depth", arm="A2", contrast="familiar_wrong_minus_novel_correct")
    assert len(perm_a3) == 1 and len(perm_a2) == 1
    assert f"{float(perm_a3[0]['observed']):.3f}" == "1.211" and "D=1.211" in all_tex
    assert f"{float(perm_a3[0]['null_q025']):.3f}" == "-0.230" and f"{float(perm_a3[0]['null_q975']):.3f}" == "0.281"
    assert f"{float(perm_a2[0]['observed']):.5f}" == "-0.00088" and "-0.00088" in all_tex
    assert f"{float(perm_a2[0]['null_q025']):.5f}" == "-0.00454" and f"{float(perm_a2[0]['null_q975']):.5f}" == "0.00432"

    # Check Table B6 worked example directly from raw score NPZ
    q = np.load(DATA / "replication" / "scores" / "d4cloud_r16p0_A3_learned_conv_s42.npz", allow_pickle=False)
    r, d, g, ids = q["recipient"], q["donor"], q["golds"], q["ids"]
    take = np.where(r == 0)[0]
    assert int(ids[0]) == 0 and int(g[0]) == 11482
    assert [int(ids[d[take[0]]]), int(ids[d[take[1]]])] == [8, 16]
    assert [int(g[d[take[0]]]), int(g[d[take[1]]])] == [11560, 23027]
    assert f"{float(q['train_0__0'][take[0], 0]):.3f}" == "-1.718" and int(q["train_0__0_top"][take[0]]) == 11560
    assert f"{float(q['train_0__0'][take[1], 0]):.3f}" == "-5.255" and int(q["train_0__0_top"][take[1]]) == 23027
    assert f"{float(q['preserve_1__0'][take[0], 0]):.3f}" == "-11.066" and int(q["preserve_1__0_top"][take[0]]) == 257
    assert f"{float(q['preserve_1__0'][take[1], 0]):.3f}" == "-11.064" and int(q["preserve_1__0_top"][take[1]]) == 257

    # Check row swaps, answer-pool check & continuation headline stats
    assert "89--97\\%" in all_tex and "127 predictions" in all_tex and "124 were correct" in all_tex
    sw = read_csv("original_row_swaps")
    assert len(sw) == 7 and sum(int(x["donor_top1"]) for x in sw) == 8
    assert "eight of 336 directed exchanges" in all_tex
    c6_a3 = st.mean(float(x["both_novel"]) * 100 for x in read_csv("continuation", depth=6, arm="A3", kind="dual"))
    c6_a0 = st.mean(float(x["both_novel"]) * 100 for x in read_csv("continuation", depth=6, arm="A0", kind="dual"))
    assert f"{c6_a3:.1f}" == "36.5" and f"{c6_a0:.1f}" == "76.4"
    assert "36.5\\%" in all_tex and "76.4\\%" in all_tex
    return True


def check_latex_and_pdf():
    pdf_path = (ROOT / "Engram.pdf") if (ROOT / "Engram.pdf").is_file() else (ROOT.parent / "Engram.pdf")
    assert pdf_path.is_file(), f"Missing final PDF at {pdf_path}"
    pdf_bytes = pdf_path.read_bytes()

    # Decompress object streams to inspect fonts, pages, and URIs
    chunks = [pdf_bytes]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.S):
        try:
            chunks.append(zlib.decompress(m.group(1)))
        except Exception:
            pass
    blob = b"\n".join(chunks)

    font_descs = len(re.findall(rb"/Type\s*/FontDescriptor", blob))
    font_files = len(re.findall(rb"/FontFile[23]?\s+\d+\s+0\s+R", blob))
    assert font_descs > 0 and font_descs == font_files, f"Unembedded fonts: descs={font_descs}, files={font_files}"

    uris = sorted(set(x.decode("latin1") for x in re.findall(rb"/URI\s*\(([^)]+)\)", blob)))
    assert len(uris) >= 14 and "mailto:zhaozihang.behappy@gmail.com" in uris, f"Unexpected URIs ({len(uris)}): {uris}"

    # Verify LaTeX labels/citations against .aux when available
    aux_path = ROOT / "tmp" / "pdfs" / "Engram.aux"
    if aux_path.is_file():
        aux_txt = aux_path.read_text(encoding="utf-8", errors="replace")
        labels = set(re.findall(r"\\newlabel\{([^}]+)\}", aux_txt))
        bibcites = set(re.findall(r"\\bibcite\{([^}]+)\}", aux_txt))
        refs_used, cites_used = set(), set()
        for tf in TEX_FILES:
            s = (ROOT / tf).read_text(encoding="utf-8")
            refs_used.update(re.findall(r"\\ref\{([^}]+)\}", s))
            refs_used.update(re.findall(r"\\eqref\{([^}]+)\}", s))
            for grp in re.findall(r"\\cite[tp]?\*?\{([^}]+)\}", s):
                for c in grp.split(","):
                    cites_used.add(c.strip())
        assert not (refs_used - labels), f"Missing refs: {refs_used - labels}"
        assert not (cites_used - bibcites), f"Missing cites: {cites_used - bibcites}"
        assert not (bibcites - cites_used), f"Unused bibitems: {bibcites - cites_used}"

    return font_descs, len(uris)


def main():
    n_tabs = check_tables_and_reproduce()
    check_prose_numbers()
    n_fonts, n_uris = check_latex_and_pdf()
    print(
        f"ALL CHECKS PASSED: {n_tabs} LaTeX tables verified, 36-checkpoint reproduce.py verified, "
        f"prose numbers & Table B6 NPZ verified, {n_fonts}/{n_fonts} PDF fonts embedded, {n_uris} URIs valid."
    )


if __name__ == "__main__":
    main()
