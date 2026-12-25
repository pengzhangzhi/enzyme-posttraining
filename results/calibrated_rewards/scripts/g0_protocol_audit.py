"""G0: data-leakage audit and split provenance.

Establishes the three data roles of PROTOCOL.md §2 and checks every premise
they rest on.  Touches no evaluation-population *result*: the only EVAL
quantities computed here are predictor-accuracy diagnostics that Experiments
D/E/F already published, which is what makes the fold-0 test set exploratory
rather than virgin in the first place.

Outputs
-------
tables/split_provenance.csv   one row per (fold, split): sizes, checksums
tables/leakage_audit.csv      predictor accuracy by its own split, per fold,
                              plus the out-of-fold and ensemble references
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common_g as C


def main() -> None:
    print("G0  protocol audit")
    lab = C.load_labels()
    sp = C.fold_splits()
    p0, ens = C.load_predictions()
    sc = C.measured_scale(lab)
    v = C.minmax(lab["activity_measured"].to_numpy(dtype=np.float64),
                 sc["activity_measured_min"], sc["activity_measured_max"])

    # ---------------------------------------------------------- partition
    test_sets = {k: set(sp.index[sp[f"split_fold{k}"] == "test"]) for k in range(5)}
    union: set = set()
    for k, s in test_sets.items():
        overlap = union & s
        assert not overlap, f"fold {k} test set overlaps an earlier one ({len(overlap)})"
        union |= s
    assert union == set(lab.index), "the five test sets do not partition the measured set"
    print(f"  the five test sets partition all {len(union)} measured variants")

    # Split files on disk must agree with the label files' split columns.
    rows = []
    for k in range(5):
        for part in ("train", "val", "test"):
            path = C.DATA / f"splits_fold{k}" / f"fold_{k}_{part}.csv"
            on_disk = set(pd.read_csv(path)["mutant"])
            from_labels = set(sp.index[sp[f"split_fold{k}"] == part])
            assert on_disk == from_labels, f"fold {k} {part}: split file != label column"
            rows.append({
                "fold": k, "split": part, "n": len(on_disk),
                "role": ("EVAL" if (k == C.EVAL_FOLD and part == "test")
                         else "DEV" if (k in C.DEV_FOLDS and part == "test")
                         else "FIT"),
                "split_file": str(path.relative_to(C.REPO)),
                "split_file_sha256": C.sha256_file(path),
            })
    C.write_table(pd.DataFrame(rows).assign(
        independence="file-level provenance; not a statistical sample"),
        "split_provenance.csv")

    # ------------------------------------------------------ leakage audit
    audit = []
    for k in range(5):
        pk = ens[f"activity_fold{k}"].loc[lab.index].to_numpy(dtype=np.float64)
        for part in ("train", "val", "test"):
            m = (sp.loc[lab.index, f"split_fold{k}"] == part).to_numpy()
            rho, _ = C.spearman(pk[m], v[m])
            audit.append({"predictor": f"fold{k}", "population": f"fold{k}_{part}",
                          "n": int(m.sum()), "in_sample": part in ("train", "val"),
                          "spearman": rho})

    oof = C.oof_scores()
    dev = oof.role == "dev"
    for name, m in (("all_measured", np.ones(len(oof), bool)),
                    ("dev", dev.to_numpy()), ("eval", (~dev).to_numpy())):
        rho, _ = C.spearman(oof.score.to_numpy()[m], oof.v.to_numpy()[m])
        audit.append({"predictor": "out_of_fold", "population": name,
                      "n": int(m.sum()), "in_sample": False, "spearman": rho})

    # The reward every run actually optimises, and the leaky ensemble.
    for name, x in (("fold0_reward", p0["activity"].loc[lab.index].to_numpy(np.float64)),
                    ("ensemble5", ens["activity"].loc[lab.index].to_numpy(np.float64))):
        for pop, m in (("all_measured", np.ones(len(lab), bool)),
                       ("eval", (sp.loc[lab.index, "split_fold0"] == "test").to_numpy()),
                       ("dev", (sp.loc[lab.index, "split_fold0"] != "test").to_numpy())):
            rho, _ = C.spearman(x[m], v[m])
            in_s = (name == "ensemble5") or (pop != "eval")
            audit.append({"predictor": name, "population": pop, "n": int(m.sum()),
                          "in_sample": bool(in_s and pop != "eval" or name == "ensemble5"),
                          "spearman": rho})
    C.write_table(pd.DataFrame(audit).assign(
        independence="one row per (fold, split); folds partition the "
                     "measured set, so rows within a fold are not independent"),
        "leakage_audit.csv")

    # ------------------------------------------------------- exchangeability
    print("\n  per-fold held-out Spearman (cross-fold transfer premise):")
    held = [r["spearman"] for r in audit
            if r["predictor"].startswith("fold") and r["population"].endswith("_test")]
    for k, r in enumerate(held):
        print(f"    fold{k}: {r:+.4f}")
    print(f"    range {min(held):+.4f} .. {max(held):+.4f}  (spread {max(held)-min(held):.4f})")

    print("\n  memorisation of the fold-0 reward table:")
    f0 = {r["population"]: r["spearman"] for r in audit if r["predictor"] == "fold0_reward"}
    print(f"    on EVAL (out-of-sample, 1278)      {f0['eval']:+.4f}")
    print(f"    on fold-0 train+val (5109)         {f0['dev']:+.4f}")
    print(f"    on all 6387 measured               {f0['all_measured']:+.4f}")

    e5 = {r["population"]: r["spearman"] for r in audit if r["predictor"] == "ensemble5"}
    print("\n  indirect leakage through the five checkpoints (PROTOCOL.md 2.3):")
    print(f"    5-fold ensemble on EVAL            {e5['eval']:+.4f}")
    print(f"    fold-0 predictor on EVAL           {f0['eval']:+.4f}")
    print(f"    -> the ensemble looks {e5['eval'] - f0['eval']:+.4f} more accurate on a "
          "population 4 of its 5 members trained on.")

    n_ens = len([p for p in (C.REPO / "results").glob("*/config.yaml")
                 if "predictions_ensemble" in p.read_text()])
    print(f"    frozen runs that use the ensemble table as reward: {n_ens}")

    print("\n  per-fold out-of-fold score distribution (standardised):")
    for k in range(5):
        x = oof.score.to_numpy()[(oof.fold == k).to_numpy()]
        w = oof.v.to_numpy()[(oof.fold == k).to_numpy()]
        print(f"    fold{k} n={x.size:5d} mean={x.mean():+.3f} sd={x.std():.3f} "
              f"| measured mean={w.mean():.4f}")

    print("\nG0 done.")


if __name__ == "__main__":
    main()
