# -*- coding: utf-8 -*-
"""
Investigation for Stage-2 improvements (path B).

Establishes the FACTS needed before implementing:
  1. Handedness distribution (which subjects are left-handed)
  2. Whether each subject has a FIXED number of (gesture, orientation) pairs
     -> this is the precondition for constraint-based post-processing
  3. Per-subject gesture x orientation count matrix structure
  4. Evidence for the "upside-down device" subjects (accelerometer gravity axis)
  5. How orientation maps to the gravity direction / acc axes

Outputs: outputs/stage2b/investigation.json + printed summary
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

S1 = Path("E:/cmi-detect/outputs/stage1")
CACHE = S1 / "train_cache.parquet"
OUT = Path("E:/cmi-detect/outputs/stage2b")
OUT.mkdir(parents=True, exist_ok=True)

idx = pd.read_csv(S1 / "train_sequence_index.csv")
demo = pd.read_csv("E:/cmi-detect/cmi-detect-behavior-with-sensor-data/train_demographics.csv")

print("=" * 70)
print("1. HANDEDNESS")
print("=" * 70)
print(demo["handedness"].value_counts().rename({0: "left", 1: "right"}).to_string())
left = demo[demo.handedness == 0]["subject"].tolist()
print(f"\nleft-handed subjects ({len(left)}): {left}")
# per-subject sequence counts for left-handed
for s in left:
    n = (idx.subject == s).sum()
    print(f"  {s}: {n} sequences")

print("\n" + "=" * 70)
print("2. PER-SUBJECT (GESTURE x ORIENTATION) STRUCTURE")
print("=" * 70)
pairs = idx.groupby(["subject", "gesture", "orientation"]).size().rename("n").reset_index()
per_subj = pairs.groupby("subject").agg(
    n_sequences=("n", "sum"),
    n_pairs=("n", "size"),
    n_gestures=("gesture", "nunique"),
    n_orient=("orientation", "nunique"),
    count_min=("n", "min"),
    count_max=("n", "max"),
    count_mode=("n", lambda s: s.mode().iloc[0]),
)
print(per_subj.head(12).to_string())
print("\nsummary across 81 subjects:")
print(per_subj[["n_sequences", "n_pairs", "n_gestures", "n_orient"]].describe().to_string())

# Is the count per (gesture,orientation) pair constant within a subject?
print("\n3. IS THE PAIR-COUNT CONSTANT WITHIN EACH SUBJECT?")
n_subj = idx.subject.nunique()
n_pairs_total = len(pairs)
const_subjects = int((per_subj["count_min"] == per_subj["count_max"]).sum())
n_pairs_equal = int((pairs["n"] == 2).sum())
print(f"subjects where every (gesture,orientation) pair has identical count: "
      f"{const_subjects}/{n_subj} = {const_subjects/n_subj*100:.1f}%")
print(f"(gesture,orientation) pairs having exactly 2 sequences: "
      f"{n_pairs_equal}/{n_pairs_total} = {n_pairs_equal/n_pairs_total*100:.2f}%")
const_frac = const_subjects / n_subj

# per-gesture total across orientations
print("\n4. PER-GESTURE: how many sequences per subject (across orientations)")
g = idx.groupby(["subject", "gesture"]).size().rename("n").reset_index()
gs = g.groupby("gesture")["n"].agg(["min", "max", "mean", "std", "count"])
print(gs.to_string())
print("\ngestures present for ALL 81 subjects: "
      f"{int((g.groupby('gesture')['subject'].nunique() == 81).sum())} / 18")

# orientation totals
print("\n5. PER-ORIENTATION sequence counts per subject")
o = idx.groupby(["subject", "orientation"]).size().rename("n").reset_index()
print(o.groupby("orientation")["n"].agg(["min", "max", "mean", "std", "count"]).to_string())

# the target structure for Hungarian PP: for each subject, the multiset of true labels
print("\n6. EXAMPLE: one subject's full (gesture, orientation) list")
s0 = idx.subject.iloc[0]
sub = idx[idx.subject == s0]
print(f"subject {s0}: {len(sub)} sequences")
print(sub.groupby(["gesture", "orientation"]).size().rename("n")
      .reset_index().to_string(index=False))

# orientation vs subject: is orientation constant within sequence? yes. within subject?
print("\n7. IS ORIENTATION CONSTANT WITHIN A SEQUENCE? (needed for PP target)")
o2 = idx.groupby("sequence_id")["orientation"].nunique()
print(f"sequences with >1 orientation: {int((o2 > 1).sum())}")

# gravity direction evidence: subj_acc_*_mean from index = device orientation signature
print("\n8. DEVICE-ORIENTATION SIGNATURE (subject mean acc, gravity direction)")
sig = idx.groupby("subject")[["subj_acc_x_mean", "subj_acc_y_mean", "subj_acc_z_mean"]].first()
print("acc_z_mean distribution (which axis carries gravity):")
print(sig["subj_acc_z_mean"].describe().to_string())

# Proper upside-down detection: compare each subject's acc vector against the
# population median WITHIN the same orientation, since posture legitimately
# changes the gravity axis. A worn-upside-down device points the OPPOSITE way.
print("\nloading cached parquet for per-sequence acc means ...")
df = pd.read_parquet(CACHE, columns=["sequence_id", "subject", "orientation",
                                     "acc_x", "acc_y", "acc_z"])
df["orientation"] = df["orientation"].astype(str)
acc = (df.groupby(["subject", "orientation"])[["acc_x", "acc_y", "acc_z"]]
       .mean().reset_index())

rows = []
for orient, sub in acc.groupby("orientation"):
    med = sub[["acc_x", "acc_y", "acc_z"]].median().to_numpy()
    for r in sub.itertuples():
        v = np.array([r.acc_x, r.acc_y, r.acc_z])
        nv = np.linalg.norm(v)
        cos = float(v @ med / (nv * np.linalg.norm(med) + 1e-9))
        rows.append(dict(subject=r.subject, orientation=orient,
                         cos_to_median=cos, norm=float(nv)))
cos_df = pd.DataFrame(rows)
print("\n9. UPSIDE-DOWN DETECTION: cos(acc_vec, orientation-median)")
print(cos_df["cos_to_median"].describe().to_string())
# a subject is suspicious if the SAME subject shows strongly negative cos
# in EVERY orientation it appears in
sus = (cos_df.groupby("subject")["cos_to_median"]
       .apply(lambda s: (s < -0.5).mean()))
susp = sus[sus >= 0.75].sort_values(ascending=False)
print(f"\nsubjects with cos<-0.5 in >=75% of their orientations: {len(susp)}")
print(susp.to_string())
print("\nworst 8 subjects by mean cos_to_median:")
print(cos_df.groupby("subject")["cos_to_median"].mean().sort_values().head(8).to_string())
print("\nper-subject detail for the suspects (cos per orientation):")
for s in susp.index[:5]:
    print(f"\n  {s}:")
    print(cos_df[cos_df.subject == s][["orientation", "cos_to_median"]]
          .to_string(index=False))

out = {
    "n_subjects": int(idx.subject.nunique()),
    "n_left_handed": len(left),
    "left_handed_subjects": left,
    "per_subject_pairs_constant_frac": round(float(const_frac), 4),
    "pairs_with_exactly_2_seqs_pct": round(float(n_pairs_equal / n_pairs_total * 100), 2),
    "gestures_for_all_subjects": int((g.groupby("gesture")["subject"].nunique() == 81).sum()),
    "upside_down_suspects": {s: float(v) for s, v in susp.items()},
}
(OUT / "investigation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
print("\n[save] ->", OUT / "investigation.json")
