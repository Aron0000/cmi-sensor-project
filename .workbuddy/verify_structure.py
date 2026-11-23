import pandas as pd

CACHE = r"e:\cmi-detect\outputs\stage1\train_cache.parquet"
BAD = ["SUBJ_045235", "SUBJ_019262"]

cols = ["subject", "sequence_type", "sequence_id", "orientation", "gesture", "behavior"]
df = pd.read_parquet(CACHE, columns=cols)

seq = df.drop_duplicates("sequence_id")[["sequence_id", "subject", "sequence_type", "orientation", "gesture", "behavior"]]
print("all unique sequences:", len(seq), "| subjects:", seq["subject"].nunique())
seq = seq[~seq["subject"].isin(BAD)].copy()
print("after excluding bad subjects:", len(seq), "| subjects:", seq["subject"].nunique())

per_subj = seq.groupby("subject").size()
print("per-subject min/median/max:", int(per_subj.min()), float(per_subj.median()), int(per_subj.max()))
print("subjects at 102:", int((per_subj == 102).sum()), "| below 102:", int((per_subj < 102).sum()))

cell = seq.groupby(["subject", "gesture", "orientation"]).size()
print("cells:", len(cell), "| cells==2:", int((cell == 2).sum()), "| cells==1:", int((cell == 1).sum()), "| other:", int((~cell.isin([1, 2])).sum()))
print("2*count2 + count1 =", int((cell == 2).sum()) * 2 + int((cell == 1).sum()), "| total =", int(cell.sum()))

pairs_per_subj = cell.groupby(level=0).size()
print("subjects realising exactly 51 pairs:", int((pairs_per_subj == 51).sum()), "of", seq["subject"].nunique())
print("pairs-per-subject distribution:", pairs_per_subj.value_counts().sort_index().to_dict())
print("candidate pairs per subject (18 gestures x 4 orientations):", seq["gesture"].nunique() * seq["orientation"].nunique())
print("gestures:", seq["gesture"].nunique(), "| orientations:", seq["orientation"].nunique())
