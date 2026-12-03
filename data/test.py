import numpy as np
import datasets
import pandas as pd
import torch
from pathlib import Path
from sentence_transformers import SentenceTransformer

import numpy as np
import matplotlib.pyplot as plt# 绘制直方图

# # # ---- load dataset ----
# current_dir = Path(__file__).parent
# train_path = current_dir / 'SBIC.v2.trn.csv'
# dev_path, test_path = current_dir / 'SBIC.v2.dev.csv' ,current_dir / 'SBIC.v2.tst.csv'

# train_df = pd.read_csv(train_path)
# dev_df = pd.read_csv(dev_path)
# test_df = pd.read_csv(test_path)
# off_df = pd.concat([train_df,dev_df,test_df],axis=0)
# # print(len(off_df))
# # print(off_df.offensiveYN)
# # ---- remove invalid rows BEFORE any casting ----
# off_df = off_df.dropna(subset=["offensiveYN", "post"]).copy()
# print(len(off_df))
# print(len(off_df.post.value_counts()))


# # ---- create comment_id from unique text ----
# off_df["comment_id"] = off_df.groupby("post").ngroup()
# # print(off_df[['comment_id','post']])
# # print(off_df.offensiveYN.value_counts())

# # print(off_df.columns)
# # # ---- map labels: 0 -> 0, 0.5 -> 1, 1 -> 2 ----
# off_df["offensive_label"] = off_df["offensiveYN"].replace({0.0: 0, 0.5: 1, 1.0: 2}).astype(int)

# # # ---- filter comments with at least 4 annotators ----
# selected_off_df = off_df.groupby("comment_id").filter(lambda x: len(x) >= 3)
# print(len(selected_off_df))

# # ---- fill NA & cast bools (now safe) ----
# final_off_df = selected_off_df.fillna(0)
# bool_cols = final_off_df.select_dtypes(include=["bool"]).columns
# final_off_df[bool_cols] = final_off_df[bool_cols].astype(int)

# # ---- aggregated binary label (>1 means offensive) ----
# final_off_df["aggregated_label"] = (final_off_df.groupby("comment_id").offensive_label.transform(lambda x: (x.mean() > 1).astype(int)))

# # ---- annotation lists & stats ----
# comment_annotation_dict = dict(final_off_df.groupby("comment_id").offensive_label.apply(lambda x: sorted(list(x))))

# comment_var_dict = dict(final_off_df.groupby("comment_id").offensive_label.var())

# comment_count_dict = dict(final_off_df.comment_id.value_counts())

# final_off_df["annotation_list"] = final_off_df["comment_id"].map(comment_annotation_dict)
# final_off_df['annotation_mean'] = final_off_df.annotation_list.apply(lambda x: np.mean(x))

# # print(final_off_df["annotation_list"].values)

# final_off_df["annotation_var"] = final_off_df["comment_id"].map(comment_var_dict)
# final_off_df["annotation_disagreement"] = (final_off_df["annotation_var"] > 0).astype(float)

# final_off_df["annotation_count"] = final_off_df["comment_id"].map(comment_count_dict)
# # print(final_off_df["annotation_var"].value_counts())
# import numpy as np
# import matplotlib.pyplot as plt

import json
import pandas as pd
from pathlib import Path
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from collections import Counter

# class ToxicDatasetLoader():
#     def __init__(self):

#         self.sbert = SentenceTransformer("all-MiniLM-L6-v2")

#     def load_and_preprocess_data(self):
#         current_dir = Path(__file__).parent
#         json_path = current_dir / "toxicity_dataset.json"
#         toxicity_df = pd.read_json(json_path, lines=True)


#         # ---------- Expand ratings ----------
#         expanded_df = toxicity_df.explode('ratings').reset_index(drop=True)
#         result_df = pd.concat(
#             [
#                 expanded_df.drop('ratings', axis=1),
#                 pd.json_normalize(expanded_df['ratings'])
#             ],
#             axis=1
#         ).drop('source', axis=1)

#         # ---------- Reassign IDs ----------
#         unique_comments = result_df.comment.unique().tolist()
#         comment_mapping = dict(zip(unique_comments, range(len(unique_comments))))
#         result_df['comment_id'] = result_df.comment.map(comment_mapping)

#         unique_workers = result_df.worker_id.unique().tolist()
#         annotator_mapping = dict(zip(unique_workers, range(len(unique_workers))))
#         result_df['annotator_id'] = result_df.worker_id.map(annotator_mapping)

#         result_df = result_df.drop_duplicates(
#             subset=['annotator_id', 'comment_id'],
#             keep='first'
#         )

#         # ---------- Basic binary label ----------
#         result_df['binary_toxic'] = (result_df.toxic_score > 0).astype(int)

#         # ---------- Aggregate per comment ----------
#         grouped = result_df.groupby('comment_id')

#         comment_annotation_dict = grouped.toxic_score.apply(list).to_dict()
#         comment_var_dict = grouped.toxic_score.var().fillna(0).to_dict()
#         comment_count_dict = grouped.size().to_dict()

#         # mean-based aggregated labels
#         comment_agg_label_dict = grouped.toxic_score.apply(
#             lambda x: int(x.mean() > 1)
#         ).to_dict()

#         result_df['annotation_list'] = result_df.comment_id.map(comment_annotation_dict)
#         result_df['annotaion_mean'] = result_df.annotation_list.apply(lambda x: np.mean(x))
#         result_df['annotation_var'] = result_df.comment_id.map(comment_var_dict)
#         result_df['annotation_disagreement'] = (result_df.annotation_var > 0).astype(float)
#         result_df['annotation_count'] = result_df.comment_id.map(comment_count_dict)
#         result_df['aggregated_label'] = result_df.comment_id.map(comment_agg_label_dict)

#         # ---------- Distribution over Likert scale ----------
#         likert_values = [0, 1, 2, 3, 4]

#         def value_distribution(lst, values):
#             return [lst.count(v) / len(lst) for v in values]

#         result_df['annotation_distribution'] = result_df.annotation_list.apply(
#             lambda x: value_distribution(x, likert_values)
#         )

#         # ---------- Binary distributions at multiple thresholds ----------
#         for t in likert_values[:-1]:
#             col_name = f"binary_distribution_>{t}"
#             result_df[col_name] = result_df.annotation_list.apply(
#                 lambda x: sum(v > t for v in x) / len(x)
#             )

#         return result_df
# import d





current_dir = Path(__file__).parent
json_path = current_dir / "toxicity_dataset.json"
toxicity_df = pd.read_json(json_path, lines=True)


# ---------- Expand ratings ----------
expanded_df = toxicity_df.explode('ratings').reset_index(drop=True)
result_df = pd.concat(
    [
        expanded_df.drop('ratings', axis=1),
        pd.json_normalize(expanded_df['ratings'])
    ],
    axis=1
).drop('source', axis=1)

# ---------- Reassign IDs ----------
unique_comments = result_df.comment.unique().tolist()
comment_mapping = dict(zip(unique_comments, range(len(unique_comments))))
result_df['comment_id'] = result_df.comment.map(comment_mapping)

unique_workers = result_df.worker_id.unique().tolist()
annotator_mapping = dict(zip(unique_workers, range(len(unique_workers))))
result_df['annotator_id'] = result_df.worker_id.map(annotator_mapping)

print(len(result_df.comment_id.value_counts()))
selected_hate_df = result_df.groupby('comment_id').filter(lambda x: len(x) >= 5)

print(len(selected_hate_df.comment_id.value_counts()))
result_df = result_df.drop_duplicates(
    subset=['annotator_id', 'comment_id'],
    keep='first'
)

# ---------- Basic binary label ----------
result_df['binary_toxic'] = (result_df.toxic_score > 0).astype(int)

# ---------- Aggregate per comment ----------
grouped = result_df.groupby('comment_id')

comment_annotation_dict = grouped.toxic_score.apply(list).to_dict()
comment_var_dict = grouped.toxic_score.var().fillna(0).to_dict()
comment_count_dict = grouped.size().to_dict()

# mean-based aggregated labels
comment_agg_label_dict = grouped.toxic_score.apply(
    lambda x: int(x.mean() > 1)
).to_dict()

result_df['annotation_list'] = result_df.comment_id.map(comment_annotation_dict)
result_df['annotaion_mean'] = result_df.annotation_list.apply(lambda x: np.mean(x))
result_df['annotation_var'] = result_df.comment_id.map(comment_var_dict)
result_df['annotation_disagreement'] = (result_df.annotation_var > 0).astype(float)
result_df['annotation_count'] = result_df.comment_id.map(comment_count_dict)
result_df['aggregated_label'] = result_df.comment_id.map(comment_agg_label_dict)
# print(result_df.annotation_count.value_counts())

# ---------- Distribution over Likert scale ----------
likert_values = [0, 1, 2, 3, 4]

def value_distribution(lst, values):
    return [lst.count(v) / len(lst) for v in values]

result_df['annotation_distribution'] = result_df.annotation_list.apply(
    lambda x: value_distribution(x, likert_values)
)

# ---------- Binary distributions at multiple thresholds ----------
for t in likert_values[:-1]:
    col_name = f"binary_distribution_>{t}"
    result_df[col_name] = result_df.annotation_list.apply(
        lambda x: sum(v > t for v in x) / len(x)
    )
# 假设 var_true 是 NumPy array 或可转成 array
# var_true = np.array(var_true)  # 如果原来是 list / tensor

plt.figure(figsize=(6,4))
plt.hist(var_true, bins=20, color='skyblue',  density=True)  # density=True 归一化
plt.xlabel('Value')
plt.ylabel('Density')
plt.title('Histogram of var_true')
plt.grid(alpha=0.3)
plt.show()
# # ---- annotation distributions ----
# likert_values = [0, 1, 2]

# def value_distribution(lst, values):
#     return [lst.count(v) / len(lst) for v in values]

# final_off_df['annotation_distribution'] = final_off_df.annotation_list.apply(lambda x: value_distribution(x, likert_values))

# # ---- binary cumulative distributions ----
# final_off_df["binary_distribution_>0"] = final_off_df.annotation_list.apply(lambda row: 1 - row.count(0) / len(row))

# final_off_df["binary_distribution_>1"] = final_off_df.annotation_list.apply(lambda row: row.count(2) / len(row))

import json
import pandas as pd
from pathlib import Path
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from collections import Counter

# class ToxicDatasetLoader():
#     def __init__(self):

#         self.sbert = SentenceTransformer("all-MiniLM-L6-v2")

#     def load_and_preprocess_data(self):
        

#         return result_df