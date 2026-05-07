# import pandas as pd

# df = pd.read_csv("../data/kaggle_poem_dataset.csv", encoding="latin1")

# df['Content'] = df['Content'].astype(str).apply(
#     lambda x: x.encode('latin1', errors='ignore').decode('utf-8', errors='ignore')
# )

# df = df[['Content']].dropna()

# lines = []

# for _, row in df.iterrows():
#     poem = row['Content'].strip()

#     if len(poem) < 50:
#         continue

#     # 🔥 preserve structure better
#     lines.append(poem + "\n\n")

# # OPTIONAL (faster training)
# lines = lines[:5000]

# with open("../data/processed.txt", "w", encoding="utf-8") as f:
#     f.writelines(lines)

# print("✅ Preprocessing done!")




import pandas as pd
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "..", "data", "kaggle_poem_dataset.csv")
out_path  = os.path.join(BASE_DIR, "..", "data", "processed.txt")

df = pd.read_csv(data_path, encoding="latin1")

df['Content'] = df['Content'].astype(str).apply(
    lambda x: x.encode('latin1', errors='ignore').decode('utf-8', errors='ignore')
)

df = df[['Content']].dropna()

def clean_poem(text):
    text = text.strip()

    # remove URLs
    text = re.sub(r'http\S+', '', text)

    # collapse 3+ blank lines into 2
    text = re.sub(r'\n{3,}', '\n\n', text)

    # normalize unicode dashes / quotes to ascii
    text = text.replace('\u2019', "'").replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2013', '-').replace('\u2014', '--')

    return text

lines = []
for _, row in df.iterrows():
    poem = clean_poem(row['Content'])

    # skip very short poems (not enough signal)
    if len(poem) < 80:
        continue

    # separator between poems so the model learns boundaries
    lines.append(poem + "\n\n<|endofpoem|>\n\n")

# cap at 8000 poems (more than before, gives better coverage)
lines = lines[:20000]

os.makedirs(os.path.dirname(out_path), exist_ok=True)

with open(out_path, "w", encoding="utf-8") as f:
    f.writelines(lines)

print(f"✅ Preprocessing done! {len(lines)} poems written to processed.txt")
print(f"   Total characters: {sum(len(l) for l in lines):,}")