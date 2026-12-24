import pandas as pd
import csv
# df = pd.read_csv("./edges.csv")
# df["feat"]=df["feat"].astype(float).astype(str)
# df["feat"] = df["feat"].apply(lambda x: '"' + str(x) + ',"')
# df.to_csv("./new_data/edges.csv", index=False, quoting=csv.QUOTE_NONE, escapechar=' ')


df = pd.read_csv("./graphs.csv")
# df["feat"]=df["feat"].astype(float).astype(str)
# df["feat"] = df["feat"].apply(lambda x: '"' + str(x) + ',"')
df['label'] = df['label'].replace(-1, 0)
df.to_csv("./graphs.csv", index=False, quoting=csv.QUOTE_NONE, escapechar=' ')


# df = pd.read_csv("./nodes.csv")
# df["feat"]=df["feat"].astype(float).astype(str)
# df["feat"] = df["feat"].apply(lambda x: '"' + str(x) + ',"')
# df.to_csv("./new_data/nodes.csv", index=False, quoting=csv.QUOTE_NONE, escapechar=' ')