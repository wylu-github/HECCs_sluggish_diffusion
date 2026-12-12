import json, random

in_path = "TiZrHfNbTa.json"
train_path = "TiZrHfNbTa_train.json"
val_path   = "TiZrHfNbTa_val.json"
test_path  = "TiZrHfNbTa_test.json"

seed = 42
train_ratio, val_ratio = 0.8, 0.2

data = json.load(open(in_path, "r", encoding="utf-8"))
keys = list(data.keys())

random.Random(seed).shuffle(keys)
n = len(keys)
n_train = int(n * train_ratio)
n_val   = int(n * val_ratio)

train_keys = keys[:n_train]
val_keys   = keys[n_train:n_train+n_val]
test_keys  = keys[n_train+n_val:]

def dump(keys, path):
    out = {k: data[k] for k in keys}
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

dump(train_keys, train_path)
dump(val_keys, val_path)
dump(test_keys, test_path)

print("n_total", n, "n_train", len(train_keys), "n_val", len(val_keys), "n_test", len(test_keys))
