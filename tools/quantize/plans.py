"""The mixes: plans.py DIR writes sens.json (which matrices stand 4 bits) and texts.json (candidates on many clips)."""
import json
import sys

W8, ALL, E = [8, 32, "window"], ".*", r"^encoder\."
G4, G5 = [4, 128, True, "g4-b128"], [5, 128, True, "g5-b128"]


def mix(name, *rules):
    return dict(name=name, act=[8, 128], rules=[*rules, [ALL, W8]])


# The engine stacks matrices that read the same input, so these groups are the smallest parts that can differ.
KINDS = {
    "ff in": r"^encoder.*(gate|up)_proj", "ff out": r"^encoder.*down_proj", "att q,k,v": r"linear_[qkv]$", "att out": r"linear_out",
    "conv in": r"pointwise_conv1", "conv out": r"pointwise_conv2", "sub": r"pre_encode",
    "dec self q,k,v": r"_decoder.*self_attention\.[qkv]", "dec self out": r"_decoder.*self_attention\.o",
    "dec cross q": r"cross_attention\.q", "dec cross memory": r"cross_attention\.[kv]", "dec cross out": r"cross_attention\.o",
    "dec ffn in": r"_decoder.*(gate|up)_proj", "dec ffn out": r"_decoder.*down_proj", "embedding": "embedding"}
sens = [mix("w8"), mix("w8 row")]
sens[1]["rules"] = [[ALL, [8, 0, True]]]
sens += [mix("enc4", [E, G4]), mix("enc5", [E, G5]), mix("all4", [ALL, G4]), mix("all5", [ALL, G5]),
         mix("enc4 plain", [E, [4, 128, True]]), mix("enc5 plain", [E, [5, 128, True]]), mix("enc6 plain", [E, [6, 128, True]])]
sens += [mix(f"4: {k}", [r, G4]) for k, r in KINDS.items()]
sens += [mix(f"4: enc layer {i}", [rf"^encoder\.layers\.{i}\.", G4]) for i in range(24)]
sens += [mix(f"4: dec layer {i}", [rf"_decoder\.layers\.{i}\.", G4]) for i in range(4)]

texts = [mix("w8"), mix("enc5 dec8", [E, G5]), mix("enc4 dec8", [E, G4]), mix("enc5 dec4", [E, G5], [ALL, G4]),
         mix("all5", [ALL, G5]), mix("all4", [ALL, G4]), mix("enc6 plain dec8", [E, [6, 128, True]])]
for n, p in (("sens", sens), ("texts", texts)):
    json.dump(p, open(f"{sys.argv[1]}/{n}.json", "w"), indent=1)
    print(n, len(p))
