"""Build the protein lookup used at prediction time: a BLAST database of reviewed human UniProt proteins whose gene
is in the model's vocabulary, and vocab_labels.json (vocabulary key -> model protein label)."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--out", default="vocab_labels.json")
a = ap.parse_args()

model = lib.load_model(None)
lib.build_vocab_db(model)
keys = sorted({l.rstrip("\n").split("\t")[1] for l in open(lib.VOCAB_DB + ".tsv") if "\t" in l})
json.dump({k: int(model.protein_map[k]) for k in keys}, open(a.out, "w"))
lib.log(f"{len(keys)} vocabulary proteins -> {a.out}; BLAST database at {lib.VOCAB_DB}")
