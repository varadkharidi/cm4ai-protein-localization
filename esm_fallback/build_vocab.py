"""Vocabulary FASTA (reviewed human UniProt whose gene is in ProtiCelli's vocab) + HPA locations per vocab key."""
import argparse, gzip, re, pickle, json, subprocess
from pathlib import Path
import pandas as pd
import proticelli

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--uniprot", default="uniprot_human.fasta.gz", help="reviewed human UniProt FASTA (gzipped)")
ap.add_argument("--hpa-manifest", required=True, help="hpa_train_manifest.csv.gz from the challenge HPA-train data")
a = ap.parse_args()

pm = pickle.load(open(Path(proticelli.__file__).parent / 'data' / 'antibody_map.pkl', 'rb'))
tok = {}
for k in pm:
    for t in k.split(','):
        tok.setdefault(t.strip(), []).append(k)


def key_of(g):
    if g in pm:
        return g
    m = tok.get(g, [])
    if not m:
        return None
    m = sorted(m, key=lambda k: len(k.split(',')))
    if len(m) > 1 and len(m[0].split(',')) == len(m[1].split(',')):
        return None
    return m[0]


keep, gene_of = [], {}
with gzip.open(a.uniprot, 'rt') as f:
    header, seq = None, []
    for line in list(f) + ['>END']:
        if line.startswith('>'):
            if header:
                m = re.search(r' GN=(\S+)', header)
                acc = header[1:].split()[0].split('|')[1]
                k = key_of(m.group(1)) if m else None
                if k:
                    keep.append((acc, ''.join(seq)))
                    gene_of[acc] = k
            header, seq = line.strip(), []
        else:
            seq.append(line.strip())
open('vocab.fasta', 'w').write(''.join(f'>{a}\n{s}\n' for a, s in keep))
json.dump(gene_of, open('gene_of.json', 'w'))
subprocess.run('makeblastdb -in vocab.fasta -dbtype prot -out vocab > /dev/null', shell=True, check=True)

df = pd.read_csv(a.hpa_manifest, usecols=['gene_name', 'locations'])
df = df.dropna()
loc = {}
for g, l in df.groupby('gene_name')['locations'].agg(lambda x: x.value_counts().index[0]).items():
    for gg in str(g).split(';'):
        k = key_of(gg)
        if k:
            loc[k] = sorted(set(l.split(';')))
            break
json.dump(loc, open('loc.json', 'w'))
print('vocab proteins', len(keep), 'keys', len(set(gene_of.values())), 'keys with locations', len(loc))
