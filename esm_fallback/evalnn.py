"""Hide-one-out: for sampled vocab proteins, remove the protein itself, find a neighbour by BLAST and by ESM-2,
and compare HPA location agreement (Jaccard) with the hidden protein. Stratified by best remaining BLAST bitscore."""
import json, sys, subprocess, random, numpy as np

gene_of = json.load(open('gene_of.json'))
loc = json.load(open('loc.json'))
seq = {}
acc = None
for line in open('vocab.fasta'):
    if line.startswith('>'):
        acc = line[1:].strip()
    else:
        seq[acc] = line.strip()

random.seed(0)
cand = [a for a in seq if gene_of[a] in loc]
# one accession per key
seen, Q = set(), []
for a in random.sample(cand, len(cand)):
    if gene_of[a] not in seen:
        seen.add(gene_of[a]); Q.append(a)
Q = Q[:int(sys.argv[1]) if len(sys.argv) > 1 else 1500]

# BLAST: best hit whose key differs from the query's key
r = subprocess.run(['blastp', '-db', 'vocab', '-evalue', '1000', '-max_target_seqs', '30', '-max_hsps', '1',
                    '-num_threads', '2', '-outfmt', '6 qseqid sseqid bitscore pident'],
                   input=''.join(f'>{a}\n{seq[a]}\n' for a in Q), capture_output=True, text=True)
best = {}
for line in r.stdout.splitlines():
    q, s, b, pid = line.split('\t')
    s = s.split('|')[1] if '|' in s else s
    if gene_of.get(s) in (None, gene_of[q]):
        continue
    if q not in best or float(b) > best[q][1]:
        best[q] = (gene_of[s], float(b), float(pid))
json.dump({'Q': Q, 'best': best}, open('blast_nn.json', 'w'))
print('blast done', len(Q), len(best))
