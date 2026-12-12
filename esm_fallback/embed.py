"""Mean-pooled ESM-2 embeddings for every vocabulary protein (first 1022 residues)."""
import sys, numpy as np, torch
from transformers import AutoTokenizer, EsmModel

name = sys.argv[1] if len(sys.argv) > 1 else 'facebook/esm2_t12_35M_UR50D'
torch.set_num_threads(2)
tk = AutoTokenizer.from_pretrained(name)
m = EsmModel.from_pretrained(name).eval()
accs, seqs = [], []
for line in open('vocab.fasta'):
    if line.startswith('>'):
        accs.append(line[1:].strip())
    else:
        seqs.append(line.strip()[:1022])
order = np.argsort([len(s) for s in seqs])
out = np.zeros((len(seqs), m.config.hidden_size), np.float32)
bs = 16
with torch.inference_mode():
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tk([seqs[i] for i in idx], return_tensors='pt', padding=True)
        h = m(**enc).last_hidden_state
        mask = enc['attention_mask'].clone()
        mask[:, 0] = 0
        mask[torch.arange(len(idx)), enc['attention_mask'].sum(1) - 1] = 0  # drop cls/eos
        out[idx] = ((h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)).numpy()
        if b % 1600 == 0:
            print(b, len(order), flush=True)
tag = name.split('/')[-1]
np.save(f'emb_{tag}.npy', out)
open(f'acc_{tag}.txt', 'w').write('\n'.join(accs))
print('done', out.shape)
