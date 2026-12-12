"""Download what training and benchmarking need: the ProtiCelli checkpoint and VAE, the KOLF training manifest,
and up to N cells per antibody from the organizers' Hugging Face mirror (keeps disk use well under 100 GB)."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib, lib2

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--per-antibody", type=int, default=130, help="max KOLF cells per antibody")
a = ap.parse_args()

lib.get_checkpoints()
df = lib.manifest()
sub = df.sample(frac=1, random_state=1).groupby("antibody_id").head(a.per_antibody)
lib2.download_kolf_cells(sub)
lib.log(f"{len(sub)} cells of {sub.antibody_id.nunique()} antibodies in {lib.CELLS}")
