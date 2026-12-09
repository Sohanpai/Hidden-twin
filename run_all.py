"""One-shot setup: data -> crowd model -> embeddings -> evaluation.

python run_all.py              # CLIP backend (downloads photos + model)
python run_all.py --lite       # text-only TF-IDF backend, no torch needed
"""
import argparse
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--lite", action="store_true")
lite = ap.parse_args().lite

steps = [["-m", "src.data_gen"], ["-m", "src.crowd_model", "train"]]
if not lite:
    steps.append(["-m", "src.fetch_images", "--per-place", "15"])
steps += [["-m", "src.embeddings", "--backend", "tfidf" if lite else "clip"], ["-m", "src.evaluate"]]

for s in steps:
    print("\n>>> python", " ".join(s))
    subprocess.run([sys.executable, *s], check=True)
print("\nDone. Start the app with:  streamlit run app.py")
