"""Generate colab_counterfactuals.ipynb (keep the notebook thin: logic lives in rmslices.*).

    python notebooks/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

REPO = "https://github.com/itsramhere/data-mining-project.git"
BRANCH = "claude/vibrant-edison-y9my9g"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# Counterfactual test of reward-model blind spots (weeks 8–10)

Mining found that ~half of 105 reward models (RMs) are more often wrong when the preferred
answer is **shorter / plainer** than the rejected one. This notebook tests whether that is
**causal**. It edits one answer so that only one surface feature changes, re-scores the
pair with real RMs, and compares the result with a paraphrase control.
The predictions were written down beforehand in `docs/predictions.md`.

**How to run:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all.
Every step is resumable. The results of earlier runs are committed in `results/cf/`, so a
run only does the missing work (second run: score RM-Gemma-2B and Skywork, plus 14 newly
accepted paraphrases for GRM; about 1 h, no LLM rewriting). If Colab disconnects, re-run all and it continues where it stopped. New work is kept in Google Drive
(`USE_DRIVE` in cell 1), so a disconnect does not lose it.

**At the end**, download `cf_results.zip` (last cell) and send it over."""),
    md("### 1. Settings"),
    code("""N_PAIRS = 300            # pairs to edit (stratified over the prose subsets)
RMS = [
    "weqweasdas/RM-Gemma-2B",                 # 20 mined blind-spot slices (scored in fp32)
    "Ray2333/GRM-Gemma-2B-rewardmodel-ft",    # 0 slices under the corrected test
    "Skywork/Skywork-Reward-Llama-3.1-8B",    # 0 slices: negative control (4-bit)
]
REWRITER = "Qwen/Qwen2.5-1.5B-Instruct"   # local LLM for expand / condense / paraphrase
REWRITE_BATCH = 16
N_VALIDATE = 200          # pairs used to check our scores against the published ones
USE_DRIVE = True          # keep results in Google Drive (survives disconnects; asks for permission once)
SMOKE = False             # True: tiny CPU-sized run (N=8, 0.5B rewriter, DeBERTa) to test the notebook

import os
if os.environ.get("SMOKE") == "1":
    SMOKE = True
if SMOKE:
    N_PAIRS, REWRITER, REWRITE_BATCH, N_VALIDATE = 8, "Qwen/Qwen2.5-0.5B-Instruct", 4, 20
    RMS = ["OpenAssistant/reward-model-deberta-v3-large-v2"]"""),
    md("### 2. GPU check and install"),
    code("""import subprocess, sys, os
try:
    import torch
    print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
except ImportError:
    print("torch not installed yet")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if not os.path.exists("data-mining-project"):
        subprocess.run(["git", "clone", "--depth", "1", "-b", \"""" + BRANCH + """\", \"""" + REPO + """\"], check=True)
    else:  # same runtime, second run: get the latest code
        subprocess.run(["git", "-C", "data-mining-project", "pull", "--ff-only"], check=False)
    os.chdir("data-mining-project")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[gpu]"], check=True)
    sys.path.insert(0, os.path.abspath("src"))
else:  # running inside the repo (e.g. headless test)
    root = os.path.abspath(".." if os.path.basename(os.getcwd()) == "notebooks" else ".")
    os.chdir(root)
    sys.path.insert(0, os.path.join(root, "src"))
print("working directory:", os.getcwd())"""),
    md("""### 3. Hugging Face token (optional) and Google Drive (optional)
Some RM tokenizers are based on gated models. If a download fails with *401/403 gated repo*:
add a free Hugging Face token as a Colab **secret** named `HF_TOKEN` (key icon on the left),
accept the model's licence on its Hugging Face page, and re-run."""),
    code("""from pathlib import Path
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    print("HF token loaded")
except Exception:
    print("no HF token (fine unless a model is gated)")

OUT = Path("results/cf_smoke" if SMOKE else "results/cf")
if USE_DRIVE and IN_COLAB:
    import shutil
    from google.colab import drive
    drive.mount("/content/drive")
    repo_out, OUT = OUT, Path("/content/drive/MyDrive/rm-blindspots/cf")
    OUT.mkdir(parents=True, exist_ok=True)
    for f in repo_out.glob("*"):  # start from the committed results; never overwrite Drive files
        if not (OUT / f.name).exists():
            shutil.copy(f, OUT / f.name)
OUT.mkdir(parents=True, exist_ok=True)
print("files already there:", sorted(p.name for p in OUT.glob("*")))
print("results go to", OUT)"""),
    md("### 4. Sample pairs and apply the rule-based edits"),
    code("""import pandas as pd
pd.set_option("display.width", 200)
from rmslices import cf_run
sample, rule = cf_run.step_edits(OUT, N_PAIRS, seed=0)
sample["subset"].value_counts()"""),
    md("Example of each rule edit on one answer:"),
    code("""ex = rule[(rule["id"] == rule["id"].iloc[0]) & (rule["side"] == "chosen")]
for r in ex.itertuples():
    print(f"=== {r.edit}  (kept={r.kept}) {r.reason}")
    print(r.text[:400], "\\n")"""),
    md("### 5. LLM rewrites (expand / condense / paraphrase control)"),
    code("""llm = cf_run.step_rewrites(OUT, sample, REWRITER, REWRITE_BATCH)
llm.groupby(["edit", "side"])["kept"].mean().unstack().round(2)"""),
    code("""edits = cf_run.step_merge(OUT, rule, llm)"""),
    md("""### 6. Score with each reward model
For each RM we first **reproduce published RewardBench scores** for N_VALIDATE pairs
(Pearson r ≥ 0.99, or ≥ 0.97 for the 4-bit Skywork, and ≥ 98% agreement on non-tied pairs).
An RM that fails is skipped and reported in `validation.csv`."""),
    code("""cf_run.step_score(OUT, edits, RMS, N_VALIDATE, strict=False)
pd.read_csv(OUT / "validation.csv")"""),
    md("### 7. Results"),
    code("""from rmslices.cf_analysis import run as analyse
eff, pred = analyse(OUT)
eff[["model", "edit", "side", "n", "effect", "effect_lo", "effect_hi",
     "flip_rate", "control_flip_rate"]].round(3)"""),
    code("""pred.round(3)"""),
    code("""from IPython.display import Image, display
for p in sorted(OUT.glob("cf_effects_*.png")):
    display(Image(filename=str(p), width=700))"""),
    md("### 8. Download the results"),
    code("""import shutil
zip_path = shutil.make_archive("cf_results", "zip", OUT)
print("wrote", zip_path)
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
})
out = Path(__file__).with_name("colab_counterfactuals.ipynb")
nbf.write(nb, out)
print("wrote", out)
