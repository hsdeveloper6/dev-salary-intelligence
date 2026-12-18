"""Publish the web demo's model file to a public Hugging Face model repo.

    hf auth login                                  # once; the token stays on this machine
    python scripts/publish_model.py                # -> hsdeveloper/dev-salary-estimator-model

The model isn't in GitHub (results/ is ignored), but the hosted demo (Render) builds from
GitHub. So the model lives on the Hugging Face Hub, and the Docker build downloads it
(scripts/fetch_model.py), pinned to the exact upload printed below: a commit id plus the
file's SHA-256 fingerprint. After publishing a rebuilt model, paste the printed values into
the Dockerfile's MODEL_URL / MODEL_SHA256.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "results" / "deploy" / "model.joblib"
PARAMS = ROOT / "results" / "deploy" / "lgbm_params.json"
GITHUB = "https://github.com/hsdeveloper6/dev-salary-intelligence"

CARD = f"""---
license: odbl
library_name: lightgbm
tags:
  - tabular-regression
  - salary
  - conformal-prediction
---

# Developer Salary Estimator (model)

The model behind the web demo in [{GITHUB.removeprefix("https://")}]({GITHUB}).
It predicts a developer's yearly pay (USD, 2026 levels) from their Stack Overflow Developer
Survey answers, with a range that holds 90% of similar developers.

`model.joblib` holds:
- **point model:** LightGBM (plain, 499 trees), refit on all survey years 2011-2026. Settings
  were picked on 2026 while training on 2011-2025 (validation RMSE 0.663 on log pay).
- **90% range:** conformalized quantile regression (5% / 95% LightGBM quantile models trained on
  2011-2025, calibrated on 2026 answers they never trained on). Back-tested on each year
  2020-2026, the ranges covered 88-91%.
- the fitted preprocessing (`TreePreprocessor`) and the web form's answer lists.

Load it with the project's code (`salary_intel.serve.load_bundle`); it needs the library
versions in the repo's `requirements-serve.txt` (pandas / scikit-learn objects are pickled).
Only load pickle files you trust.

**Limitations:** nominal salaries (not inflation-adjusted); survey respondents are not a random
sample of developers; an estimate, not salary advice.

**Data:** [Stack Overflow Developer Survey](https://survey.stackoverflow.co/), licensed under the
[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/). This model is
derived from it and shared under the same license.
"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="hsdeveloper/dev-salary-estimator-model")
    args = ap.parse_args()
    if not MODEL.exists():
        raise SystemExit(f"missing {MODEL}: run python -m salary_intel.deploy_model --build")

    api = HfApi()
    print("logged in as", api.whoami()["name"])
    api.create_repo(args.repo, repo_type="model", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "README.md").write_text(CARD)
        (tmp / "model.joblib").write_bytes(MODEL.read_bytes())
        if PARAMS.exists():
            (tmp / "lgbm_params.json").write_text(PARAMS.read_text())
        commit = api.upload_folder(repo_id=args.repo, repo_type="model", folder_path=tmp,
                                   commit_message="Publish web demo model")
    rev = commit.oid
    url = f"https://huggingface.co/{args.repo}/resolve/{rev}/model.joblib"
    print(f"repo:          https://huggingface.co/{args.repo}")
    print(json.dumps({"MODEL_URL": url, "MODEL_SHA256": sha256(MODEL)}, indent=2))


if __name__ == "__main__":
    main()
