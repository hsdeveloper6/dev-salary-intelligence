"""Build the tiny test bundle (fake survey, small trees) into a folder.

    python scripts/tiny_bundle.py model/        -> model/model.joblib

CI has no real data or model, so the Docker job builds the image around this bundle to check
that the container starts and serves predictions. Same code path as the real bundle
(deploy_model.build_bundle), only the data and tree sizes differ.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from conftest import TINY_PARAMS, TINY_TREES, fake_survey  # noqa: E402

from salary_intel.deploy_model import build_bundle  # noqa: E402
from salary_intel.salary_pipeline import phase3  # noqa: E402

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "model")
    X, y = phase3(fake_survey())
    build_bundle(X, y, TINY_PARAMS, TINY_TREES, out, val_rmse=0.5)
    for extra in out.glob("lgbm_q*_deploy.txt"):   # only model.joblib is needed
        extra.unlink()
