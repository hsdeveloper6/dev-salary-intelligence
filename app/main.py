"""The web server (FastAPI). Model logic lives in salary_intel/serve.py; this file is only HTTP.

    uvicorn app.main:app --reload        (from the repo root) then open http://127.0.0.1:8000
                                          interactive API docs: http://127.0.0.1:8000/docs

MODEL_PATH (environment variable) points at the bundle; default results/deploy/model.joblib,
built by `python -m salary_intel.deploy_model --build`.
"""
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, BeforeValidator, Field

from salary_intel.salary_pipeline import GROUP_LABELS
from salary_intel.serve import DEFAULT_BUNDLE, check_answers, load_bundle, predict

BUNDLE = load_bundle(os.environ.get("MODEL_PATH", DEFAULT_BUNDLE))   # once, at startup
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
app = FastAPI(title="Developer Salary Estimator",
              description="LightGBM trained on Stack Overflow surveys 2011-2026, "
                          "with a calibrated 90% range.")


def blank_to_none(v):
    """A blank form box arrives as "": treat it as 'not given'."""
    return None if v == "" else v


def Number(lo, hi):
    """Optional number in [lo, hi]. The limits sit on the float itself, so a blank (None)
    skips them instead of failing the comparison."""
    return Annotated[Annotated[float, Field(ge=lo, le=hi)] | None,
                     BeforeValidator(blank_to_none), Field(default=None)]


Answer = Annotated[str | None, BeforeValidator(blank_to_none), Field(default=None)]
Answers = Annotated[list[str], Field(default_factory=list)]


class Profile(BaseModel):
    """Every field is optional; blanks are labelled like skipped survey questions."""
    Age: Number(14, 90)
    YearsCode: Number(0, 60)
    WorkExp: Number(0, 60)
    OrgSize: Number(1, 1_000_000)
    Country_grouped: Answer
    Industry: Answer
    EdLevel: Answer
    RemoteWork: Answer
    MainBranch: Answer
    PurchaseInfluence: Answer
    DevType: Answers
    LearnCode: Answers
    LanguageHaveWorkedWith: Answers
    LanguageWantToWorkWith: Answers
    Employment: Answers


class Factor(BaseModel):
    label: str
    pct: float


class Prediction(BaseModel):
    salary: float
    low: float
    high: float
    level: int
    average: float
    yearsCodePro: float | None
    factors: list[Factor]


@app.get("/", include_in_schema=False)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {
        "options": BUNDLE["options"], "defaults": BUNDLE["defaults"],
        "labels": GROUP_LABELS, "meta": BUNDLE["meta"]})


@app.post("/predict", response_model=Prediction)
def predict_salary(profile: Profile):
    form = profile.model_dump()
    bad = check_answers(BUNDLE, form)
    if bad:
        raise HTTPException(status_code=422, detail=bad)
    return predict(BUNDLE, form)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return BUNDLE["meta"]
