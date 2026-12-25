"""Streamlit frontend for the defect prediction service.

Communicates with the FastAPI backend over HTTP only. It has no knowledge of
models, PyTorch, or the `sdp` package, so swapping this for a React app would
require no backend changes.
"""

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("SDP_API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT = 30

# Figures below come from reports/evaluation_report.md (M8, held-out test split).
EVAL_NOTE = (
    "Scores are model scores, not calibrated probabilities: the evaluation found the model "
    "overconfident. On held-out contest-style C++ the model reached macro-F1 0.355 and "
    "accuracy 0.378 over the nine classes, so treat a prediction as a hint, not a verdict."
)

CLASS_CAVEATS = {
    "LINKER": (
        "LINKER was the weakest class in the evaluation (test F1 about 0.08, only 54 test "
        "files). Treat this prediction with extra caution."
    ),
    "SIGFPE": (
        "SIGFPE is a small class (110 test files, test F1 about 0.27), so expect more "
        "uncertainty than for the large classes."
    ),
    "NZEC": (
        "NZEC is a small class (66 test files). Its test F1 was about 0.68, the highest of "
        "the nine, but it rests on few examples."
    ),
}

st.set_page_config(page_title="Software Defect Prediction", page_icon="🔍", layout="wide")


def check_health() -> dict | None:
    """Return backend health, or None if unreachable."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def request_prediction(code: str) -> tuple[dict | None, str | None]:
    """Return (result, error_message)."""
    try:
        response = requests.post(f"{API_URL}/predict", json={"code": code}, timeout=REQUEST_TIMEOUT)
        if response.status_code == 422:
            return None, "The API rejected this input. Is the snippet empty or too long?"
        if response.status_code == 500:
            return None, "The model failed on this input. See the server log."
        response.raise_for_status()
        return response.json(), None
    except requests.ConnectionError:
        return None, f"Cannot reach the API at {API_URL}. Is the server running?"
    except requests.Timeout:
        return None, "The request timed out."
    except requests.RequestException as exc:
        return None, f"Request failed: {exc}"


def render_result(result: dict) -> None:
    """Show the prediction, the nine model scores and the relevant warnings."""
    if result["is_placeholder"]:
        st.warning(
            "⚠️ **Placeholder model.** These predictions are randomly "
            "generated and carry no meaning."
        )

    if result.get("truncated"):
        st.warning(
            f"**Long input.** This code has {result['tokens_total']:,} tokens, but the model "
            f"reads only the first {result['tokens_read']}. Anything after that point did not "
            "influence the prediction."
        )

    left, right = st.columns([1, 2])
    with left:
        st.metric("Predicted class", result["predicted_class"])
        st.metric(
            "Model score",
            f"{result['confidence']:.1%}",
            help="The model's score for the predicted class. Not a calibrated probability.",
        )
        caveat = CLASS_CAVEATS.get(result["predicted_class"])
        if caveat:
            st.info(caveat)
    with right:
        df = pd.DataFrame(result["probabilities"])
        chart = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("label:N", sort=None, title=None),  # keep class-ID order
                y=alt.Y("probability:Q", title="Model score", scale=alt.Scale(domain=[0, 1])),
                tooltip=["label", alt.Tooltip("probability:Q", title="Model score", format=".1%")],
            )
        )
        st.altair_chart(chart, width="stretch")

    st.caption(EVAL_NOTE)
    with st.expander("Raw response"):
        st.json(result)


st.title("🔍 Software Defect Prediction")
st.caption("Multiclass defect classification for C++ source code (CodeBERT, nine classes)")

health = check_health()

with st.sidebar:
    st.header("Service status")
    if health is None:
        st.error("Backend unreachable")
        st.code("python -m uvicorn sdp.api.main:app --port 8000", language="bash")
    else:
        st.success("Backend connected")
        st.metric("Model", health["model_name"])
        st.metric("Classes", health["num_classes"])
        if health.get("device"):
            st.metric("Device", f"{health['device']} ({health.get('precision', '?')})")
        if health.get("is_placeholder"):
            st.warning("Placeholder model")

SAMPLE = """#include <iostream>
using namespace std;

int main() {
    int n;
    cin >> n
    cout << n * 2 << endl;
    return 0;
}"""

code = st.text_area("Source code", value=SAMPLE, height=280)

if st.button("Analyse", type="primary", disabled=health is None):
    if not code.strip():
        st.warning("Please enter some code.")
    else:
        with st.spinner("Analysing..."):
            result, error = request_prediction(code)

        if error:
            st.error(error)
        else:
            render_result(result)
