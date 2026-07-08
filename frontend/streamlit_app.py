"""BladeMatch — Streamlit UI (PRD §9).

A thin client over the FastAPI backend. Run with:
    streamlit run frontend/streamlit_app.py

Expects the backend at BLADEMATCH_API_URL (default http://127.0.0.1:8000).
"""
from __future__ import annotations

import json
import os
import time

import httpx
import plotly.graph_objects as go
import streamlit as st

API_URL = os.getenv("BLADEMATCH_API_URL", "http://127.0.0.1:8000")


def px_colors(n: int) -> list[str]:
    base = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    return [base[i % len(base)] for i in range(n)]

# PRD §9.1 processing steps shown in the progress stepper.
STEP_LABELS = {
    "detecting_rink": "Detecting rink",
    "tracking_player": "Tracking player",
    "estimating_pose": "Estimating pose",
    "3d_reconstruction": "3D reconstruction",
    "action_segmentation": "Action segmentation",
    "feature_extraction": "Feature extraction",
    "matching": "Matching",
    "complete": "Complete",
    "queued": "Queued",
    "failed": "Failed",
}


st.set_page_config(page_title="BladeMatch", page_icon="🏒", layout="wide")
st.title("🏒 BladeMatch")
st.caption("Upload hockey footage → get an NHL skater biomechanics similarity report.")


@st.cache_data(ttl=60)
def fetch_players() -> list[dict]:
    try:
        r = httpx.get(f"{API_URL}/api/v1/players", timeout=10.0)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.warning(f"Could not reach backend at {API_URL}: {e}")
        return []


def upload_video(file_bytes: bytes, filename: str, params: dict) -> dict | None:
    files = {"video": (filename, file_bytes, "video/mp4")}
    try:
        r = httpx.post(f"{API_URL}/api/v1/analyze", files=files, data=params, timeout=60.0)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        st.error(f"Upload failed ({e.response.status_code}): {e.response.text}")
        return None
    except Exception as e:
        st.error(f"Upload failed: {e}")
        return None


def poll_status(job_id: str, timeout: float = 120.0) -> dict | None:
    deadline = time.time() + timeout
    last = None
    progress = st.progress(0.0, text="Queued…")
    while time.time() < deadline:
        try:
            r = httpx.get(f"{API_URL}/api/v1/jobs/{job_id}/status", timeout=10.0)
            r.raise_for_status()
            last = r.json()
        except Exception:
            last = {"status": "processing", "step": "unknown", "progress": 0.0}
        label = STEP_LABELS.get(last.get("step", ""), last.get("step", ""))
        progress.progress(
            min(1.0, last.get("progress", 0.0)),
            text=f"{label} ({last.get('status', '')})",
        )
        if last.get("status") in ("complete", "failed"):
            return last
        time.sleep(0.5)
    st.error("Timed out waiting for results.")
    return last


def fetch_results(job_id: str) -> dict | None:
    try:
        r = httpx.get(f"{API_URL}/api/v1/results/{job_id}", timeout=10.0)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Failed to fetch results: {e}")
        return None


# --- Sidebar: player DB browser --------------------------------------------

with st.sidebar:
    st.header("NHL Reference DB")
    players = fetch_players()
    if players:
        st.caption(f"{len(players)} players loaded")
        pos = st.selectbox("Filter by position", ["All", "F", "D", "C", "LW", "RW"])
        for p in players:
            if pos != "All" and p["position"] != pos:
                continue
            clips = sum(p.get("clip_counts", {}).values())
            st.markdown(
                f"**{p['first_name']} {p['last_name']}** · "
                f"{p['team']} #{p['jersey_number']} · {p['position']} · {clips} clips"
            )
    else:
        st.info("Start the backend (`uvicorn app.main:app`) to load players.")


# --- Main: upload flow (PRD §9.1) ------------------------------------------

st.header("1. Upload footage")
col1, col2 = st.columns([3, 2])

with col1:
    uploaded = st.file_uploader(
        "Drag and drop a video (MP4/MOV, max 500MB)",
        type=["mp4", "mov", "avi", "mkv"],
    )
    yt_url = st.text_input("…or paste a YouTube link (Phase 1: scraped server-side)")

with col2:
    height = st.number_input("Player height (cm)", min_value=80, max_value=230, value=140)
    position = st.selectbox("Position", ["F", "D", "C", "LW", "RW"], index=1)
    name = st.text_input("Player name (optional)", value="Little Brother")
    hint = st.selectbox("Action hint", ["auto", "skating", "shot", "both"], index=0)

if st.button("Analyze", type="primary", disabled=uploaded is None):
    if uploaded is None:
        st.warning("Please upload a video file.")
    else:
        params = {
            "player_height_cm": int(height),
            "player_position": position,
            "player_name": name or None,
            "action_hint": hint,
        }
        with st.spinner("Uploading…"):
            resp = upload_video(uploaded.getvalue(), uploaded.name, params)
        if resp:
            st.success(f"Job submitted: `{resp['job_id']}`")
            st.session_state["job_id"] = resp["job_id"]
            status = poll_status(resp["job_id"])
            if status and status.get("status") == "complete":
                st.session_state["results"] = fetch_results(resp["job_id"])
            elif status and status.get("status") == "failed":
                st.error(f"Pipeline failed: {status.get('error')}")

# --- Results dashboard (PRD §9.2) ------------------------------------------

results = st.session_state.get("results")
if results:
    st.header("2. Results")
    inp = results.get("input") or {}
    c1, c2, c3 = st.columns(3)
    c1.metric("Duration", f"{inp.get('duration_seconds', 0):.1f}s")
    c2.metric("Actions", ", ".join(inp.get("actions_detected", [])) or "—")
    c3.metric("Quality", f"{inp.get('quality_score', 0):.2f}")

    res = results.get("results", {})
    for action_type, ar in res.items():
        st.subheader(f"{action_type.replace('_', ' ').title()} Match")
        matches = ar.get("matches", [])
        if not matches:
            st.info("No matches returned for this action.")
            continue

        mcol1, mcol2 = st.columns([1, 1])

        # Donut chart of top-5 (PRD §9.2).
        with mcol1:
            labels = [m["player"] for m in matches]
            values = [m["similarity"] * 100 for m in matches]
            fig = go.Figure(
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.6,
                    textinfo="label+percent",
                    marker=dict(colors=px_colors(len(labels))),
                )
            )
            fig.update_layout(title="Top NHL matches (%)", height=320)
            st.plotly_chart(fig, use_container_width=True)

        # Matches table.
        with mcol2:
            st.markdown("**Matches**")
            st.dataframe(
                [
                    {
                        "Player": m["player"],
                        "Similarity %": round(m["similarity"] * 100, 1),
                        "Confidence": round(m["confidence"], 2),
                    }
                    for m in matches
                ],
                hide_index=True,
            )

        # "What makes you like X" breakdown (PRD §9.2 / §12 risk mitigation).
        breakdown = ar.get("feature_breakdown", {})
        top_name = matches[0]["player"]
        st.markdown(f"**What makes you like {top_name}**")
        if breakdown:
            # Feature radar: top features by percentile (PRD §9.2).
            names = list(breakdown.keys())
            values = [breakdown[n]["percentile"] for n in names]
            radar = go.Figure(
                go.Scatterpolar(r=values + values[:1], theta=names + names[:1], fill="toself")
            )
            radar.update_layout(
                polar=dict(radialaxis=dict(range=[0, 100])),
                title=f"Feature percentiles vs. NHL DB (top match: {top_name})",
                height=380,
            )
            st.plotly_chart(radar, use_container_width=True)

            with st.expander("Feature values"):
                st.dataframe(
                    [
                        {
                            "Feature": n,
                            "Your value": round(breakdown[n]["value"], 3),
                            "Percentile": breakdown[n]["percentile"],
                        }
                        for n in names
                    ],
                    hide_index=True,
                )
        else:
            st.caption("No feature breakdown available.")

    # Export (PRD §9.3).
    st.header("3. Export")
    st.download_button(
        "Download JSON report",
        data=json.dumps(results, indent=2),
        file_name=f"bladematch_{st.session_state.get('job_id','report')}.json",
        mime="application/json",
    )
