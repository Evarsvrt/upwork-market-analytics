"""Streamlit web application for Upwork market trend analytics and AI insights."""

from __future__ import annotations

import io
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google import genai
from google.genai import types

from parser import CSV_COLUMNS, parse_docx

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DOCX_PATH = BASE_DIR / "upwork_jobs.docx"
DEFAULT_CSV_PATH = BASE_DIR / "jobs_clean.csv"

PALETTE = [
    "#38BDF8",
    "#2DD4BF",
    "#818CF8",
    "#F59E0B",
    "#FB7185",
    "#34D399",
    "#A78BFA",
    "#94A3B8",
]

EXPERIENCE_ORDER = ["Entry", "Intermediate", "Expert", "Not specified"]
PROPOSALS_ORDER = [
    "Less than 5",
    "5 to 10",
    "10 to 15",
    "15 to 20",
    "20 to 50",
    "50+",
    "Unknown",
]
HIRE_BUCKET_ORDER = ["0% / Нові", "1–50%", "50%+"]
TENURE_ORDER = ["Новий (2026)", "З досвідом (до 2026)", "Невідомо"]
FRESHNESS_ORDER = ["Сьогодні / Вчора", "2–3 дні тому", "4+ днів тому", "Не вказано"]

GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
)

QUICK_QUESTIONS = [
    "Які топ-10 технологій найчастіше просять клієнти?",
    "Який медіанний рейт пропонують для Expert та Intermediate?",
    "Які бізнес-домени та типи проєктів зараз переважають?",
    "З яких країн клієнти найчастіше і де вищі ставки?",
    "Яка реальна конкуренція: де є інтерв'ю, а де 50+ заявок без переглядів?",
]


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.15rem;
                padding-bottom: 2rem;
                max-width: 1440px;
            }
            [data-testid="stHeader"] {
                background-color: rgba(11, 17, 32, 0.85);
            }
            [data-testid="stMetric"] {
                background: linear-gradient(180deg, #1E293B 0%, #162033 100%);
                border: 1px solid #334155;
                border-radius: 12px;
                padding: 0.95rem 1.15rem;
                box-shadow: 0 4px 14px rgba(2, 6, 23, 0.35);
            }
            [data-testid="stMetricLabel"] {
                font-size: 0.84rem;
                font-weight: 600;
                color: #94A3B8;
                letter-spacing: 0.01em;
            }
            [data-testid="stMetricValue"] {
                font-size: 1.5rem;
                font-weight: 700;
                color: #F8FAFC;
            }
            [data-testid="stMetricDelta"] {
                color: #38BDF8;
                font-size: 0.82rem;
            }
            [data-testid="stExpander"] {
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 10px;
            }
            .app-subtitle {
                color: #94A3B8;
                font-size: 0.95rem;
                margin-top: -0.45rem;
                margin-bottom: 0.85rem;
            }
            hr {
                border-color: #1E293B;
                margin-top: 0.9rem;
                margin-bottom: 1.1rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in CSV_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    out = out[CSV_COLUMNS]

    for col in ("rate_min", "rate_max", "client_hire_rate"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["interviewing_count"] = (
        pd.to_numeric(out["interviewing_count"], errors="coerce").fillna(0).astype(int)
    )

    text_cols = [
        "title",
        "posted_when",
        "freshness",
        "budget_type",
        "experience_level",
        "duration",
        "workload",
        "client_country",
        "member_since",
        "client_tenure",
        "proposals_count",
        "last_viewed",
        "skills",
        "domain",
        "summary",
    ]
    for col in text_cols:
        out[col] = out[col].fillna("").astype(str).str.strip()

    out["rate_mid"] = (out["rate_min"] + out["rate_max"]) / 2.0
    return out


@st.cache_data(show_spinner=False)
def load_data_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    df = parse_docx(io.BytesIO(file_bytes))
    return _normalize_dataframe(df)


@st.cache_data(show_spinner=False)
def load_default_data(docx_path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    docx_path = Path(docx_path_str)
    if docx_path.exists():
        df = parse_docx(docx_path)
        try:
            df.to_csv(DEFAULT_CSV_PATH, index=False, encoding="utf-8-sig")
        except OSError:
            pass
        return _normalize_dataframe(df)
    if DEFAULT_CSV_PATH.exists():
        return _normalize_dataframe(pd.read_csv(DEFAULT_CSV_PATH))
    return _normalize_dataframe(pd.DataFrame(columns=CSV_COLUMNS))


def _explode_skills(df: pd.DataFrame) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    total_jobs = len(df)
    for raw in df["skills"]:
        if not raw:
            continue
        seen_in_job = {s.strip() for s in str(raw).split(",") if s.strip()}
        counter.update(seen_in_job)

    if not counter:
        return pd.DataFrame(columns=["skill", "count", "share_pct"])

    rows = [
        {
            "skill": skill,
            "count": cnt,
            "share_pct": round(cnt / total_jobs * 100, 1) if total_jobs else 0.0,
        }
        for skill, cnt in counter.most_common()
    ]
    return pd.DataFrame(rows)


def _fmt_rate(val: float) -> str:
    if pd.isna(val):
        return "Н/Д"
    if abs(val - round(val)) < 0.05:
        return f"${round(val):.0f}/год"
    return f"${val:.1f}/год"


def _bucket_hire_rate(val: float) -> str:
    if pd.isna(val) or val <= 0:
        return "0% / Нові"
    if val <= 50:
        return "1–50%"
    return "50%+"


def _apply_plotly_layout(
    fig: go.Figure,
    height: int = 420,
    top_margin: int = 78,
    show_legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(t=top_margin, l=20, r=20, b=20),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#F8FAFC"),
        title=dict(
            font=dict(size=15, color="#F8FAFC"),
            x=0,
            xanchor="left",
            y=0.98,
            yref="container",
            yanchor="top",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(size=11, color="#CBD5E1"),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.14)",
        zerolinecolor="rgba(148, 163, 184, 0.25)",
        tickfont=dict(color="#CBD5E1"),
        title_font=dict(color="#94A3B8"),
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.14)",
        zerolinecolor="rgba(148, 163, 184, 0.25)",
        tickfont=dict(color="#CBD5E1"),
        title_font=dict(color="#94A3B8"),
    )
    return fig


def get_gemini_api_key() -> str | None:
    """Safely look up GEMINI_API_KEY without crashing if secrets.toml is absent."""
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return str(key).strip()
    except Exception:
        pass
    env_key = os.environ.get("GEMINI_API_KEY")
    return env_key.strip() if env_key else None


def build_analytics_context(df_full: pd.DataFrame) -> str:
    """Build exact aggregated metrics and a compact row extract for grounded AI answers."""
    total = len(df_full)
    hourly_df = df_full[df_full["budget_type"] == "Hourly"].copy()
    fixed_df = df_full[df_full["budget_type"] == "Fixed"].copy()

    lines: list[str] = []
    lines.append("=== ЗАГАЛЬНА СТАТИСТИКА ДАТАСЕТУ ===")
    lines.append(f"Всього вакансій: {total}")
    lines.append(
        f"Hourly вакансій: {len(hourly_df)} ({len(hourly_df) / total * 100:.1f}%)"
        if total
        else "Hourly вакансій: 0"
    )
    lines.append(
        f"Fixed вакансій: {len(fixed_df)} ({len(fixed_df) / total * 100:.1f}%)"
        if total
        else "Fixed вакансій: 0"
    )

    if not hourly_df.empty:
        valid_h = hourly_df.dropna(subset=["rate_min", "rate_max"])
        if not valid_h.empty:
            lines.append(
                f"Погодинні ставки (загалом, n={len(valid_h)}): "
                f"медіана rate_min=${valid_h['rate_min'].median():.2f}, "
                f"медіана rate_max=${valid_h['rate_max'].median():.2f}, "
                f"медіана середньої точки=${valid_h['rate_mid'].median():.2f}, "
                f"середнє rate_min=${valid_h['rate_min'].mean():.2f}, "
                f"середнє rate_max=${valid_h['rate_max'].mean():.2f}, "
                f"середнє середньої точки=${valid_h['rate_mid'].mean():.2f}, "
                f"діапазон=${valid_h['rate_min'].min():.2f}-${valid_h['rate_max'].max():.2f}."
            )

        lines.append("\n=== ПОГОДИННІ СТАВКИ ЗА РІВНЕМ СКЛАДНОСТІ ===")
        for lvl in EXPERIENCE_ORDER:
            sub = valid_h[valid_h["experience_level"] == lvl]
            if not sub.empty:
                lines.append(
                    f"- {lvl} (n={len(sub)}): "
                    f"медіана ${sub['rate_min'].median():.2f}–${sub['rate_max'].median():.2f}/год "
                    f"(медіана середини ${sub['rate_mid'].median():.2f}/год), "
                    f"середнє ${sub['rate_min'].mean():.2f}–${sub['rate_max'].mean():.2f}/год."
                )

    if not fixed_df.empty:
        lines.append("\n=== ПРОЄКТИ З ФІКСОВАНИМ БЮДЖЕТОМ (FIXED) ===")
        for _, r in fixed_df.iterrows():
            budget_txt = (
                f"${r['rate_min']:,.0f}" if pd.notna(r["rate_min"]) else "За домовленістю (плейсхолдер відфільтровано)"
            )
            lines.append(
                f"- {r['title']} | бюджет={budget_txt} | рівень={r['experience_level']} | "
                f"країна={r['client_country']} | клієнт={r['client_tenure']} | інтерв'ю={r['interviewing_count']}"
            )

    skills_df = _explode_skills(df_full)
    lines.append("\n=== ТОП-20 ТЕХНОЛОГІЙ ТА СКІЛІВ ===")
    for _, r in skills_df.head(20).iterrows():
        lines.append(f"- {r['skill']}: {int(r['count'])} вакансій ({r['share_pct']}%)")

    lines.append("\n=== РОЗПОДІЛ ЗА ДОМЕНАМИ ===")
    for dom, cnt in df_full["domain"].value_counts().items():
        lines.append(f"- {dom}: {int(cnt)} ({cnt / total * 100:.1f}%)")

    lines.append("\n=== СВІЖІСТЬ ПУБЛІКАЦІЙ ===")
    for fr, cnt in df_full["freshness"].value_counts().items():
        lines.append(f"- {fr}: {int(cnt)} ({cnt / total * 100:.1f}%)")

    lines.append("\n=== ГЕОГРАФІЯ КЛІЄНТІВ ТА СТАВКИ ПО КРАЇНАХ ===")
    for country, grp in df_full.groupby("client_country"):
        h_grp = grp[grp["budget_type"] == "Hourly"].dropna(subset=["rate_min", "rate_max"])
        hire_mean = grp["client_hire_rate"].dropna().mean()
        hire_str = f"{hire_mean:.1f}%" if pd.notna(hire_mean) else "Н/Д"
        int_jobs = int((grp["interviewing_count"] > 0).sum())
        if not h_grp.empty:
            rate_str = (
                f"середня мін=${h_grp['rate_min'].mean():.2f}, макс=${h_grp['rate_max'].mean():.2f}, "
                f"середня середина=${h_grp['rate_mid'].mean():.2f}, медіана середини=${h_grp['rate_mid'].median():.2f}"
            )
        else:
            rate_str = "тільки Fixed-price проєкти"
        lines.append(
            f"- {country}: {len(grp)} вак. (Hourly={len(h_grp)}, Fixed={len(grp) - len(h_grp)}, з інтерв'ю={int_jobs}), "
            f"hire rate={hire_str}, {rate_str}"
        )

    lines.append("\n=== ЯКІСТЬ КЛІЄНТІВ, КОНКУРЕНЦІЯ ТА ІНТЕРВ'Ю ===")
    lines.append("Розподіл за давністю реєстрації (Member since):")
    for tenure, grp in df_full.groupby("client_tenure"):
        with_int = int((grp["interviewing_count"] > 0).sum())
        pct = with_int / len(grp) * 100 if len(grp) else 0.0
        lines.append(
            f"- {tenure}: {len(grp)} вак., з інтерв'ю={with_int} ({pct:.1f}%), сумарно інтерв'ю={int(grp['interviewing_count'].sum())}"
        )

    temp_hr = df_full.copy()
    temp_hr["hire_bucket"] = temp_hr["client_hire_rate"].apply(_bucket_hire_rate)
    lines.append("Розподіл за Hire Rate:")
    for bucket in HIRE_BUCKET_ORDER:
        grp = temp_hr[temp_hr["hire_bucket"] == bucket]
        if not grp.empty:
            with_int = int((grp["interviewing_count"] > 0).sum())
            pct = with_int / len(grp) * 100
            lines.append(f"- {bucket}: {len(grp)} вак., з інтерв'ю={with_int} ({pct:.1f}%)")

    lines.append("Розподіл Proposals:")
    for prop, cnt in df_full["proposals_count"].value_counts().items():
        lines.append(f"- {prop}: {int(cnt)} вакансій")

    active_int = df_full[df_full["interviewing_count"] > 0]
    lines.append(
        f"Вакансії з активними інтерв'ю (Interviewing > 0): {len(active_int)} із {total} "
        f"(сумарно інтерв'ю: {int(df_full['interviewing_count'].sum())}):"
    )
    for _, r in active_int.sort_values("interviewing_count", ascending=False).iterrows():
        lines.append(
            f"  * {r['title']} | interviewing={r['interviewing_count']} | proposals={r['proposals_count']} | "
            f"last_viewed={r['last_viewed']} | країна={r['client_country']} | {r['client_tenure']} ({r['member_since']}) | "
            f"hire_rate={r['client_hire_rate']:.0f}% | {r['budget_type']}"
        )

    high_prop_no_int = df_full[
        (df_full["proposals_count"] == "50+") & (df_full["interviewing_count"] == 0)
    ]
    lines.append(
        f"Вакансії з 50+ заявками та 0 інтерв'ю: {len(high_prop_no_int)} із {total}. "
        f"Розподіл last_viewed серед них: {high_prop_no_int['last_viewed'].value_counts().to_dict()}"
    )

    lines.append("\n=== ПОВНИЙ ВИТЯГ ВАКАНСІЙ (jobs_clean.csv) ===")
    for idx, r in df_full.iterrows():
        rate_txt = (
            f"${r['rate_min']:.0f}-${r['rate_max']:.0f}/hr"
            if r["budget_type"] == "Hourly" and pd.notna(r["rate_min"])
            else (
                f"${r['rate_min']:,.0f} Fixed"
                if pd.notna(r["rate_min"])
                else "За домовленістю (Fixed)"
            )
        )
        hire_txt = f"{r['client_hire_rate']:.0f}%" if pd.notna(r["client_hire_rate"]) else "Н/Д"
        snippet = " ".join(str(r["summary"]).split())[:220]
        lines.append(
            f"[{idx + 1}] {r['title']} | Опубліковано: {r['posted_when']} ({r['freshness']}) | "
            f"Домен: {r['domain']} | {r['budget_type']} ({rate_txt}) | "
            f"Рівень: {r['experience_level']} | Тривалість: {r['duration']} | Зайнятість: {r['workload']} | "
            f"Країна: {r['client_country']} (hire rate: {hire_txt}, {r['client_tenure']}, з {r['member_since']}) | "
            f"Proposals: {r['proposals_count']} | Interviewing: {r['interviewing_count']} | Last viewed: {r['last_viewed']} | "
            f"Skills: {r['skills']} | Коротко: {snippet}"
        )

    return "\n".join(lines)


def ask_gemini_analyst(question: str, context_text: str, api_key: str) -> tuple[str, str]:
    """Query Gemini Flash-Lite with automatic model fallback using grounded dataset context."""
    client = genai.Client(api_key=api_key)
    system_instruction = (
        "Ти — точний бізнес-аналітик ринку IT-фрілансу на Upwork. "
        "Відповідай українською мовою, структуровано, лаконічно й по суті (використовуй списки, точні цифри, відсотки та назви вакансій). "
        "Спирайся ВИКЛЮЧНО на наведені нижче агреговані дані та витяг із jobs_clean.csv. "
        "Категорично заборонено вигадувати числа, вакансії або факти, яких немає в контексті. "
        "Якщо в контексті чогось бракує — чесно вкажи це."
    )
    prompt = f"ДАНІ АНАЛІЗУ РИНКУ:\n{context_text}\n\nЗАПИТАННЯ КОРИСТУВАЧА:\n{question}"
    errors: list[str] = []
    for model_name in GEMINI_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                ),
            )
            answer = (response.text or "").strip() or "Модель не повернула текстової відповіді."
            return answer, model_name
        except Exception as exc:
            err_msg = str(exc)
            upper_msg = err_msg.upper()
            if (
                "API_KEY_INVALID" in upper_msg
                or "PERMISSION_DENIED" in upper_msg
                or "401" in err_msg
            ):
                raise
            errors.append(f"{model_name}: {err_msg}")
    raise RuntimeError("Усі налаштовані моделі Gemini недоступні:\n- " + "\n- ".join(errors))


def _render_client_quality_chart(df_filtered: pd.DataFrame) -> None:
    """Render 'Портрет клієнтів, які проводять інтерв'ю' with interactive dimension selector."""
    work = df_filtered.copy()
    work["hire_bucket"] = work["client_hire_rate"].apply(_bucket_hire_rate)
    work["has_interview"] = work["interviewing_count"] > 0

    view_mode = st.radio(
        "Розріз портрета клієнтів",
        options=["Hire Rate × Давність", "За давністю (Member since)", "За країною клієнта"],
        horizontal=True,
        label_visibility="collapsed",
        key="client_portrait_mode",
    )

    if view_mode == "Hire Rate × Давність":
        agg = (
            work.groupby(["hire_bucket", "client_tenure"], as_index=False)
            .agg(
                jobs_total=("title", "count"),
                jobs_with_int=("has_interview", "sum"),
                total_interviews=("interviewing_count", "sum"),
            )
        )
        agg["interview_share"] = (agg["jobs_with_int"] / agg["jobs_total"] * 100).round(1)
        agg["label"] = agg.apply(
            lambda r: f"{r['interview_share']:.0f}% ({int(r['jobs_with_int'])}/{int(r['jobs_total'])})",
            axis=1,
        )
        present_buckets = [b for b in HIRE_BUCKET_ORDER if b in agg["hire_bucket"].values]
        present_tenures = [t for t in TENURE_ORDER if t in agg["client_tenure"].values]

        fig = px.bar(
            agg,
            x="hire_bucket",
            y="interview_share",
            color="client_tenure",
            barmode="group",
            text="label",
            category_orders={
                "hire_bucket": present_buckets,
                "client_tenure": present_tenures,
            },
            color_discrete_map={
                "Новий (2026)": "#38BDF8",
                "З досвідом (до 2026)": "#F59E0B",
                "Невідомо": "#94A3B8",
            },
            title="Портрет клієнтів з інтерв'ю (Hire Rate × Давність)",
            labels={
                "hire_bucket": "Hire Rate клієнта",
                "interview_share": "Частка вакансій з інтерв'ю (%)",
                "client_tenure": "Категорія клієнта",
            },
            custom_data=["jobs_with_int", "jobs_total", "total_interviews"],
        )
        fig.update_traces(
            textposition="outside",
            textfont=dict(size=12, color="#F8FAFC"),
            cliponaxis=False,
            hovertemplate=(
                "<b>%{x} · %{fullData.name}</b><br>"
                "Вакансій з інтерв'ю: %{customdata[0]} із %{customdata[1]} (%{y:.1f}%)<br>"
                "Усього інтерв'ю: %{customdata[2]}<extra></extra>"
            ),
        )
        max_y = float(agg["interview_share"].max()) if not agg.empty else 100.0
        fig.update_yaxes(range=[0, max(100.0, max_y) * 1.26], ticksuffix="%")
        _apply_plotly_layout(fig, height=370, top_margin=82, show_legend=True)
        st.plotly_chart(fig, width="stretch")

    elif view_mode == "За давністю (Member since)":
        agg = (
            work.groupby("client_tenure", as_index=False)
            .agg(
                jobs_total=("title", "count"),
                jobs_with_int=("has_interview", "sum"),
                total_interviews=("interviewing_count", "sum"),
                avg_hire_rate=("client_hire_rate", "mean"),
            )
        )
        agg["interview_share"] = (agg["jobs_with_int"] / agg["jobs_total"] * 100).round(1)
        agg["label"] = agg.apply(
            lambda r: f"{r['interview_share']:.0f}% ({int(r['jobs_with_int'])}/{int(r['jobs_total'])})",
            axis=1,
        )
        present_tenures = [t for t in TENURE_ORDER if t in agg["client_tenure"].values]

        fig = px.bar(
            agg,
            x="client_tenure",
            y="interview_share",
            color="client_tenure",
            text="label",
            category_orders={"client_tenure": present_tenures},
            color_discrete_map={
                "Новий (2026)": "#38BDF8",
                "З досвідом (до 2026)": "#F59E0B",
                "Невідомо": "#94A3B8",
            },
            title="Активність інтерв'ю за давністю (Member since)",
            labels={
                "client_tenure": "Давність реєстрації",
                "interview_share": "Частка вакансій з інтерв'ю (%)",
            },
            custom_data=["jobs_with_int", "jobs_total", "total_interviews"],
        )
        fig.update_traces(
            textposition="outside",
            textfont=dict(size=13, color="#F8FAFC"),
            cliponaxis=False,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Вакансій з інтерв'ю: %{customdata[0]} із %{customdata[1]} (%{y:.1f}%)<br>"
                "Усього інтерв'ю: %{customdata[2]}<extra></extra>"
            ),
        )
        max_y = float(agg["interview_share"].max()) if not agg.empty else 100.0
        fig.update_yaxes(range=[0, max(100.0, max_y) * 1.24], ticksuffix="%")
        _apply_plotly_layout(fig, height=370, top_margin=72, show_legend=False)
        st.plotly_chart(fig, width="stretch")

    else:
        agg = (
            work.groupby("client_country", as_index=False)
            .agg(
                jobs_total=("title", "count"),
                jobs_with_int=("has_interview", "sum"),
                total_interviews=("interviewing_count", "sum"),
                avg_hire_rate=("client_hire_rate", "mean"),
            )
        )
        agg["interview_share"] = (agg["jobs_with_int"] / agg["jobs_total"] * 100).round(1)
        agg["label"] = agg.apply(
            lambda r: f"{r['interview_share']:.0f}% ({int(r['jobs_with_int'])}/{int(r['jobs_total'])})",
            axis=1,
        )
        agg = agg.sort_values(["interview_share", "jobs_total"], ascending=[True, True])
        fig = px.bar(
            agg,
            x="interview_share",
            y="client_country",
            orientation="h",
            text="label",
            color="interview_share",
            color_continuous_scale=["#334155", "#0284C7", "#38BDF8"],
            title="Частка вакансій з інтерв'ю за країною",
            labels={
                "interview_share": "Частка вакансій з інтерв'ю (%)",
                "client_country": "",
            },
            custom_data=["jobs_with_int", "jobs_total", "total_interviews"],
        )
        fig.update_traces(
            textposition="outside",
            textfont=dict(size=12, color="#F8FAFC"),
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Вакансій з інтерв'ю: %{customdata[0]} із %{customdata[1]} (%{x:.1f}%)<br>"
                "Усього інтерв'ю: %{customdata[2]}<extra></extra>"
            ),
        )
        fig.update_coloraxes(showscale=False)
        fig.update_xaxes(range=[0, 128], ticksuffix="%")
        _apply_plotly_layout(fig, height=370, top_margin=72, show_legend=False)
        st.plotly_chart(fig, width="stretch")

    # Compact summary across all 3 dimensions
    tenure_parts: list[str] = []
    for t in [x for x in TENURE_ORDER if x in work["client_tenure"].values]:
        sub = work[work["client_tenure"] == t]
        cnt_int = int(sub["has_interview"].sum())
        tenure_parts.append(f"**{t}**: {cnt_int}/{len(sub)} ({cnt_int / len(sub) * 100:.0f}%)")
    hire_parts: list[str] = []
    for b in [x for x in HIRE_BUCKET_ORDER if x in work["hire_bucket"].values]:
        sub = work[work["hire_bucket"] == b]
        cnt_int = int(sub["has_interview"].sum())
        hire_parts.append(f"**{b}**: {cnt_int}/{len(sub)}")
    st.caption(
        "Як читати графік: висота стовпчика показує частку вакансій у цій групі, які дійшли до співбесід "
        "(Interviewing > 0). Допомагає оцінити, чи активно наймають нові клієнти (2026) порівняно з "
        f"досвідченими акаунтами. (Давність: {' · '.join(tenure_parts)} | Hire Rate: {' · '.join(hire_parts)})"
    )


def render_dashboard_tab(df_filtered: pd.DataFrame, total_count: int) -> None:
    if df_filtered.empty:
        st.info("За обраними фільтрами вакансій не знайдено. Спробуйте змінити умови у бічній панелі.")
        return

    hourly_df = df_filtered[df_filtered["budget_type"] == "Hourly"].dropna(
        subset=["rate_min", "rate_max"]
    )
    fixed_count = int((df_filtered["budget_type"] == "Fixed").sum())
    hourly_count = int((df_filtered["budget_type"] == "Hourly").sum())
    hourly_share = (hourly_count / len(df_filtered) * 100) if len(df_filtered) else 0.0

    top_domain_series = df_filtered["domain"].value_counts()
    top_domain = top_domain_series.index[0] if not top_domain_series.empty else "—"
    top_domain_cnt = int(top_domain_series.iloc[0]) if not top_domain_series.empty else 0
    top_domain_pct = (top_domain_cnt / len(df_filtered) * 100) if len(df_filtered) else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        delta_jobs = (
            f"з {total_count} у базі"
            if len(df_filtered) != total_count
            else "100% активної бази"
        )
        st.metric("Всього вакансій", f"{len(df_filtered)}", delta=delta_jobs, delta_color="off")

    with k2:
        if not hourly_df.empty:
            med_min = hourly_df["rate_min"].median()
            med_max = hourly_df["rate_max"].median()
            med_mid = hourly_df["rate_mid"].median()
            st.metric(
                "Медіанна погодинна ставка",
                f"${med_min:.0f}–{med_max:.0f} / год",
                delta=f"Середина: ${med_mid:.1f}/год (n={len(hourly_df)})",
                delta_color="off",
            )
        else:
            st.metric("Медіанна погодинна ставка", "Н/Д", delta="Немає Hourly проєктів", delta_color="off")

    with k3:
        st.metric(
            "Найпопулярніший домен",
            top_domain,
            delta=f"{top_domain_cnt} вак. ({top_domain_pct:.0f}%)",
            delta_color="off",
        )

    with k4:
        st.metric(
            "Частка Hourly проєктів",
            f"{hourly_share:.0f}%",
            delta=f"{hourly_count} Hourly / {fixed_count} Fixed",
            delta_color="off",
        )

    st.markdown("---")

    # Row 1: Chart 1 (Top 15 Skills) + Chart 2 (Domains)
    c1, c2 = st.columns([1.22, 1])
    with c1:
        skills_df = _explode_skills(df_filtered).head(15)
        if not skills_df.empty:
            skills_plot = skills_df.sort_values(["count", "skill"], ascending=[True, False])
            skills_plot["label"] = skills_plot.apply(
                lambda r: f"{int(r['count'])} ({r['share_pct']:.0f}%)", axis=1
            )
            fig_skills = px.bar(
                skills_plot,
                x="count",
                y="skill",
                orientation="h",
                text="label",
                title="Топ-15 найчастіших технологій та скілів",
                labels={"count": "Кількість вакансій", "skill": ""},
                color="count",
                color_continuous_scale=["#1E3A8A", "#0284C7", "#38BDF8"],
            )
            fig_skills.update_traces(
                textposition="outside",
                textfont=dict(size=12, color="#F8FAFC"),
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Вакансій: %{x}<br>Частка: %{customdata[0]}%<extra></extra>",
                customdata=skills_plot[["share_pct"]],
            )
            fig_skills.update_coloraxes(showscale=False)
            fig_skills.update_xaxes(range=[0, max(skills_plot["count"]) * 1.28])
            _apply_plotly_layout(fig_skills, height=440, top_margin=70, show_legend=False)
            st.plotly_chart(fig_skills, width="stretch")
        else:
            st.info("Немає даних про технології для обраних фільтрів.")

    with c2:
        dom_counts = (
            df_filtered["domain"]
            .value_counts()
            .rename_axis("domain")
            .reset_index(name="count")
        )
        fig_domains = px.pie(
            dom_counts,
            names="domain",
            values="count",
            hole=0.46,
            title="Розподіл запитів за доменами",
            color_discrete_sequence=PALETTE,
        )
        fig_domains.update_traces(
            domain=dict(y=[0.0, 0.84]),
            textposition="inside",
            textinfo="percent+value",
            textfont=dict(color="#F8FAFC", size=12),
            marker=dict(line=dict(color="#0B1120", width=2)),
            hovertemplate="<b>%{label}</b><br>Вакансій: %{value} (%{percent})<extra></extra>",
        )
        _apply_plotly_layout(fig_domains, height=440, top_margin=102, show_legend=True)
        st.plotly_chart(fig_domains, width="stretch")

    # Row 2: Chart 3 (Grouped Bar Rates Intermediate vs Expert) + Chart 4 (Geography & Avg Rates)
    c3, c4 = st.columns(2)
    with c3:
        if not hourly_df.empty:
            present_levels = [
                lvl for lvl in EXPERIENCE_ORDER if lvl in hourly_df["experience_level"].values
            ]
            rate_rows: list[dict[str, object]] = []
            for lvl in present_levels:
                sub = hourly_df[hourly_df["experience_level"] == lvl]
                med_min = float(sub["rate_min"].median())
                med_max = float(sub["rate_max"].median())
                rate_rows.append(
                    {
                        "experience_level": lvl,
                        "rate_kind": "Медіанна мін. ставка",
                        "median_rate": med_min,
                        "label": _fmt_rate(med_min),
                        "jobs_count": int(len(sub)),
                    }
                )
                rate_rows.append(
                    {
                        "experience_level": lvl,
                        "rate_kind": "Медіанна макс. ставка",
                        "median_rate": med_max,
                        "label": _fmt_rate(med_max),
                        "jobs_count": int(len(sub)),
                    }
                )

            rates_bar_df = pd.DataFrame(rate_rows)
            fig_rates = px.bar(
                rates_bar_df,
                x="experience_level",
                y="median_rate",
                color="rate_kind",
                barmode="group",
                text="label",
                category_orders={"experience_level": present_levels},
                color_discrete_map={
                    "Медіанна мін. ставка": "#38BDF8",
                    "Медіанна макс. ставка": "#2DD4BF",
                },
                title="Медіанні погодинні ставки: Intermediate vs Expert",
                labels={
                    "experience_level": "Рівень складності",
                    "median_rate": "Ставка ($ / год)",
                    "rate_kind": "Показник",
                },
                custom_data=["jobs_count"],
            )
            fig_rates.update_traces(
                textposition="outside",
                textfont=dict(size=14, color="#F8FAFC"),
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{x} · %{fullData.name}</b><br>"
                    "Медіана: $%{y:.1f}/год<br>"
                    "Вакансій у групі: %{customdata[0]}<extra></extra>"
                ),
            )
            max_rate = float(rates_bar_df["median_rate"].max()) if not rates_bar_df.empty else 50.0
            fig_rates.update_yaxes(range=[0, max_rate * 1.34], tickprefix="$")
            _apply_plotly_layout(fig_rates, height=420, top_margin=82, show_legend=True)
            st.plotly_chart(fig_rates, width="stretch")
        else:
            st.info("Немає погодинних проєктів для побудови порівняння ставок.")

    with c4:
        country_rows: list[dict[str, object]] = []
        for country, grp in df_filtered.groupby("client_country"):
            h_grp = grp[grp["budget_type"] == "Hourly"].dropna(subset=["rate_min", "rate_max"])
            avg_mid = float(h_grp["rate_mid"].mean()) if not h_grp.empty else None
            label = (
                f"{len(grp)} вак. · ~${avg_mid:.0f}/год"
                if avg_mid is not None
                else f"{len(grp)} вак. · Fixed"
            )
            country_rows.append(
                {
                    "client_country": country,
                    "jobs_count": int(len(grp)),
                    "hourly_count": int(len(h_grp)),
                    "avg_hourly_mid": avg_mid,
                    "label": label,
                    "rate_hover": f"${avg_mid:.1f}/год" if avg_mid is not None else "Тільки Fixed",
                }
            )
        geo_df = pd.DataFrame(country_rows).sort_values(
            ["jobs_count", "avg_hourly_mid"], ascending=[True, True], na_position="first"
        )
        has_numeric_color = geo_df["avg_hourly_mid"].notna().any()
        if has_numeric_color:
            geo_df["color_val"] = geo_df["avg_hourly_mid"].fillna(0.0)
            fig_geo = px.bar(
                geo_df,
                x="jobs_count",
                y="client_country",
                orientation="h",
                text="label",
                color="color_val",
                color_continuous_scale=["#1E3A8A", "#0284C7", "#38BDF8"],
                title="Географія клієнтів і середні ставки",
                labels={
                    "jobs_count": "Кількість вакансій",
                    "client_country": "",
                    "color_val": "Сер. ставка ($/год)",
                },
                custom_data=["rate_hover", "hourly_count"],
            )
        else:
            fig_geo = px.bar(
                geo_df,
                x="jobs_count",
                y="client_country",
                orientation="h",
                text="label",
                title="Географія клієнтів і середні ставки",
                labels={"jobs_count": "Кількість вакансій", "client_country": ""},
                custom_data=["rate_hover", "hourly_count"],
                color_discrete_sequence=["#38BDF8"],
            )
        fig_geo.update_traces(
            textposition="outside",
            textfont=dict(size=12, color="#F8FAFC"),
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>Вакансій: %{x} (Hourly: %{customdata[1]})<br>"
                "Сер. погодинна ставка: %{customdata[0]}<extra></extra>"
            ),
        )
        fig_geo.update_coloraxes(showscale=False)
        fig_geo.update_xaxes(range=[0, max(geo_df["jobs_count"]) * 1.48])
        _apply_plotly_layout(fig_geo, height=420, top_margin=70, show_legend=False)
        st.plotly_chart(fig_geo, width="stretch")

    # Row 3: Chart 5 (Competition & Client Quality / Interviewing Portrait)
    st.markdown("#### Конкуренція та якість клієнтів (Proposals та Інтерв'ю)")
    comp_left, comp_right = st.columns([1, 1.35])
    with comp_left:
        comp_df = df_filtered.copy()
        comp_df["interview_status"] = comp_df["interviewing_count"].apply(
            lambda n: "Є інтерв'ю (>0)" if n > 0 else "Без інтерв'ю (0)"
        )
        prop_agg = (
            comp_df.groupby(["proposals_count", "interview_status"])
            .size()
            .reset_index(name="count")
        )
        ordered_props = [p for p in PROPOSALS_ORDER if p in prop_agg["proposals_count"].values]
        for p in prop_agg["proposals_count"].unique():
            if p not in ordered_props:
                ordered_props.append(p)

        fig_prop = px.bar(
            prop_agg,
            x="proposals_count",
            y="count",
            color="interview_status",
            barmode="stack",
            text="count",
            category_orders={"proposals_count": ordered_props},
            color_discrete_map={
                "Є інтерв'ю (>0)": "#38BDF8",
                "Без інтерв'ю (0)": "#475569",
            },
            title="Кількість заявок (Proposals) vs наявність інтерв'ю",
            labels={
                "proposals_count": "Кількість заявок (Proposals)",
                "count": "Вакансій",
                "interview_status": "Статус",
            },
        )
        fig_prop.update_traces(textfont=dict(color="#F8FAFC", size=12))
        totals_by_prop = prop_agg.groupby("proposals_count")["count"].sum()
        max_prop_y = float(totals_by_prop.max()) if not totals_by_prop.empty else 10.0
        fig_prop.update_yaxes(range=[0, max_prop_y * 1.24])
        _apply_plotly_layout(fig_prop, height=405, top_margin=82, show_legend=True)
        st.plotly_chart(fig_prop, width="stretch")

    with comp_right:
        _render_client_quality_chart(df_filtered)

    st.markdown("---")

    # Interactive Searchable Table
    st.markdown("#### Всі вакансії з пошуком по ключових словах")
    search_query = st.text_input(
        "Пошук по ключових словах",
        placeholder="Наприклад: React, OpenAI, Azure, United States, Новий (2026), CRM...",
        label_visibility="collapsed",
    )

    table_df = df_filtered.copy()
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            table_df["title"].str.lower().str.contains(q, regex=False)
            | table_df["summary"].str.lower().str.contains(q, regex=False)
            | table_df["skills"].str.lower().str.contains(q, regex=False)
            | table_df["domain"].str.lower().str.contains(q, regex=False)
            | table_df["client_country"].str.lower().str.contains(q, regex=False)
            | table_df["client_tenure"].str.lower().str.contains(q, regex=False)
            | table_df["freshness"].str.lower().str.contains(q, regex=False)
        )
        table_df = table_df[mask]

    st.caption(f"Знайдено записів у таблиці: {len(table_df)}")

    display_cols = [
        "title",
        "posted_when",
        "freshness",
        "domain",
        "budget_type",
        "rate_min",
        "rate_max",
        "experience_level",
        "duration",
        "workload",
        "client_country",
        "client_hire_rate",
        "member_since",
        "client_tenure",
        "proposals_count",
        "interviewing_count",
        "last_viewed",
        "skills",
    ]
    st.dataframe(
        table_df[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "title": st.column_config.TextColumn("Назва вакансії", width="large"),
            "posted_when": st.column_config.TextColumn("Опубліковано"),
            "freshness": st.column_config.TextColumn("Свіжість"),
            "domain": st.column_config.TextColumn("Домен"),
            "budget_type": st.column_config.TextColumn("Тип бюджету"),
            "rate_min": st.column_config.NumberColumn("Ставка від", format="$%.0f"),
            "rate_max": st.column_config.NumberColumn("Ставка до", format="$%.0f"),
            "experience_level": st.column_config.TextColumn("Рівень"),
            "duration": st.column_config.TextColumn("Тривалість"),
            "workload": st.column_config.TextColumn("Зайнятість"),
            "client_country": st.column_config.TextColumn("Країна"),
            "client_hire_rate": st.column_config.NumberColumn("Hire rate", format="%.0f%%"),
            "member_since": st.column_config.TextColumn("На Upwork з"),
            "client_tenure": st.column_config.TextColumn("Категорія клієнта"),
            "proposals_count": st.column_config.TextColumn("Заявки"),
            "interviewing_count": st.column_config.NumberColumn("Інтерв'ю", format="%d"),
            "last_viewed": st.column_config.TextColumn("Останній перегляд"),
            "skills": st.column_config.TextColumn("Технології / Скіли", width="medium"),
        },
    )

    if not table_df.empty:
        with st.expander("📄 Детальний перегляд опису вакансії", expanded=False):
            selected_title = st.selectbox(
                "Оберіть вакансію для перегляду очищеного опису",
                options=table_df["title"].tolist(),
            )
            row = table_df[table_df["title"] == selected_title].iloc[0]
            rate_desc = (
                f"${row['rate_min']:,.0f}–{row['rate_max']:,.0f}"
                if row["rate_min"] != row["rate_max"] and pd.notna(row["rate_min"])
                else (f"${row['rate_min']:,.0f}" if pd.notna(row["rate_min"]) else "За домовленістю")
            )
            st.markdown(
                f"**Опубліковано:** {row['posted_when']} ({row['freshness']}) · "
                f"**Домен:** {row['domain']} · **Бюджет:** {row['budget_type']} ({rate_desc}) · "
                f"**Рівень:** {row['experience_level']} · **Країна:** {row['client_country']} · "
                f"**Клієнт:** {row['client_tenure']} ({row['member_since']})"
            )
            if row["skills"]:
                st.markdown(f"**Виявлені скіли:** `{row['skills']}`")
            st.text_area("Очищений опис", value=row["summary"], height=220, disabled=True)


def render_ai_tab(df_full: pd.DataFrame) -> None:
    st.markdown("### 🤖 AI-аналітик ринку Upwork (Gemini 3.5 Flash-Lite)")
    st.caption(
        "Аналітик отримує точні агреговані метрики та структурований витяг по всій активній базі "
        f"({len(df_full)} вакансій), щоб відповідати з реальними цифрами без вигадок."
    )

    api_key = get_gemini_api_key()
    if not api_key:
        st.info(
            "**Ключ `GEMINI_API_KEY` ще не налаштований.** Дашборд трендів працює у повному обсязі, "
            "а для активації AI-аналітика додайте ключ одним із способів:\n\n"
            "1. **Локально:** створіть файл `.streamlit/secrets.toml` у корені проєкту та додайте рядок:\n"
            "   ```toml\n   GEMINI_API_KEY = \"ваш-api-ключ\"\n   ```\n"
            "2. **На Streamlit Community Cloud:** у налаштуваннях застосунку відкрийте **Settings → Secrets** "
            "і вставте `GEMINI_API_KEY = \"ваш-api-ключ\"`."
        )

    if "ai_history" not in st.session_state:
        st.session_state["ai_history"] = []

    st.markdown("**Швидкі запитання для менеджерів:**")
    pending_question: str | None = None

    row1 = st.columns(3)
    for idx, (col, q_text) in enumerate(zip(row1, QUICK_QUESTIONS[:3])):
        with col:
            if st.button(q_text, key=f"quick_{idx}", width="stretch"):
                pending_question = q_text

    row2 = st.columns([1.4, 1.4, 0.7])
    for idx, (col, q_text) in enumerate(zip(row2[:2], QUICK_QUESTIONS[3:]), start=3):
        with col:
            if st.button(q_text, key=f"quick_{idx}", width="stretch"):
                pending_question = q_text
    with row2[2]:
        if st.button("🗑️ Очистити чат", key="clear_ai_chat", width="stretch"):
            st.session_state["ai_history"] = []
            st.rerun()

    with st.form("ai_question_form", clear_on_submit=True):
        f_col1, f_col2 = st.columns([5, 1])
        with f_col1:
            custom_q = st.text_input(
                "Власне запитання до бази вакансій",
                placeholder="Поставте будь-яке запитання по базі (напр., які ставки на AI-проєкти в США?)...",
                label_visibility="collapsed",
            )
        with f_col2:
            submitted = st.form_submit_button("Запитати AI", type="primary", width="stretch")

    if submitted and custom_q.strip():
        pending_question = custom_q.strip()

    if pending_question:
        if not api_key:
            st.warning(
                "Неможливо виконати AI-запит: відсутній `GEMINI_API_KEY` у `.streamlit/secrets.toml` або змінних середовища."
            )
        else:
            context_text = build_analytics_context(df_full)
            with st.spinner("Аналізую базу вакансій за допомогою Gemini..."):
                try:
                    answer, used_model = ask_gemini_analyst(
                        pending_question, context_text, api_key
                    )
                    st.session_state["ai_history"].append(
                        {
                            "question": pending_question,
                            "answer": answer,
                            "model": used_model,
                        }
                    )
                except Exception as exc:
                    st.error(f"Помилка звернення до Gemini API: {exc}")

    if st.session_state["ai_history"]:
        st.markdown("---")
        for item in reversed(st.session_state["ai_history"]):
            with st.chat_message("user"):
                st.markdown(item["question"])
            with st.chat_message("assistant"):
                st.markdown(item["answer"])
                if item.get("model"):
                    st.caption(f"Модель: {item['model']}")
    elif api_key:
        st.caption("Оберіть одне зі швидких запитань вище або введіть власний запит.")


def main() -> None:
    st.set_page_config(
        page_title="Upwork Market Analytics",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    st.sidebar.header("⚙️ Керування базою та фільтри")
    uploaded_file = st.sidebar.file_uploader("Оновити базу (.docx)", type=["docx"])
    upload_mode = st.sidebar.radio(
        "Режим оновлення:",
        options=[
            "Тільки нові дані (замінити базу)",
            "Об'єднати з поточною базою",
        ],
        index=0,
        key="upload_mode",
    )

    mtime = DEFAULT_DOCX_PATH.stat().st_mtime if DEFAULT_DOCX_PATH.exists() else 0.0
    df_base = load_default_data(str(DEFAULT_DOCX_PATH), mtime)

    if uploaded_file is not None:
        df_uploaded = load_data_from_bytes(uploaded_file.getvalue())
        if upload_mode == "Тільки нові дані (замінити базу)":
            df_full = df_uploaded
            st.sidebar.success(
                f"Базу замінено файлом `{uploaded_file.name}` ({len(df_full)} вакансій)"
            )
            source_label = f"Оновлена база (заміна): {uploaded_file.name}"
        else:
            df_full = (
                pd.concat([df_base, df_uploaded], ignore_index=True)
                .drop_duplicates(subset=["title", "client_country", "posted_when"], keep="last")
                .reset_index(drop=True)
            )
            st.sidebar.success(
                f"Об'єднано `{uploaded_file.name}` з поточною базою (усього {len(df_full)} вакансій)"
            )
            source_label = f"Об'єднана база: {DEFAULT_DOCX_PATH.name} + {uploaded_file.name}"
    else:
        df_full = df_base
        source_label = (
            f"Локальна база: {DEFAULT_DOCX_PATH.name}"
            if DEFAULT_DOCX_PATH.exists()
            else f"CSV-база: {DEFAULT_CSV_PATH.name}"
        )

    if df_full.empty:
        st.title("📊 Аналітика ринку Upwork")
        st.warning("База вакансій порожня. Завантажте `.docx` файл у бічній панелі.")
        return

    csv_export = df_full[CSV_COLUMNS].to_csv(index=False).encode("utf-8-sig")
    st.sidebar.download_button(
        label="⬇️ Завантажити jobs_clean.csv",
        data=csv_export,
        file_name="jobs_clean.csv",
        mime="text/csv",
        width="stretch",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Фільтри дашборду")

    freshness_options = [fr for fr in FRESHNESS_ORDER if fr in df_full["freshness"].values]
    for extra in sorted(df_full["freshness"].unique()):
        if extra and extra not in freshness_options:
            freshness_options.append(extra)
    selected_freshness = st.sidebar.multiselect(
        "Свіжість / Період публікації",
        options=freshness_options,
        placeholder="Усі періоди",
    )

    domain_options = sorted(val for val in df_full["domain"].unique() if val)
    selected_domains = st.sidebar.multiselect(
        "Домен", options=domain_options, placeholder="Усі домени"
    )

    budget_options = sorted(b for b in df_full["budget_type"].unique() if b)
    selected_budgets = st.sidebar.multiselect(
        "Тип бюджету", options=budget_options, placeholder="Hourly та Fixed"
    )

    exp_options = [lvl for lvl in EXPERIENCE_ORDER if lvl in df_full["experience_level"].values]
    for extra in sorted(df_full["experience_level"].unique()):
        if extra and extra not in exp_options:
            exp_options.append(extra)
    selected_exp = st.sidebar.multiselect(
        "Рівень складності", options=exp_options, placeholder="Усі рівні"
    )

    country_options = sorted(c for c in df_full["client_country"].unique() if c)
    selected_countries = st.sidebar.multiselect(
        "Країна клієнта", options=country_options, placeholder="Усі країни"
    )

    df_filtered = df_full.copy()
    if selected_freshness:
        df_filtered = df_filtered[df_filtered["freshness"].isin(selected_freshness)]
    if selected_domains:
        df_filtered = df_filtered[df_filtered["domain"].isin(selected_domains)]
    if selected_budgets:
        df_filtered = df_filtered[df_filtered["budget_type"].isin(selected_budgets)]
    if selected_exp:
        df_filtered = df_filtered[df_filtered["experience_level"].isin(selected_exp)]
    if selected_countries:
        df_filtered = df_filtered[df_filtered["client_country"].isin(selected_countries)]

    st.sidebar.caption(f"Показано **{len(df_filtered)}** із **{len(df_full)}** вакансій")

    head_left, head_right = st.columns([5.2, 1.3], vertical_alignment="center")
    with head_left:
        st.title("📊 Аналітика трендів ринку Upwork")
        st.markdown(
            f"<div class='app-subtitle'>{source_label} · Усього проаналізовано: <b>{len(df_full)}</b> публічних вакансій</div>",
            unsafe_allow_html=True,
        )
    with head_right:
        with st.popover("📖 Інструкція", width="stretch"):
            st.markdown(
                """
                **Як працювати з дашбордом:**

                1. **Фільтруйте ринок зліва:** обирайте свіжість публікацій (`Сьогодні / Вчора`, `2–3 дні тому`), домен, тип бюджету (`Hourly` / `Fixed`), рівень складності та країну клієнта.
                2. **Читайте ставки та портрет клієнтів:** KPI-картки й графік `Intermediate vs Expert` показують медіанні погодинні вилки, а «Портрет клієнтів з інтерв'ю» відображає частку вакансій із реальними співбесідами залежно від `Hire Rate`, давності акаунта та країни.
                3. **Користуйтеся AI-аналітиком:** у другій вкладці натискайте готові кнопки швидких запитань або ставте власне запитання — Gemini спирається на точні цифри завантаженої бази.
                4. **Оновлюйте базу через `.docx`:** завантажте новий файл у бічній панелі. За замовчуванням увімкнено режим **«Тільки нові дані (замінити базу)»**, щоб свіжа аналітика не змішувалася зі старими вивантаженнями; за потреби можна перемкнутися на об'єднання баз.
                """
            )

    tab1, tab2 = st.tabs(["📊 Дашборд трендів", "🤖 AI-аналітик (Запитати базу)"])
    with tab1:
        render_dashboard_tab(df_filtered, len(df_full))
    with tab2:
        render_ai_tab(df_full)


if __name__ == "__main__":
    main()
