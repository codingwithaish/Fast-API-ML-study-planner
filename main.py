from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sklearn.ensemble import RandomForestRegressor


@dataclass
class SubjectInput:
    name: str
    exam_date: date
    difficulty: int
    previous_marks: float


def build_priority_model() -> RandomForestRegressor:
    rng = np.random.default_rng(42)
    rows = 1200

    difficulty = rng.integers(1, 6, rows)
    previous_marks = rng.uniform(30, 95, rows)
    days_to_exam = rng.integers(1, 90, rows)
    target_gap = rng.uniform(-10, 45, rows)

    priority = (
        0.35 * (difficulty / 5)
        + 0.30 * (1 - previous_marks / 100)
        + 0.25 * (1 - days_to_exam / 90)
        + 0.10 * np.clip(target_gap / 50, 0, 1)
        + rng.normal(0, 0.03, rows)
    )
    priority = np.clip(priority, 0.05, 1.0)

    x_data = np.column_stack([difficulty, previous_marks, days_to_exam, target_gap])
    model = RandomForestRegressor(
        n_estimators=80,
        random_state=42,
        min_samples_leaf=3,
    )
    model.fit(x_data, priority)
    return model


def predict_priorities(
    subjects: List[SubjectInput],
    target_score: float,
    model: RandomForestRegressor,
) -> pd.DataFrame:
    today = date.today()
    records = []

    for subject in subjects:
        days_left = max((subject.exam_date - today).days, 1)
        target_gap = target_score - subject.previous_marks
        records.append(
            {
                "Subject": subject.name,
                "Difficulty": subject.difficulty,
                "Previous Marks": subject.previous_marks,
                "Days To Exam": days_left,
                "Target Gap": target_gap,
            }
        )

    frame = pd.DataFrame(records)
    features = frame[["Difficulty", "Previous Marks", "Days To Exam", "Target Gap"]]
    frame["Priority Score"] = model.predict(features).clip(0.01, 1.0)
    frame["Priority Level (1-5)"] = np.ceil(frame["Priority Score"] * 5).astype(int).clip(1, 5)
    frame = frame.sort_values("Priority Score", ascending=False).reset_index(drop=True)
    frame["Priority Rank"] = frame.index + 1
    return frame


def identify_weak_areas(priority_frame: pd.DataFrame) -> pd.DataFrame:
    return priority_frame[["Subject", "Difficulty", "Previous Marks"]].copy()


def generate_daily_schedule(
    priority_frame: pd.DataFrame,
    available_hours: float,
    plan_days: int,
) -> pd.DataFrame:
    today = date.today()
    output = []

    for day_idx in range(plan_days):
        current_day = today + timedelta(days=day_idx)
        active = priority_frame[priority_frame["Days To Exam"] - day_idx > 0].copy()
        if active.empty:
            break

        weights = active["Priority Score"] / active["Priority Score"].sum()
        active["Allocated Hours"] = (weights * available_hours).round(2)
        active = active[active["Allocated Hours"] > 0.25]
        active = active.sort_values("Allocated Hours", ascending=False)

        for _, row in active.iterrows():
            days_remaining = int(row["Days To Exam"] - day_idx)
            focus = (
                "Revision + past papers"
                if days_remaining <= 7
                else "Concept building + problem solving"
            )
            output.append(
                {
                    "Date": current_day.isoformat(),
                    "Subject": row["Subject"],
                    "Study Hours": float(row["Allocated Hours"]),
                    "Focus": focus,
                }
            )

    return pd.DataFrame(output)


def format_schedule_by_day(schedule: pd.DataFrame) -> List[dict]:
    rows: List[dict] = []
    unique_dates = sorted(schedule["Date"].unique())
    for idx, day in enumerate(unique_dates, start=1):
        day_plan = schedule[schedule["Date"] == day]
        subjects = [
            f"{row['Subject']} ({row['Study Hours']}h, {row['Focus']})"
            for _, row in day_plan.iterrows()
        ]
        rows.append(
            {
                "day_label": f"Day {idx}",
                "date": day,
                "subjects_for_day": " | ".join(subjects),
                "total_hours": round(float(day_plan["Study Hours"].sum()), 2),
            }
        )
    return rows


app = FastAPI(title="ML Study Planner")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
PRIORITY_MODEL: RandomForestRegressor | None = None


def get_priority_model() -> RandomForestRegressor:
    global PRIORITY_MODEL
    if PRIORITY_MODEL is None:
        PRIORITY_MODEL = build_priority_model()
    return PRIORITY_MODEL


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "today": date.today().isoformat(),
            "default_exams": [
                (date.today() + timedelta(days=14)).isoformat(),
                (date.today() + timedelta(days=21)).isoformat(),
                (date.today() + timedelta(days=28)).isoformat(),
            ],
        },
    )


@app.post("/plan", response_class=HTMLResponse)
async def create_plan(
    request: Request,
    target_score: float = Form(...),
    available_hours: float = Form(...),
    plan_days: int = Form(...),
    subject_count: int = Form(...),
) -> HTMLResponse:
    form = await request.form()
    subjects: List[SubjectInput] = []

    for idx in range(subject_count):
        name = str(form.get(f"subject_name_{idx}", f"Subject {idx + 1}")).strip()
        exam_date_raw = str(form.get(f"exam_date_{idx}", date.today().isoformat()))
        difficulty_raw = str(form.get(f"difficulty_{idx}", "3"))
        marks_raw = str(form.get(f"previous_marks_{idx}", "60"))

        try:
            exam_date = datetime.strptime(exam_date_raw, "%Y-%m-%d").date()
        except ValueError:
            exam_date = date.today() + timedelta(days=7)

        difficulty = int(float(difficulty_raw))
        difficulty = max(1, min(5, difficulty))
        previous_marks = max(0.0, min(100.0, float(marks_raw)))

        subjects.append(
            SubjectInput(
                name=name or f"Subject {idx + 1}",
                exam_date=max(exam_date, date.today()),
                difficulty=difficulty,
                previous_marks=previous_marks,
            )
        )

    priority_frame = predict_priorities(subjects, target_score, get_priority_model())
    weak_areas = identify_weak_areas(priority_frame)
    schedule = generate_daily_schedule(priority_frame, available_hours, max(2, plan_days))

    priority_rows = priority_frame[
        ["Subject", "Priority Rank", "Priority Level (1-5)", "Days To Exam"]
    ].to_dict(orient="records")
    weak_rows = weak_areas[["Subject", "Difficulty", "Previous Marks"]].to_dict(
        orient="records"
    )
    day_rows = format_schedule_by_day(schedule) if not schedule.empty else []

    today_str = date.today().isoformat()
    today_rows = (
        schedule[schedule["Date"] == today_str].to_dict(orient="records")
        if not schedule.empty
        else []
    )
    today_total_hours = round(sum(float(row["Study Hours"]) for row in today_rows), 2)

    return templates.TemplateResponse(
        request=request,
        name="results.html",
        context={
            "priority_rows": priority_rows,
            "weak_rows": weak_rows,
            "day_rows": day_rows,
            "today_rows": today_rows,
            "today_str": today_str,
            "today_total_hours": today_total_hours,
        },
    )
