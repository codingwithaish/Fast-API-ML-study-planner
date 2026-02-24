from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


@dataclass
class SubjectInput:
    name: str
    exam_date: date
    difficulty: int
    previous_marks: float


@st.cache_resource
def build_priority_model() -> RandomForestRegressor:
    """Train a simple synthetic model for subject-priority estimation."""
    rng = np.random.default_rng(42)
    rows = 1200

    difficulty = rng.integers(1, 6, rows)
    previous_marks = rng.uniform(30, 95, rows)
    days_to_exam = rng.integers(1, 90, rows)
    target_gap = rng.uniform(-10, 45, rows)

    # Synthetic target: higher priority for hard subjects, low marks, close exams,
    # and bigger target gaps.
    priority = (
        0.35 * (difficulty / 5)
        + 0.30 * (1 - previous_marks / 100)
        + 0.25 * (1 - days_to_exam / 90)
        + 0.10 * np.clip(target_gap / 50, 0, 1)
        + rng.normal(0, 0.03, rows)
    )
    priority = np.clip(priority, 0.05, 1.0)

    X = np.column_stack([difficulty, previous_marks, days_to_exam, target_gap])
    model = RandomForestRegressor(
        n_estimators=240,
        random_state=42,
        min_samples_leaf=3,
    )
    model.fit(X, priority)
    return model


def predict_priorities(
    subjects: List[SubjectInput],
    target_score: float,
    model: RandomForestRegressor,
) -> pd.DataFrame:
    today = date.today()
    records = []

    for s in subjects:
        days_left = max((s.exam_date - today).days, 1)
        target_gap = target_score - s.previous_marks
        records.append(
            {
                "Subject": s.name,
                "Difficulty": s.difficulty,
                "Previous Marks": s.previous_marks,
                "Days To Exam": days_left,
                "Target Gap": target_gap,
            }
        )

    frame = pd.DataFrame(records)
    features = frame[["Difficulty", "Previous Marks", "Days To Exam", "Target Gap"]]
    frame["Priority Score"] = model.predict(features)
    frame["Priority Score"] = frame["Priority Score"].clip(0.01, 1.0)
    # Convert raw model output into a simple 1-5 priority level for readability.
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
            output.append(
                {
                    "Date": current_day.isoformat(),
                    "Subject": row["Subject"],
                    "Study Hours": row["Allocated Hours"],
                    "Focus": (
                        "Revision + past papers"
                        if row["Days To Exam"] - day_idx <= 7
                        else "Concept building + problem solving"
                    ),
                }
            )

    return pd.DataFrame(output)


def render_today_checklist(schedule: pd.DataFrame) -> None:
    today_str = date.today().isoformat()
    today_plan = schedule[schedule["Date"] == today_str].reset_index(drop=True)

    st.subheader("✅ Today's Completion Checklist")
    if today_plan.empty:
        st.info("No tasks scheduled for today.")
        return

    completed_hours = 0.0
    total_hours = float(today_plan["Study Hours"].sum())

    for idx, row in today_plan.iterrows():
        task_key = f"task_done_{today_str}_{idx}_{row['Subject']}"
        label = f"{row['Subject']} ({row['Study Hours']}h) - {row['Focus']}"
        done = st.checkbox(label, key=task_key)
        if done:
            completed_hours += float(row["Study Hours"])

    progress = 0.0 if total_hours == 0 else completed_hours / total_hours
    st.progress(progress)
    st.write(
        f"Completed **{completed_hours:.2f}h / {total_hours:.2f}h** "
        f"({progress * 100:.1f}%) for {today_str}."
    )


def format_schedule_by_day(schedule: pd.DataFrame) -> pd.DataFrame:
    grouped_rows = []
    unique_dates = sorted(schedule["Date"].unique())

    for idx, day in enumerate(unique_dates, start=1):
        day_plan = schedule[schedule["Date"] == day]
        subject_lines = [
            f"{row['Subject']} ({row['Study Hours']}h, {row['Focus']})"
            for _, row in day_plan.iterrows()
        ]
        grouped_rows.append(
            {
                "Day": f"Day {idx}",
                "Date": day,
                "Subjects For The Day": " | ".join(subject_lines),
                "Total Hours": round(float(day_plan["Study Hours"].sum()), 2),
            }
        )

    return pd.DataFrame(grouped_rows)


def main() -> None:
    st.set_page_config(page_title="ML Study Planner", page_icon="📘", layout="wide")
    st.title("📘 ML-Powered Study Planner")
    st.caption(
        "Predict subject priority, identify weak areas, and generate a day-wise plan."
    )

    model = build_priority_model()

    st.subheader("Student Inputs")
    subject_count = st.number_input("Number of subjects", min_value=1, max_value=12, value=4)

    subjects: List[SubjectInput] = []
    left, right = st.columns(2)
    target_score = right.slider("🎯 Target score", min_value=40, max_value=100, value=85)
    available_hours = right.slider(
        "⏱️ Available study hours per day",
        min_value=1.0,
        max_value=12.0,
        value=4.0,
        step=0.5,
    )
    plan_days = right.slider("Plan for next N days", min_value=2, max_value=60, value=21)

    with left:
        for i in range(int(subject_count)):
            st.markdown(f"**Subject {i + 1}**")
            name = st.text_input(f"Subject name {i + 1}", value=f"Subject {i + 1}")
            exam_date = st.date_input(
                f"Exam date {i + 1}",
                value=date.today() + timedelta(days=14 + i * 7),
                min_value=date.today(),
            )
            c1, c2 = st.columns(2)
            difficulty = c1.slider(
                f"Difficulty (1-5) {i + 1}",
                min_value=1,
                max_value=5,
                value=3,
            )
            marks = c2.slider(
                f"Previous marks {i + 1}",
                min_value=0,
                max_value=100,
                value=60,
            )
            subjects.append(
                SubjectInput(
                    name=name.strip() or f"Subject {i + 1}",
                    exam_date=exam_date,
                    difficulty=difficulty,
                    previous_marks=float(marks),
                )
            )

    if st.button("Generate ML Study Plan", type="primary"):
        priority_frame = predict_priorities(subjects, float(target_score), model)
        weak_areas = identify_weak_areas(priority_frame)
        schedule = generate_daily_schedule(priority_frame, available_hours, plan_days)
        st.session_state["priority_frame"] = priority_frame
        st.session_state["weak_areas"] = weak_areas
        st.session_state["schedule"] = schedule

    if "schedule" in st.session_state:
        priority_frame = st.session_state["priority_frame"]
        weak_areas = st.session_state["weak_areas"]
        schedule = st.session_state["schedule"]

        st.subheader("📊 Predicted Subject Priorities")
        st.dataframe(
            priority_frame[
                [
                    "Subject",
                    "Priority Rank",
                    "Priority Level (1-5)",
                    "Days To Exam",
                ]
            ],
            use_container_width=True,
        )

        st.subheader("📉 Weak Areas")
        st.dataframe(weak_areas, use_container_width=True)

        st.subheader("📅 Daily Study Schedule")
        if schedule.empty:
            st.info("No active exam windows found for the selected planning range.")
        else:
            grouped_schedule = format_schedule_by_day(schedule)
            st.dataframe(grouped_schedule, use_container_width=True)

            csv = schedule.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download schedule as CSV",
                data=csv,
                file_name="daily_study_schedule.csv",
                mime="text/csv",
            )
            render_today_checklist(schedule)


if __name__ == "__main__":
    main()
