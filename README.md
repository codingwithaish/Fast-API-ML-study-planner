# ML Study Planner (FastAPI + ML)

A web app that:
- Collects student inputs: subjects, exam dates, difficulty, previous marks, available hours/day, target score
- Predicts subject priority using an ML model
- Identifies weak areas
- Generates a day-wise study schedule (`Day 1`, `Day 2`, ...)
- Shows a checklist for today's tasks with progress tracking

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000`.

## Deploy free (Render)

1. Push this folder to GitHub.
2. Create a new **Web Service** on [Render](https://render.com).
3. Settings:
   - Runtime: `Python`
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Deploy and use the generated public URL in your resume.

Note: Free tiers may sleep when idle; first open can take a short wake-up delay.

## Go Live Now (Quick)

```bash
git init
git add .
git commit -m "Deploy-ready FastAPI ML study planner"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

Then on Render:
1. New `Blueprint` (or `Web Service`) from your GitHub repo.
2. Render reads `render.yaml` automatically.
3. Click `Deploy`.
4. Open the generated URL and add it to your resume.
