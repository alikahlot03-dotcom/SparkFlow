import json
import os

JOBS_FILE = "data/jobs.json"


def load_jobs():
    if not os.path.exists(JOBS_FILE):
        return []

    with open(JOBS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_job(job):
    jobs = load_jobs()
    jobs.append(job)

    os.makedirs("data", exist_ok=True)

    with open(JOBS_FILE, "w", encoding="utf-8") as file:
        json.dump(jobs, file, indent=4)
