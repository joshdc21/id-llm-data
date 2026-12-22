import json, os, subprocess, sys, threading
from pathlib import Path
from fastapi import FastAPI, HTTPException

FOLDER = Path(__file__).parent
app = FastAPI()
lock = threading.Lock()

@app.get("/news")
def latest():
    file = FOLDER / "articles.jsonl"
    if not file.exists():
        raise HTTPException(404, "No articles yet")
    lines = file.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]

@app.post("/scrape")
def scrape():
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "Scraper is already running")
    try:
        result = subprocess.run(
            [sys.executable, "news_scraper.py"],
            cwd=FOLDER,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        if result.returncode != 0:
            raise HTTPException(500, "Scraper failed, check the window")
        return latest()
    finally:
        lock.release()