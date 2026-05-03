"""
start.py — Launch EmoTune
Run in TWO separate terminals:

  Terminal 1 (API):      python -m uvicorn api:app --reload --port 8000
  Terminal 2 (Frontend): cd frontend && npm run dev

Or just run this script (launches both in-process):
  python start.py
"""
import subprocess, os, threading, webbrowser, time, sys

ROOT = os.path.dirname(os.path.abspath(__file__))

print("=" * 60)
print("  EmoTune — Starting up")
print("  API  →  http://localhost:8000")
print("  App  →  http://localhost:5173")
print("=" * 60)

# Launch API in same process space (avoids DLL issues on Windows)
def run_api():
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)

api_thread = threading.Thread(target=run_api, daemon=True)
api_thread.start()

time.sleep(4)
webbrowser.open("http://localhost:5174")

# Launch React dev server
frontend_dir = os.path.join(ROOT, "frontend")
subprocess.run("npm run dev", shell=True, cwd=frontend_dir)
