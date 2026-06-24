# Run SentiVerse AI

1. Install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

2. Process datasets:

```powershell
.\.venv\Scripts\python scripts\process_datasets.py
```

3. Train baselines and generate visuals:

```powershell
.\.venv\Scripts\python scripts\train_baselines.py
.\.venv\Scripts\python scripts\generate_visuals.py
```

4. Start backend:

```powershell
.\.venv\Scripts\python -m uvicorn app.backend.api:app --reload --host 127.0.0.1 --port 8000
```

5. Start desktop app:

```powershell
cd app\electron
npm install
npm start
```
