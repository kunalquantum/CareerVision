@echo off
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Starting CareerVision API on http://localhost:8000
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
