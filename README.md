Thailand Dengue Forecasting - How to Run

1. Download the project

Open PowerShell and run:

git clone https://github.com/kherjing/Thailand-Dengue-FYP.git
cd Thailand-Dengue-FYP

If the project is already downloaded, open its folder in VS Code.

2. Create a Python environment

python -m venv .venv

3. Install the requirements

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn

4. Run FastAPI

Open Terminal 1 and run:

.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload

API URL: http://127.0.0.1:8000/docs
Keep Terminal 1 open.

5. Run Streamlit

Open Terminal 2 in the project folder and run:

.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py

Dashboard URL: http://localhost:8501
Keep Terminal 2 open.

6. Stop the application

Press Ctrl + C in both terminals.

Notes:
- An internet connection may be required to retrieve updated data from GitHub.
- You do not need to retrain the model just to open the dashboard.
- The weekly data collection and forecasting jobs are configured in GitHub Actions.
