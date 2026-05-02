@echo off
echo Installing backend dependencies...
cd backend
python -m pip install -r requirements.txt

echo Starting backend server on port 8000...
start cmd /k "python main.py"

echo Starting frontend server on port 8080...
cd ../frontend
start cmd /k "python -m http.server 8080"

echo Opening frontend in browser...
ping 127.0.0.1 -n 3 > nul
start http://localhost:8080
