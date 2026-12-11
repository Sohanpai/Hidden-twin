#!/bin/bash
# Double-click this file on a Mac to set up (first time) and start Hidden Twin.
cd "$(dirname "$0")" || exit 1
echo "== Hidden Twin =="

# 1. Python 3.10+
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is not installed. Install it from https://www.python.org/downloads/ and run this again."
  read -r -p "Press Enter to close."; exit 1
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "Python $(python3 --version) is too old; Hidden Twin needs 3.10 or newer."
  echo "Install a newer one from https://www.python.org/downloads/ (or: brew install python) and run this again."
  read -r -p "Press Enter to close."; exit 1
fi

# 2. OpenMP runtime for LightGBM (needed on macOS)
if command -v brew >/dev/null 2>&1; then
  brew list libomp >/dev/null 2>&1 || { echo "Installing libomp for LightGBM..."; brew install libomp; }
else
  echo "Note: Homebrew not found. If LightGBM fails to load, install Homebrew (brew.sh) then run: brew install libomp"
fi

# 3. Virtual environment and packages (first run only)
if [ ! -d .venv ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi
source .venv/bin/activate
if [ ! -f .venv/.installed ]; then
  echo "Installing packages (first run takes a few minutes)..."
  python -m pip install --upgrade pip -q
  python -m pip install -q pandas numpy scikit-learn lightgbm holidays joblib requests streamlit plotly pydeck faiss-cpu pytest \
    && touch .venv/.installed
fi

# 4. Make sure the trained model loads on this machine; rebuild it if not
if ! python -c "from src.ranker import HiddenTwin; HiddenTwin()" >/dev/null 2>&1; then
  echo "Rebuilding the model for this machine (about 15 seconds)..."
  python run_all.py --lite
fi

# 5. Start the app (opens in your browser; press Ctrl+C here to stop)
echo "Starting the app at http://localhost:8501 ..."
streamlit run app.py
