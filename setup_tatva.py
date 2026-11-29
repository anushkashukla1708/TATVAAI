"""
One-stop launcher for Tatva.  Run:   python setup_tatva.py     (or double-click run_tatva.bat)

Every step is skipped if it is already done, so the 2nd run starts the app in seconds:
  1. installs missing Python packages
  2. downloads REAL product data   (only if data/nutrition_dataset.csv is missing or is sample data)
  3. trains the model              (only if models/food_classifier.pkl is missing or older than the data)
  4. starts the Streamlit app

Options:   --retrain   force step 3        --redownload   force step 2
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

CSV = ROOT / "data" / "nutrition_dataset.csv"
MODEL = ROOT / "models" / "food_classifier.pkl"
MIN_ROWS = 1000

# import name -> pip name
PACKAGES = {
    "streamlit": "streamlit",
    "pandas": "pandas",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
    "requests": "requests",
    "PIL": "pillow",
    "cv2": "opencv-python-headless",
    "easyocr": "easyocr",
    "ollama": "ollama>=0.5",
    "pydantic": "pydantic>=2",
}


def step(n, text):
    print(f"\n[{n}/4] {text}")
    print("-" * 60)


def install_packages():
    missing = [pip for mod, pip in PACKAGES.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        print("All packages already installed.")
        return
    print("Installing:", ", ".join(missing))
    print("(easyocr also installs PyTorch, which is large: this can take 5-10 minutes the first time.)")
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


def csv_status():
    """Return 'missing', 'sample', 'small' or 'ok'."""
    if not CSV.exists():
        return "missing"
    try:
        with open(CSV, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            rows = sum(1 for _ in f)
    except OSError:
        return "missing"
    if "category" in header:          # the made-up sample file has this extra column
        return "sample"
    required = {"energy-kcal_100g", "proteins_100g", "carbohydrates_100g", "sugars_100g",
                "fat_100g", "saturated-fat_100g", "fiber_100g", "sodium_100g", "nutriscore_grade"}
    if not required.issubset(header) or rows < MIN_ROWS:
        return "small"
    return "ok"


def get_data(force):
    status = csv_status()
    if status == "ok" and not force:
        print("Real dataset already present: skipping download.")
        return True

    reason = {"missing": "no dataset found", "sample": "the current CSV is made-up sample data",
              "small": "the current CSV is too small", "ok": "forced"}[status]
    print(f"Downloading real data ({reason}). This takes about 5 minutes, once only.")
    import download_data
    return download_data.download_dataset()


def train(force):
    fresh = MODEL.exists() and CSV.exists() and MODEL.stat().st_mtime >= CSV.stat().st_mtime
    if fresh and not force:
        print("Model is up to date: skipping training.")
        return True
    print("Training the model (about 1 minute) ...")
    import train_model
    train_model.main()
    return MODEL.exists()


def ensure_streamlit_credentials():
    """Streamlit asks for an email on first launch; an interrupted prompt prints 'Aborted!'. Skip it."""
    cred = Path.home() / ".streamlit" / "credentials.toml"
    if not cred.exists():
        cred.parent.mkdir(exist_ok=True)
        cred.write_text('[general]\nemail = ""\n', encoding="utf-8")


def main():
    force_train = "--retrain" in sys.argv
    force_data = "--redownload" in sys.argv

    print("=" * 60)
    print("  TATVA setup")
    print("=" * 60)

    step(1, "Checking packages")
    install_packages()

    step(2, "Checking dataset")
    if not get_data(force_data):
        if csv_status() in ("missing",):
            print("\nCould not get any data, so the ML model cannot be trained.")
            print("The app will still run using the rule-based scores only.")
    step(3, "Checking ML model")
    if CSV.exists() and csv_status() != "missing":
        try:
            train(force_train)
        except Exception as e:
            print(f"Training failed: {e}")
            print("The app will still run using the rule-based scores only.")
    else:
        print("No dataset, skipping training.")

    print("\nChecking the Qwen AI engine (Ollama)")
    print("-" * 60)
    try:
        import llm_agent
        s = llm_agent.status()
        print(s["message"])
        if not s["available"]:
            print("The app will still run, without the AI explanation and chat.")
            print("To switch it on: install Ollama from https://ollama.com/download, then run:")
            print(f"    ollama pull {llm_agent.MODEL}")
    except Exception as e:
        print(f"Could not check Ollama: {e}")

    step(4, "Starting Tatva")
    ensure_streamlit_credentials()
    print("Opening http://localhost:8501  (press Ctrl+C here to stop)\n")
    try:
        subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py"])
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()