"""Run the whole pipeline with one command:  python -m src.run_pipeline"""
from src import train_churn, train_uplift

if __name__ == "__main__":
    print("=== Phase 1: churn ===")
    train_churn.main()
    print("\n=== Phase 2: uplift ===")
    train_uplift.main()
    print("\nDone. Launch the app with:  streamlit run app/Home.py")
