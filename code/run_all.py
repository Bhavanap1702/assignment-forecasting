import os

print("Running Generator...")
os.system("python generator.py")

print("Running Regime Validation...")
os.system("python regime_classification.py")

print("Running Baselines...")
os.system("python baselines.py")

print("Running Backtesting...")
os.system("python backtest.py")

print("Running Model...")
os.system("python train.py")

print("Running Evaluation...")
os.system("python evaluate.py")

print("Pipeline Completed")