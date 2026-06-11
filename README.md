# Intermittent Retail Demand Forecasting Under Promotions and Stockouts

## Project Overview

This project was developed for the Nomiso AI/ML Engineering Internship Selection Assignment.

The objective is to:

* Generate a realistic synthetic retail demand dataset.
* Simulate promotions, stockouts, lifecycle effects, and price elasticity.
* Forecast demand using both baseline and machine learning models.
* Evaluate forecasts against hidden ground truth demand.

## Project Structure

code/
data/
ground_truth/
plots/
results/

## Installation

pip install -r requirements.txt

## Run Entire Pipeline

python code/run_all.py

## Models

Baselines:

* Naive
* Moving Average (8 Week)
* Seasonal Naive
* Croston
* SBA

Machine Learning:

* LightGBM Global Model
* P50 Quantile Forecast
* P90 Quantile Forecast

## Evaluation Metrics

* RMSSE
* MASE
* Bias
* Pinball Loss

## Reproducibility

Random seed is stored in config.yaml.

Entire dataset can be regenerated from scratch.
