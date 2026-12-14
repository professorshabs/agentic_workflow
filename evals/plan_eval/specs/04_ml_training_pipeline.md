---
id: 04_ml_training_pipeline
title: Reproducible Credit-Risk ML Training & Evaluation Pipeline
kind: ml-pipeline
---
Build a scheduled batch ML training and evaluation pipeline for a consumer credit-risk default model using Python, scikit-learn/LightGBM, and MLflow. Training and evaluation splits must be strictly temporal (out-of-time validation and test windows) with zero target or future-feature leakage; every feature computation must be point-in-time as of the application timestamp and share identical transformation code with online scoring to prevent training-serving skew. Each training run must log deterministic data snapshot hashes, hyperparameters, calibration curves, fairness disparity metrics across protected-proxy cohorts, and a champion-vs-challenger comparison against the currently deployed model. Promotion to staging requires passing automated data-drift checks, AUC/KS floors, and latency benchmarks on synthetic fixtures before a human risk-committee sign-off promotes to production. All code, schemas, and evaluation thresholds are versioned in git and verified in CI without cloud credentials.
