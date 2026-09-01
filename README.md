# LEAP2: Machine Learning–Guided Cut Selection for ASIC Technology Mapping

LEAP2 is an upgraded machine learning-guided framework integrated directly into the **Berkeley ABC** logic synthesis system. It accelerates the ASIC technology mapping process by replacing exhaustive heuristic cut evaluation with a fast, in-memory neural network pipeline.

This project was developed by Md Samar Warsi, Mayukh Kundu, Lakshay Bansal, and Raghav Goyal.

## 🚀 Key Features

- **Direct C++ Integration:** Bypasses traditional CSV I/O bottlenecks by integrating PyTorch models directly into the ABC `C/C++` codebase using **LibTorch** and **TorchScript**.
- **Neural Cut Filtering:** Utilizes a dual-stage neural pipeline to proactively prune non-implementable and low-quality cuts early in the flow.
- **Structural & Functional Encoders:**
  - **Functional Encoder:** Maps discrete 32-bit truth tables into a continuous latent space using contrastive learning.
  - **Classifier Head:** Filters out unmappable cuts using a lightweight MLP.
  - **QoR Predictor:** Merges functional embeddings with structural graph data (using Multi-Head Attention Pooling) to predict the Area-Delay Quality of Results (QoR).
- **Massive Search Space Reduction:** Successfully discards over **52%** of candidate cuts across standard benchmarks while maintaining a highly competitive Area-Delay profile.

## 🧠 Model Architecture

The predictive pipeline is composed of three primary components:

1. **Functional Encoder:** A Multi-Layer Perceptron (MLP) that generates dense embeddings from candidate cut truth tables.
2. **Classifier Head:** A binary classifier that filters out physically unmappable cuts.
3. **QoR Predictor (with Structural Attention):** A regression model that evaluates both the functional embedding and the surrounding circuit context (graph topology) to estimate mapping quality costs.

## 🛠 Integration & Usage

The core ABC interface was modified to support on-the-fly ML inference during the mapping phase. The standard `map` command includes new runtime flags:

- `-m`: Toggles the ML-guided mapping mode.
- `-k <num>`: Configures the maximum number of cuts to retain per node after ML pruning.
- `-t <float>`: Sets the strict probability threshold for the implementability classifier.

During execution, the C++ backend batches candidate cuts into parallel arrays, constructs LibTorch tensors, and evaluates them sequentially against the exported `TorchScript` static graphs.

## 📊 Results

Evaluated against standard benchmarks (EPFL, ISCAS) using the `NangateOpenCellLibrary_typical.lib` standard cell library, LEAP2 demonstrated:
- An average reduction of **52%** in evaluated cuts.
- A **1%** geometric mean improvement in mapped area footprint.
- Highly competitive delay maintenance, proving the viability of in-memory ML inference for complex EDA optimization tasks.

## 📄 Full Report

For a deep dive into the methodology, data generation pipeline, and comprehensive benchmarking results, please refer to the attached `Report.pdf`.
