#!/usr/bin/env bash
# =====================================================================
# scripts/run_benchmark.sh: Benchmarking Execution Wrapper
# =====================================================================
# This script wraps the 'inference-perf' CLI call, pointing it to 
# our custom datasets, configuration files, and server destinations.

set -euo pipefail

echo "=========================================="
echo "Starting inference-perf LLM Benchmark Runner"
echo "=========================================="


# 2. Launch the benchmark suite
# We run inference-perf specifying our dataset, configuration, and endpoint server.
# Customize options based on requirements in 'benchmarks/config.yaml'.
echo "Executing load test suite..."
echo "Command: inference-perf --config benchmarks/config.yaml"
inference-perf --config "benchmarks/config.yaml" 

echo "=========================================="
echo "Benchmark job complete (simulated)!"
echo "Check the benchmarks/results directory for CSVs, logs, and plots."
echo "=========================================="
