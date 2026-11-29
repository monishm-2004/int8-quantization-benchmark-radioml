# Edge Deployment Benchmark: INT8 Quantization of Modulation Classifiers (RadioML 2016.10A)

Measures what INT8 post-training quantization does to accuracy and CPU latency for two small modulation classifiers, using PyTorch → ONNX → ONNX Runtime on a laptop CPU.

## Models

| Model | Architecture | Parameters |
|---|---|---|
| 1D CNN | 4 × (Conv1d k=5, BatchNorm, ReLU), channels 64/64/128/128, max-pool, global mean, linear | ~145k |
| Small Transformer | Conv1d patch embedding (patch 8, 16 tokens), 4 pre-norm blocks, d=64, 4 heads, FFN 128, mean pool, linear | ~133k |

Input: one frame of shape `(2, 128)` (I/Q), per-frame power normalized. 11 modulation classes. Three training seeds per architecture.

## Setup

- **Data:** RadioML 2016.10A, stratified 60/20/20 split per (modulation, SNR) cell. Test set: 44,000 frames. Accuracy is reported for a high-SNR band (SNR ≥ 6 dB) and a mid-SNR band (−6 to 0 dB).
- **Export:** PyTorch → ONNX (opset 17), fixed batch size 1, constant folding. ONNX output matches PyTorch to ~1e-6.
- **Quantization:** ONNX Runtime static post-training quantization, INT8 per-channel weights, UINT8 activations, 512 random calibration frames from the training split. Two formats compared: QDQ and QOperator.
- **Latency:** ONNX Runtime CPU provider, batch 1, **1 thread**, 200 warmup runs, 2000 timed runs, median reported. Process pinned to the performance cores with `taskset -c 0-7`.
- **Hardware:** 13th Gen Intel Core i5-1340P laptop, Linux. ONNX Runtime version: `<fill in: uv pip show onnxruntime>`.

## Results (mean over 3 seeds)

| Model | Variant | Acc. high SNR (%) | Acc. mid SNR (%) | Latency (ms) | File size (KB) |
|---|---|---|---|---|---|
| CNN | FP32 | 87.45 | 67.27 | 0.179 | 571 |
| CNN | INT8 QDQ | 87.43 | 67.50 | **0.064** | 158 |
| CNN | INT8 QOperator | 87.43 | 67.50 | 0.064–0.088* | 150 |
| Transformer | FP32 | 87.63 | 64.34 | 0.218 | 558 |
| Transformer | INT8 QDQ | 87.58 | 64.35 | 0.279 | 275 |
| Transformer | INT8 QOperator | 87.61 | 64.37 | 0.269 | 222 |
| Transformer | INT8 MatMul-only, dynamic | 87.66 | 64.39 | **0.186** | – |
| Transformer | INT8 MatMul-only, static | 87.61 | 64.42 | 0.297** | – |

\*CNN QOperator latency varied across seeds (0.064, 0.067, 0.088 ms); the QDQ result was stable at 0.064 ms. Per-seed numbers are in `results.csv`.

**Summary**

- **CNN:** INT8 gives a 2.8× latency reduction and 3.6× smaller file. Per-seed accuracy changes range from −0.27 to +0.40 points, within seed-to-seed spread and test-set noise (about ±0.3–0.5 points).
- **Transformer:** quantizing all supported ops to INT8 is **slower** than FP32 (1.23–1.28×) in ONNX Runtime on this CPU, with accuracy unchanged. Quantizing only the matrix multiplies with **dynamic** quantization is 1.14–1.21× *faster* than FP32 (0.186 vs 0.218 ms) with accuracy within noise (+0.03 / +0.05 points). The static MatMul-only variant is not faster (0.261–0.355 ms across seeds).

\*\*Static MatMul-only latency varied across seeds (0.355, 0.261, 0.274 ms); the seed-0 value looks like an outlier but was not re-run. File sizes for the MatMul-only variants were not recorded.
- Switching the FP32 Transformer from a dynamic-batch export to a fixed-batch export removed shape-computation nodes and lowered its latency from 0.252 ms to 0.218 ms (~14%).

## Why the Transformer gets slower

Graph node counts (seed 0):

| Graph | Nodes |
|---|---|
| Transformer FP32 | 210 |
| Transformer INT8 QDQ | 567 (+357 quantize/dequantize) |
| Transformer INT8 QOperator | 258 (+48) |
| CNN FP32 → INT8 QDQ | 13 → 39 |

QOperator adds about 7× fewer nodes than QDQ but is only ~4% faster, so the count of quantize/dequantize nodes alone does not explain the slowdown.

ONNX Runtime per-op profile (seed 0, share of kernel time; the profiler inflates absolute times ~4–5×, so only shares are comparable):

| | FP32 | INT8 QDQ | INT8 QOperator |
|---|---|---|---|
| Matrix multiply | Gemm 22.5% | QLinearMatMul 20.0% | QLinearMatMul 21.8% |
| Elementwise Add/Mul | Add 5.6% | QLinearAdd + QLinearMul 27.2% | QLinearAdd + QLinearMul 29.3% |
| Quantize + Dequantize | – | 20.5% | 13.2% |
| Reshape/Transpose/Squeeze/Split | 44.8% | – | – |

My reading (consistent with the node counts, not separately proven): in FP32, ONNX Runtime fuses linear-layer bias adds into the matrix multiply (17 `Gemm` nodes) and the GELU pieces into one `Gelu` node. In the INT8 graphs these stay as separate quantized elementwise nodes (29 `QLinearAdd`, 16 `QLinearMul`), and quantize/dequantize conversions are added around ops that stay in float (LayerNorm, GELU). The model is also dominated by non-arithmetic layout operations, so there is little matrix math for INT8 to accelerate.

A follow-up experiment quantized only the `MatMul` nodes and left Add/Mul/Softmax/LayerNorm/GELU in float (`mm_only.py`). Static MatMul-only quantization, which removes the INT8 elementwise ops, was *not* faster than FP32, so unfused quantized elementwise ops alone do not explain the slowdown. Dynamic MatMul-only quantization (activation ranges computed at run time, no calibration) was the only INT8 configuration faster than FP32. Why dynamic works where static does not has not been established; profiling the two MatMul-only graphs would be the next step.

## Earlier compression sweep (PyTorch, `quantization-pruning.ipynb`)

Weight-only simulated quantization and global unstructured magnitude pruning, 3 seeds, drop in accuracy vs FP32 at high SNR:

| Method | CNN | Transformer |
|---|---|---|
| INT8 / INT6 weights | ~0 | ~0 |
| INT4 weights | 1.7 | 0.9 |
| INT3 weights | 14.5 | 5.1 |
| Prune 90% + finetune | 1.9 | 12.8 |
| Prune 95% + finetune | 7.1 | 27.8 |

One-shot pruning without finetuning collapses to chance by 90% sparsity for both models. Unstructured pruning does not reduce latency on ONNX Runtime, so it was not carried into the deployment benchmark. Per-layer sparsity was not inspected, so the CNN/Transformer difference under pruning may partly reflect the global threshold.

## Limitations

- One CPU, one runtime (ONNX Runtime), one thread, batch 1. Results may differ with other runtimes (OpenVINO, TensorRT) or hardware.
- Latency does not depend on which seed's weights are used, so the three seeds give independent evidence for accuracy only.
- Static PTQ with 512 calibration frames; no quantization-aware training.
- Dynamic quantization computes activation ranges at run time, which some accelerators and microcontroller runtimes do not support, so that result is specific to ONNX Runtime on a CPU.
- Only seed-0 graphs were inspected and profiled.
- Not done: OpenVINO and TensorRT backends, structured pruning, a roofline analysis, any embedded/ARM target.

## Reproduce

1. Train/sweep in `quantization-pruning.ipynb` (Kaggle). Save the trained weights as `cnn_seed{0,1,2}.pt` and `tf_seed{0,1,2}.pt`, and export `calib.npy`, `test_X.npy`, `test_y.npy`, `test_snr.npy` (per-frame normalized).
2. `uv sync`, then `uv run python export_b1.py` (writes `*_b1.onnx`, checks parity).
3. `taskset -c 0-7 uv run python run_all.py` (quantizes, evaluates, benchmarks → `results.csv`).
4. `taskset -c 0-7 uv run python profile_ops.py` for the per-op profile.
5. `taskset -c 0-7 uv run python mm_only.py` for the MatMul-only (static and dynamic) Transformer experiment.

Data and model files are not included in the repo.
