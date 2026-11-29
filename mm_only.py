import numpy as np, onnxruntime as ort
from onnxruntime.quantization import (quantize_static, quantize_dynamic,
                                      CalibrationDataReader, QuantFormat, QuantType)
from bench import bench

X, y, snr = np.load("test_X.npy"), np.load("test_y.npy"), np.load("test_snr.npy")
high, mid = snr >= 6, (snr >= -6) & (snr <= 0)

class Reader(CalibrationDataReader):
    def __init__(self): self.it = iter(np.load("calib.npy"))
    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"iq": x[None]}

def predict(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return np.array([sess.run(None, {"iq": X[i:i+1]})[0].argmax() for i in range(len(X))])

for s in [0, 1, 2]:
    fp = f"tf_seed{s}_b1.onnx"
    quantize_static(fp, f"tf_seed{s}_mm_static.onnx", Reader(),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    op_types_to_quantize=["MatMul"])
    quantize_dynamic(fp, f"tf_seed{s}_mm_dyn.onnx",
                     weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    for tag in ["mm_static", "mm_dyn"]:
        p = f"tf_seed{s}_{tag}.onnx"
        pr = predict(p)
        med, p95, _ = bench(p, threads=1)
        print(f"{p:28s} high {100*(pr[high]==y[high]).mean():5.2f}  "
              f"mid {100*(pr[mid]==y[mid]).mean():5.2f}  latency {med:.3f} ms")