import numpy as np, onnxruntime as ort, csv, os
from onnxruntime.quantization import (quantize_static, CalibrationDataReader,
                                      QuantFormat, QuantType)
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

rows = []
for arch in ["cnn", "tf"]:
    for s in [0, 1, 2]:
        fp = f"{arch}_seed{s}_b1.onnx"
        if not os.path.exists(fp): continue
        variants = {"fp32": fp}
        for tag, fmt in [("qdq", QuantFormat.QDQ), ("qop", QuantFormat.QOperator)]:
            out = f"{arch}_seed{s}_{tag}.onnx"
            quantize_static(fp, out, Reader(), quant_format=fmt, per_channel=True,
                            weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
            variants[tag] = out
        for tag, path in variants.items():
            pr = predict(path)
            med, p95, _ = bench(path, threads=1)
            rows.append([arch, s, tag, 100*(pr[high]==y[high]).mean(),
                         100*(pr[mid]==y[mid]).mean(), med, p95, os.path.getsize(path)//1024])
            print(rows[-1])

with open("results.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arch","seed","variant","acc_high","acc_mid","lat_ms","p95_ms","size_kb"])
    w.writerows(rows)