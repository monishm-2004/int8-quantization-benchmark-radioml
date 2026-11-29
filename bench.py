import time, sys, numpy as np, onnxruntime as ort

def bench(path, batch=1, threads=1, warmup=200, iters=2000):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.randn(batch, 2, 128).astype(np.float32)
    feed = {"iq": x}
    for _ in range(warmup):
        sess.run(None, feed)
    t = np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter_ns()
        sess.run(None, feed)
        t[i] = (time.perf_counter_ns() - t0) / 1e6   # ms
    return np.median(t), np.percentile(t, 95), t.std()

if __name__ == "__main__":
    for name in ["cnn_seed0.onnx", "tf_seed0.onnx"]:
        for th in [1, 4]:
            med, p95, sd = bench(name, threads=th)
            print(f"{name:16s} threads={th}  median {med:.3f} ms  p95 {p95:.3f} ms  sd {sd:.3f}")