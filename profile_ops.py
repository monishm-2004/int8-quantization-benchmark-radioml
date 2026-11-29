import onnxruntime as ort, numpy as np, json, collections

def profile(path, n=300):
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 2, 128).astype(np.float32)
    for _ in range(n):
        sess.run(None, {"iq": x})
    events = json.load(open(sess.end_profiling()))
    dur, cnt = collections.defaultdict(float), collections.Counter()
    for e in events:
        if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
            op = e["args"]["op_name"]
            dur[op] += e["dur"]
            cnt[op] += 1
    total = sum(dur.values())
    print(f"\n{path}: {total/n:.0f} us/inference in kernels")
    for op, d in sorted(dur.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {op:20s} {d/n:6.1f} us  {100*d/total:4.1f}%  ({cnt[op]//n} nodes)")

for p in ["tf_seed0_b1.onnx", "tf_seed0_qdq.onnx", "tf_seed0_qop.onnx"]:
    profile(p)