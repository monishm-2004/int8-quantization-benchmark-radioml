import os, collections, numpy as np, torch, onnx, onnxruntime as ort
from model_defs import CNN, TF

for arch, cls in [("cnn", CNN), ("tf", TF)]:
    for s in [0, 1, 2]:
        pt = f"{arch}_seed{s}.pt"
        if not os.path.exists(pt):
            continue
        m = cls()
        m.load_state_dict(torch.load(pt, map_location="cpu"))
        m.eval()
        out = f"{arch}_seed{s}_b1.onnx"
        torch.onnx.export(m, torch.randn(1, 2, 128), out,
                          input_names=["iq"], output_names=["logits"],
                          opset_version=17, dynamo=False, do_constant_folding=True)

        # parity vs PyTorch, and node count to confirm the clutter is gone
        x = torch.randn(1, 2, 128)
        with torch.no_grad():
            ref = m(x).numpy()
        got = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"iq": x.numpy()})[0]
        n = len(onnx.load(out).graph.node)
        print(f"{out}: {n} nodes, max abs diff vs PyTorch {np.abs(ref - got).max():.1e}")