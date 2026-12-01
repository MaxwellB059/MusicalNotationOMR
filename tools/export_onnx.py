"""Export a trained Keras model (symbol CNN or the variable-width CRNN) to ONNX for onnxruntime (PLAN.md S8a).

    python tools/export_onnx.py --model runs/symbols/best.keras --out runs/symbols/best.onnx
    python tools/export_onnx.py --model runs/crnn/best.keras --out runs/crnn/best.onnx   # width stays dynamic

Needs `pip install tf2onnx onnxruntime` in the TensorFlow env. Also verifies parity: ONNX and Keras
outputs must agree within --tol on random inputs, otherwise the script exits non-zero.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parity_shapes(input_shape, dyn_sizes, batch=4):
    """Concrete test shapes for a Keras input shape: one per dyn size if any non-batch dim is None."""
    dims = tuple(input_shape[1:])
    if None not in dims:
        return [(16,) + dims]
    return [(batch,) + tuple(n if d is None else d for d in dims) for n in dyn_sizes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--dyn-size", type=int, nargs="+", default=[256, 512],
                    help="sizes tried for dynamic (None) dimensions in the parity check")
    a = ap.parse_args()

    from omr.omr_compat import apply_keras_fix
    apply_keras_fix()
    import tensorflow as tf
    import tf2onnx
    import onnxruntime as ort

    model = tf.keras.models.load_model(a.model, compile=False)
    spec = (tf.TensorSpec((None,) + tuple(model.input_shape[1:]), tf.float32, name="input"),)
    tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=a.out)

    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    err = 0.0
    for shape in parity_shapes(model.input_shape, a.dyn_size):
        x = np.random.default_rng(0).random(shape).astype(np.float32)
        want = model.predict(x, verbose=0)
        got = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        err = max(err, float(np.abs(want - got).max()))
        print(f"parity input {shape}: max abs diff so far {err:.2e}")
    print(f"max abs diff Keras vs ONNX: {err:.2e}")
    if err > a.tol:
        sys.exit(f"parity FAILED ({err:.2e} > {a.tol})")
    print("parity OK ->", a.out)


if __name__ == "__main__":
    main()
