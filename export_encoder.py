"""Необязательная пересборка из mobilenetv2-12.onnx (ONNX Model Zoo)."""
import hashlib, sys, onnx
from pathlib import Path
src = Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest() == 'c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5'
model = onnx.load(src)
g = model.graph
assert g.node[-1].op_type == 'Gemm' and g.node[-1].input[0]=='472'
del g.node[-1]
del g.output[:]
g.output.append(onnx.helper.make_tensor_value_info('472', onnx.TensorProto.FLOAT, ['batch_size',1280]))
used={n for node in g.node for n in node.input}
for w in list(g.initializer):
    if w.name not in used:
        g.initializer.remove(w)
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).parent/'model'/'encoder.onnx')
