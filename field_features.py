"""Независимые признаки DINOv2-small для снимков в естественных условиях."""
import numpy as np
import onnxruntime as ort
from engine import MODEL, tensor


def encoder_dino():
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 4
    return ort.InferenceSession(str(MODEL/'dino.onnx'), cfg, providers=['CPUExecutionProvider'])


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def embedding(net, image):
    seq = net.run(None,{'pixel_values':tensor(image)[None]})[0][0]
    return normalize(np.concatenate([normalize(seq[0]),normalize(seq[1:].mean(0))]))


def hue_features(image):
    hsv = np.asarray(image.convert('HSV'),dtype=np.int32)
    index = (hsv[...,0]//8)*8 + hsv[...,1]//32
    hist = np.bincount(index.ravel(),minlength=256)
    return np.sqrt(hist/hist.sum()).astype('f')


def two_views(net, image):
    from PIL import Image
    crop = image.crop((32,32,192,192)).resize((224,224), Image.Resampling.BILINEAR)
    return np.stack([embedding(net,image),embedding(net,crop)])


def combine(x, hue, center, color):
    z = normalize(x.mean(axis=-2)) if center else x[...,0,:]
    if color:
        return normalize(np.concatenate([z,color*hue],axis=-1))
    return z
