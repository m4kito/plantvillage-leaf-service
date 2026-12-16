"""Экспериментальная модель для фотографий PlantDoc, отдельная от PlantVillage."""
from field_features import embedding, encoder_dino, combine, hue_features, two_views
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from engine import MODEL, decode, tensor
from labels import translate

FIELD_NET = MODEL / 'field.onnx'
FIELD_HEAD = MODEL / 'field.npz'
FIELD_CROPS = ('Apple','Potato','Tomato')


def views(image):
    center = image.crop((16,16,208,208)).resize((224,224), Image.Resampling.BILINEAR)
    return np.stack([tensor(x) for x in (image,ImageOps.mirror(image),center)])


def classify(features, w, b, centers, threshold, logits=None):
    if logits is None:
        logits = features @ w + b
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob = ex / ex.sum(axis=1, keepdims=True)
    order = np.argsort(-prob, axis=1)
    first = order[:,0]
    x = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    similarity = np.einsum('ij,ij->i', x, centers[first])
    accept = ((first != w.shape[1]-1) & (prob.max(axis=1) >= .60)
              & (similarity >= threshold))
    return order, accept, similarity, prob.max(axis=1)


class FieldModel:
    def __init__(self):
        with np.load(FIELD_HEAD, allow_pickle=False) as m:
            self.classes = m['classes'].tolist()
            self.mobile = tuple(m[key] for key in ('w','b','centers','threshold'))
        with np.load(MODEL/'fusion.npz', allow_pickle=False) as m:
            self.weight = float(m['weight'])
            self.center = bool(m['center'])
            self.color = float(m['color'])
            if m['classes'].tolist()!=self.classes:
                raise ValueError('Метки моделей не совпадают.')
            self.params = tuple(m[key] for key in ('w','b','centers','threshold'))
        if self.weight > 0:
            self.dino = encoder_dino()
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 2
        self.net = ort.InferenceSession(str(FIELD_NET), cfg, providers=['CPUExecutionProvider'])

    def infer(self, data):
        image = decode(data)
        z = self.net.run(None, {'input':views(image)})[0].mean(0,keepdims=True)
        mobile = classify(z, *self.mobile)
        if self.weight == 0:
            return mobile, mobile
        deep = two_views(self.dino, image) if self.center else embedding(self.dino,image)[None]
        x = combine(deep, hue_features(image), self.center, self.color)[None]
        mobile_logits = z @ self.mobile[0] + self.mobile[1]
        logits = self.weight*(x @ self.params[0] + self.params[1]) + (1-self.weight)*mobile_logits
        return classify(x, *self.params, logits=logits), mobile

    def decide(self, primary, mobile, crop=''):
        order, accepted, _, _ = primary
        if not accepted[0]:
            return dict(status='field_unknown',top=[])
        label = self.classes[order[0,0]]
        if crop and label.split('___')[0] != crop:
            return dict(status='mismatch',top=[])
        second = self.classes[mobile[0][0,0]]
        if mobile[1][0] and second != label:
            if crop and second.split('___')[0] != crop:
                return dict(status='mismatch',top=[])
            return dict(status='conflict',top=[],versions=[translate(label),translate(second)])
        plant, state = translate(label)
        return dict(status='ok',top=[dict(label=label,crop=plant,state=state)])

    def analyze(self, data, crop=''):
        if crop and crop not in FIELD_CROPS:
            raise ValueError('В режиме съёмки в саду доступны яблоня, картофель и томат.')
        return self.decide(*self.infer(data), crop=crop)
