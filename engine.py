"""Одинаковые преобразования и классификатор для экспериментов и веб-сервиса."""
from pathlib import Path
import io
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import onnxruntime as ort
from labels import translate

BASE = Path(__file__).resolve().parent
MODEL = BASE/'model'
MEAN = np.array([.485,.456,.406],dtype=np.float32)
STD = np.array([.229,.224,.225],dtype=np.float32)
MAX_BYTES = 8*1024*1024
MAX_PIXELS = 20_000_000

def decode(data):
    if not data or len(data)>MAX_BYTES:
        raise ValueError('Нужен непустой файл размером до 8 МБ.')
    try:
        with Image.open(io.BytesIO(data),formats=['JPEG','PNG']) as src:
            if min(src.size)<64 or src.width*src.height > MAX_PIXELS:
                raise ValueError('Выберите фото от 64 пикселей по каждой стороне и до 20 мегапикселей.')
            if getattr(src,'is_animated',False):
                raise ValueError('Выберите одно неподвижное изображение.')
            return ImageOps.exif_transpose(src).convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
    except (OSError, UnidentifiedImageError, SyntaxError, Image.DecompressionBombError) as err:
        raise ValueError('Не удалось прочитать изображение. Проверьте файл JPEG или PNG.') from err

def tensor(im):
    x = np.asarray(im, dtype=np.float32) / 255
    return ((x - MEAN) / STD).transpose(2,0,1)

def color(im):
    # 16 интервалов на канал HSV. Корень уменьшает влияние крупных пиков.
    counts = np.asarray(im.convert('HSV').histogram(),dtype=np.float32).reshape(48,16).sum(1)
    return np.sqrt(counts/counts.sum())

def encoder(threads=2):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = threads
    cfg.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL/'encoder.onnx'),cfg,providers=['CPUExecutionProvider'])

def features(images, net):
    pixels = np.ascontiguousarray(np.stack([tensor(im) for im in images]))
    deep = net.run(None,{'input':pixels})[0]
    deep /= np.maximum(np.linalg.norm(deep,axis=1,keepdims=True),1e-8)
    return np.hstack((np.stack([color(im) for im in images]),deep))

def design(x, mode):
    if mode=='color':
        return x[:,:48]
    if mode=='deep':
        return x[:,48:]
    if mode=='both':
        return x
    raise ValueError('Неизвестный набор признаков')

class Predictor:
    def __init__(self, path=MODEL/'final.npz'):
        with np.load(path,allow_pickle=False) as m:
            self.classes = m['classes'].tolist()
            self.mode = str(m['mode'])
            self.w, self.b = m['w'], m['b']
        self.net = encoder() if self.mode!='color' else None

    def scores(self, data):
        im = decode(data)
        x = features([im],self.net) if self.net else color(im)[None,:]
        return (design(x,self.mode)@self.w+self.b)[0]

    def predict(self, data):
        scores = self.scores(data)
        if not np.isfinite(scores).all():
            raise RuntimeError('Ошибка вычислений')
        result = []
        for i in np.argsort(-scores)[:3]:
            crop, state = translate(self.classes[i])
            result.append(dict(label=self.classes[i],crop=crop,state=state))
        return result
