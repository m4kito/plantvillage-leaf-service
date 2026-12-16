"""Режим отказа поверх фиксированного классификатора. Только NumPy и ONNX для запуска."""
import hashlib
from pathlib import Path
import numpy as np
from engine import BASE, MODEL, Predictor, decode, features, design
from labels import translate

SIM_Q = .01
GAP_Q = .025
CHECKPOINT = MODEL / 'guard.npz'

def fingerprint():
    h = hashlib.sha256()
    for path in (MODEL/'encoder.onnx', MODEL/'final.npz'):
        h.update(path.read_bytes())
    return h.hexdigest()

def diagnostics(x, scores, centers):
    # Первые 48 столбцов — цвет. Сходство считаем только по единичным векторам сети.
    pred = scores.argmax(axis=1)
    similarity = np.einsum('ij,ij->i', x[:,48:], centers[pred])
    best = np.sort(scores,axis=1)[:,-2:]
    return similarity, best[:,1]-best[:,0]

def calibrate(train, val):
    """Центры классов по train, нижние квантили по validation, без чтения теста."""
    m = Predictor()
    x,rows = train
    v,_ = val
    ids = np.array([m.classes.index(r['label']) for r in rows])
    centers = np.stack([x[ids==i,48:].mean(0) for i in range(len(m.classes))])
    centers /= np.maximum(np.linalg.norm(centers,axis=1,keepdims=True),1e-8)
    similarity,gap = diagnostics(v,design(v,m.mode) @ m.w + m.b,centers)
    thresholds = np.array([np.quantile(similarity,SIM_Q),np.quantile(gap,GAP_Q)])
    assert np.isfinite(thresholds).all()
    np.savez(CHECKPOINT,centers=centers,thresholds=thresholds,sha256=fingerprint())
    return thresholds

class ServiceModel(Predictor):
    def __init__(self):
        super().__init__()
        with np.load(CHECKPOINT,allow_pickle=False) as g:
            if str(g['sha256'])!=fingerprint():
                raise RuntimeError('Параметры модели изменились. Выполните python selective.py')
            self.centers,self.thresholds = g['centers'],g['thresholds']

    def decide(self, x, scores):
        if not np.isfinite(scores).all() or not np.isfinite(x).all():
            raise RuntimeError('Ошибка вычислений')
        sim,gap = diagnostics(x,scores,self.centers)
        return np.where(sim<self.thresholds[0], 'unfamiliar',
                        np.where(gap<self.thresholds[1], 'ambiguous','ok'))

    def analyze(self,data,crop=''):
        x=features([decode(data)],self.net)
        scores=design(x,self.mode)@self.w+self.b
        reason=str(self.decide(x,scores)[0])
        order=np.argsort(-scores[0])
        # Известная культура — дополнительная проверка, она не отменяет отказ.
        if crop and reason=='ok' and self.classes[order[0]].split('___')[0]!=crop:
            reason='mismatch'
        if reason!='ok':
            return dict(status=reason,top=[])
        top=[]
        for i in order:
            label=self.classes[i]
            if crop and label.split('___')[0]!=crop:
                continue
            plant,state=translate(label)
            top.append(dict(label=label,crop=plant,state=state))
            if len(top)==3:
                break
        return dict(status='ok',top=top)

    def predict(self,data):
        return self.analyze(data)['top']

def gallery(rows, classes):
    import zipfile
    from prepare import ZIP, OUT
    from train_field import write_csv
    folder=BASE/'reference'
    folder.mkdir(exist_ok=True)
    records=[]
    with zipfile.ZipFile(ZIP) as z:
        for i,label in enumerate(classes):
            row=next(r for r in rows if r['label']==label)
            name=f'{i:02d}.jpg'
            (folder/name).write_bytes(z.read(row['path']))
            records.append(dict(name=name,label=label,path=row['path'],leaf=row['leaf']))
    write_csv(OUT/'reference.csv', records)

if __name__=='__main__':
    from experiment import extract, split_rows, encoder
    from prepare import OUT
    OUT.mkdir(exist_ok=True)
    t, v = split_rows()
    net = encoder()
    print('Пороги',calibrate((extract(t, net), t), (extract(v, net), v)))
    gallery(t, Predictor().classes)
