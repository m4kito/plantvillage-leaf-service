"""Выбор признаков на валидации. Для обучения нужны только train и val."""
import json
import numpy as np
from field_features import two_views, encoder_dino, normalize, combine, hue_features
from field import views, FIELD_NET, FIELD_HEAD
from train_field import files, FOLDER
from engine import decode, MODEL
from prepare import OUT
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def extract(dino, part):
    inputs,colors,truth = [],[],[]
    for r in files(part):
        image = decode((FOLDER/r['name']).read_bytes())
        inputs.append(two_views(dino,image))
        colors.append(hue_features(image))
        truth.append(r['label'])
    return np.stack(inputs),np.stack(colors),np.array(truth)


def train():
    dino = encoder_dino()
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 3
    mobile = ort.InferenceSession(str(FIELD_NET), cfg, providers=['CPUExecutionProvider'])
    with np.load(FIELD_HEAD) as m:
        labels,w,b = m['classes'].tolist(),m['w'],m['b']
    tr,h,train_labels = extract(dino,'train')
    va,g,val_labels = extract(dino,'val')
    y = np.array([labels.index(i) for i in train_labels])
    v = np.array([labels.index(i) for i in val_labels])
    deep = []
    for r in files('val'):
        image = decode((FOLDER/r['name']).read_bytes())
        deep.append(mobile.run(None,{'input':views(image)})[0].mean(0))
    first = np.stack(deep) @ w + b
    report = []
    best = -1
    for center in (False,True):
        for color in (0.,.25,.5):
            train_x = combine(tr,h,center,color)
            x = combine(va,g,center,color)
            classifier = LogisticRegression(C=20, max_iter=500, class_weight='balanced',tol=1e-6)
            classifier.fit(train_x,y)
            dw,db = classifier.coef_.T.astype('f'),classifier.intercept_.astype('f')
            second = x @ dw + db
            for weight in ([0,.5,1.] if not center and not color else [.5,1.]):
                pred = (first*(1-weight)+second*weight).argmax(1)
                result = dict(weight=weight,center=center,color=color,
                              macro_f1=float(f1_score(v,pred,average='macro')),
                              accuracy=float((pred==v).mean()))
                print(result,flush=True)
                report.append(result)
                if result['macro_f1'] > best:
                    best = result['macro_f1']
                    centers = normalize(np.stack([train_x[y==i].mean(0) for i in range(len(labels))]))
                    sim = np.einsum('ij,ij->i',x,centers[pred])
                    threshold = float(np.quantile(sim[(pred==v)&(v!=len(labels)-1)],.025))
                    chosen = dict(w=dw,b=db,centers=centers,threshold=threshold,weight=weight,
                                  center=center,color=color,classes=labels)
    np.savez(MODEL/'fusion.npz',**chosen)
    (OUT/'field_comparison.json').write_text(json.dumps(report,indent=2))
    print('Выбран вариант',max(report,key=lambda r:r['macro_f1']))


if __name__ == '__main__':
    train()
