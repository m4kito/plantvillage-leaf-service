"""Дообучение последней свёртки MobileNetV2 и нового классификатора на PlantDoc."""
import csv
import copy
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from engine import MODEL, decode
from prepare import DATA, OUT, read_csv
from field import FIELD_HEAD, FIELD_NET, views, classify

FOLDER = DATA / 'field'


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def files(part):
    rows = [r for r in read_csv(DATA/'field.csv') if r['split'] == part]
    FOLDER.mkdir(exist_ok=True)

    def verify(r):
        path = FOLDER / r['name']
        if not path.exists():
            import requests
            response = requests.get(r['url'], timeout=90)
            response.raise_for_status()
            content = response.content
        else:
            content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != r['sha256']:
            raise ValueError(f"Файл изменился: {r['name']}")
        if not path.exists():
            path.write_bytes(content)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(verify, rows))
    return rows


def encode(net, rows):
    import torch
    chunks = []
    for i in range(0,len(rows),10):
        x = np.concatenate([views(decode((FOLDER/r['name']).read_bytes())) for r in rows[i:i+10]])
        z = net.run(None, {'input':x})[0]
        chunks.append(z.reshape(-1,3,320,49).transpose(0,1,3,2))
    return torch.from_numpy(np.concatenate(chunks)).contiguous()


def train():
    import onnx
    from onnx import numpy_helper, helper
    import onnxruntime as ort
    import torch
    from torch import nn
    from sklearn.metrics import f1_score

    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = onnx.load(MODEL/'encoder.onnx')
    # Выход непосредственно перед свёрткой 320 → 1280 в mobilenetv2-12.
    trunk = copy.deepcopy(model)
    g = trunk.graph
    assert g.node[95].input[0] == '624' and g.node[95].op_type == 'Conv'
    del g.node[95:]
    del g.output[:]
    g.output.append(helper.make_tensor_value_info('624',onnx.TensorProto.FLOAT,['batch_size',320,7,7]))
    used = {name for node in g.node for name in node.input}
    for t in list(g.initializer):
        if t.name not in used:
            g.initializer.remove(t)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    net = ort.InferenceSession(trunk.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    tr, va = files('train'), files('val')
    labels = sorted({r['label'] for r in tr})
    assert labels[-1] == 'other' and len(labels) == 10
    y, v = [torch.tensor([labels.index(r['label']) for r in part]) for part in (tr,va)]
    print('Извлечение признаков',len(tr),len(va),flush=True)
    x, valid = encode(net,tr), encode(net,va)
    init = {a.name:a for a in model.graph.initializer}
    projection = nn.Linear(320,1280)
    with torch.no_grad():
        for param,name in [(projection.weight,'628'),(projection.bias,'629')]:
            param.copy_(torch.tensor(numpy_helper.to_array(init[name]).copy()).reshape(param.shape))
    head = nn.Linear(1280,len(labels))
    dropout = nn.Dropout(.25)
    weights = (len(y)/(len(labels)*torch.bincount(y))).sqrt()
    loss = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW([{'params':projection.parameters(),'lr':.0005},
                                   {'params':head.parameters(),'lr':.003}])

    def embed(z):
        return projection(z).clamp(0,6).mean(-2)

    @torch.no_grad()
    def averaged(z):
        return torch.cat([embed(batch).mean(1) for batch in z.split(16)])

    best = -1
    history = []
    for epoch in range(1,21):
        # Первые три эпохи обучаем только выходной слой.
        projection.requires_grad_(epoch > 3)
        for ix in torch.randperm(len(y)).split(32):
            batch = x[ix,torch.randint(3,(len(ix),))]
            logits = head(dropout(embed(batch)))
            optimizer.zero_grad()
            loss(logits,y[ix]).backward()
            optimizer.step()
        with torch.no_grad():
            pred = head(averaged(valid)).argmax(1)
            f1 = float(f1_score(v.numpy(),pred.numpy(),average='macro',zero_division=0))
            record = dict(epoch=epoch,macro_f1=f1,accuracy=float((v==pred).double().mean()))
            history.append(record)
            print(record,flush=True)
            if f1 > best:
                best = f1
                checkpoint = copy.deepcopy((projection,head))
                selected = epoch
    projection,head = checkpoint
    for param,name in [(projection.weight,'628'),(projection.bias,'629')]:
        shape = tuple(init[name].dims)
        init[name].CopyFrom(numpy_helper.from_array(param.detach().numpy().reshape(shape),name))
    onnx.checker.check_model(model)
    onnx.save(model,FIELD_NET)
    w = head.weight.detach().numpy().T
    b = head.bias.detach().numpy()
    z = averaged(x).numpy()
    z /= np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
    centers = np.stack([z[y.numpy()==k].mean(axis=0) for k in range(len(labels))])
    centers /= np.maximum(np.linalg.norm(centers,axis=1,keepdims=True),1e-8)
    a = averaged(valid).numpy()
    order,_,sim,_ = classify(a,w,b,centers,0)
    good = (order[:,0] == v.numpy()) & (v.numpy() != len(labels)-1)
    threshold = float(np.quantile(sim[good],.025))
    np.savez(FIELD_HEAD,w=w,b=b,classes=labels,centers=centers,threshold=threshold)
    summary = dict(train=len(tr),validation=len(va),selected_epoch=selected,macro_f1=best,
                   similarity_min=threshold,score_min=.60,classes=labels)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/'field_epochs.csv',history)
    (OUT/'field_training.json').write_text(json.dumps(summary,indent=2))
    print(summary)
    return summary


if __name__ == '__main__':
    train()
