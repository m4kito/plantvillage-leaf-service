"""Итоговая проверка без изменения параметров и порогов."""
from collections import Counter
import hashlib
import json
import numpy as np
from experiment import encoder, extract, evaluate_variant
from prepare import DATA, OUT, read_csv
from selective import ServiceModel, fingerprint
from engine import design
from train_field import write_csv


def test():
    OUT.mkdir(exist_ok=True)
    records = read_csv(DATA / 'split.csv')
    rows = [r for r in records if r['split'] == 'test']
    assert rows and len(rows) == 3751
    for key in ('path', 'leaf', 'sha256'):
        other = {r[key] for r in records if r['split'] != 'test'}
        assert not other.intersection(r[key] for r in rows)

    model = ServiceModel()
    x = extract(rows, encoder())
    scores = design(x, model.mode) @ model.w + model.b
    metrics, per_class, predictions = evaluate_variant(scores, rows, model.classes)
    status = model.decide(x, scores)
    for r, decision in zip(predictions, status):
        r['status'] = str(decision)
    accepted = status == 'ok'
    correct = np.array([r['label'] == r['pred'] for r in predictions])
    counts = Counter(map(str, status))
    metrics.update(leaves=len({r['leaf'] for r in rows}), fingerprint=fingerprint(),
                   thresholds=model.thresholds.tolist(), status=dict(counts),
                   coverage=float(accepted.mean()), correct_accepted=int(sum(correct & accepted)),
                   accuracy_accepted=float(correct[accepted].mean()) if accepted.any() else None)
    write_csv(OUT / 'test_predictions.csv', predictions)
    for key, result in [('test', metrics), ('test_classes', per_class)]:
        (OUT / f'{key}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(metrics)


def negatives():
    import requests
    from field import FieldModel
    standard, garden = ServiceModel(), FieldModel()
    answers = []
    for row in json.loads((DATA / 'negative.json').read_text(encoding='utf-8')):
        path = DATA / 'negative' / row['file']
        if not path.exists():
            response = requests.get(row['url'], timeout=60)
            response.raise_for_status()
            raw = response.content
        else:
            raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError(f'Изменился контрольный файл {path.name}')
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
        answers.append(dict(file=path.name, standard=standard.analyze(raw)['status'],
                            field=garden.analyze(raw)['status']))
    write_csv(OUT / 'negative_decisions.csv', answers)
    print('Посторонние изображения', {k: Counter(r[k] for r in answers) for k in ('standard','field')})


if __name__ == '__main__':
    test()
    negatives()
