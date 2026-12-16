"""Проверка двух моделей без настройки по тестовым данным."""
import json
import numpy as np
from field import FieldModel
from train_field import files, FOLDER, write_csv
from prepare import OUT
from selective import ServiceModel


def check():
    from sklearn.metrics import f1_score
    old, new = ServiceModel(), FieldModel()
    known = new.classes[:-1]
    ids = [old.classes.index(label) for label in known]
    decisions, report = [], {}
    for part in ('val', 'holdout', 'previous', 'new'):
        items = []
        for r in files(part):
            data = (FOLDER / r['name']).read_bytes()
            scores = old.scores(data)
            primary,mobile = new.infer(data)
            answer = new.decide(primary,mobile)
            order = primary[0]
            pred = new.classes[order[0,0]]
            reply = pred if answer['status']=='ok' else ''
            original = old.analyze(data)['top']
            items.append(dict(name=r['name'],split=part,truth=r['label'],
                        old23=old.classes[np.argmax(scores)],old9=known[np.argmax(scores[ids])],
                        old_reply=original[0]['label'] if original else '',field=pred,reply=reply,
                        mobile=new.classes[mobile[0][0,0]],status=answer['status']))
        decisions.extend(items)
        target = [r for r in items if r['truth'] != 'other']
        other = [r for r in items if r['truth'] == 'other']
        metrics = dict(total=len(items),target=len(target),other=len(other),
                       other_rejected=sum(r['status']=='field_unknown' for r in other),
                       conflicts=sum(r['status']=='conflict' for r in target),
                       declined=sum(r['status']=='field_unknown' for r in target),
                       answered=sum(bool(r['reply']) for r in target),
                       previous_answered=sum(bool(r['old_reply']) for r in target))
        for key in ('old23','old9','old_reply','mobile','field','reply'):
            metrics[key+'_correct'] = sum(r[key]==r['truth'] for r in target)
        for key in ('old9','field'):
            metrics[key+'_macro_f1_9'] = float(f1_score([r['truth'] for r in target],
                [r[key] for r in target],labels=known,average='macro',zero_division=0))
        report[part] = metrics
        print(part,metrics,flush=True)
    write_csv(OUT/'field_predictions.csv',decisions)
    (OUT/'field_metrics.json').write_text(json.dumps(report,indent=2))
    return report


if __name__ == '__main__':
    check()
