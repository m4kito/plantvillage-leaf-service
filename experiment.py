"""Задание 04. Сравнение моделей на разбиении из задания 02."""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import classification_report, f1_score

from baseline import ALPHA, MODEL as BASELINE, color
from prepare import DATA, OUT, ROOT, ZIP, decode, read_csv, tensor, title, write_csv

ENCODER = ROOT / "model" / "encoder.onnx"
FINAL = ROOT / "model" / "final.npz"
CONFIG = {
    "base": ("color", False),
    "H1": ("deep", False),
    "H2": ("both", False),
    "H3": ("both", True),
}
PLAN = {
    "base": ("Базовая модель 03", "48 признаков HSV"),
    "H1": ("Пространственная структура помогает различать пятна", "1280 признаков MobileNetV2 вместо HSV"),
    "H2": ("Цвет дополняет признаки сети", "К H1 добавлены 48 признаков HSV"),
    "H3": ("Балансировка повышает macro-F1", "В H2 добавлены веса по обратным частотам train"),
}


def encoder():
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    settings.inter_op_num_threads = 1
    return ort.InferenceSession(str(ENCODER), settings, providers=["CPUExecutionProvider"])


def features(images, net):
    pixels = np.ascontiguousarray(np.stack([tensor(im) for im in images]))
    deep = net.run(None, {"input": pixels})[0]
    deep /= np.maximum(np.linalg.norm(deep, axis=1, keepdims=True), 1e-8)
    return np.hstack((np.stack([color(im) for im in images]), deep))


def split_rows():
    if not (DATA / "split.csv").is_file() or not ZIP.is_file():
        raise FileNotFoundError("Подготовьте архив и выполните python prepare.py по README.md")
    rows = read_csv(DATA / "split.csv")
    train, val = ([r for r in rows if r["split"] == part] for part in ("train", "val"))
    for key in ("path", "leaf", "sha256"):
        if {r[key] for r in train}.intersection(r[key] for r in val):
            raise ValueError(f"Пересечение выборок по полю {key}")
    if not train or not val or {r["label"] for r in train} != {r["label"] for r in val}:
        raise ValueError("Проверьте состав классов train и val.")
    return train, val


def extract(rows, net):
    with zipfile.ZipFile(ZIP) as archive:
        batches = []
        for i in range(0, len(rows), 32):
            images = [decode(archive.read(r["path"])) for r in rows[i:i+32]]
            batches.append(features(images, net))
    result = np.vstack(batches)
    if result.shape != (len(rows), 1328) or not np.isfinite(result).all():
        raise ValueError("Проверьте матрицу признаков.")
    return result


def design(x, mode):
    if mode == "color":
        return x[:, :48]
    if mode == "deep":
        return x[:, 48:]
    if mode == "both":
        return x
    raise ValueError("Неизвестный набор признаков.")


def fit(x, rows, balanced):
    """Взвешенный метод наименьших квадратов со штрафом L2 без штрафа за сдвиг."""
    classes = sorted({r["label"] for r in rows})
    y = np.array([classes.index(r["label"]) for r in rows])
    targets = np.eye(len(classes))[y]
    weights = np.ones(len(y))
    if balanced:
        weights = len(y) / (len(classes) * np.bincount(y)[y])
    a = x.astype(np.float64)
    mx = np.average(a, axis=0, weights=weights)
    my = np.average(targets, axis=0, weights=weights)
    a -= mx
    left = a.T * weights
    w = np.linalg.solve(left @ a + ALPHA * np.eye(a.shape[1]), left @ (targets - my))
    return w, my - mx @ w, classes


def evaluate_variant(scores, rows, classes):
    """Одинаковый расчёт для всех вариантов. Входные строки следуют в порядке val."""
    truth = np.array([classes.index(r["label"]) for r in rows])
    order = np.argsort(-scores, axis=1)[:, :3]
    pred = order[:, 0]
    metrics = dict(n=len(rows), correct=int((truth == pred).sum()),
                   accuracy=float((pred == truth).mean()),
                   macro_f1=float(f1_score(truth, pred, average="macro")),
                   top3=float((order == truth[:, None]).any(axis=1).mean()))
    report = classification_report(truth, pred, labels=np.arange(len(classes)),
                                   target_names=classes, zero_division=0, output_dict=True)
    records = [dict(path=r["path"], leaf=r["leaf"], label=r["label"], pred=classes[i],
                    second=classes[j], third=classes[k]) for r, (i, j, k) in zip(rows, order)]
    return metrics, report, records


def run(name, train, val):
    mode, balanced = CONFIG[name]
    x_val, rows = val
    if name == "base":
        with np.load(BASELINE, allow_pickle=False) as m:
            w, b, classes = m["w"], m["b"], m["classes"].tolist()
    else:
        x_train, train_rows = train
        w, b, classes = fit(design(x_train, mode), train_rows, balanced)
    scores = design(x_val, mode) @ w + b
    metrics, report, predictions = evaluate_variant(scores, rows, classes)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / f"{name}_predictions.csv", predictions)
    (OUT / f"{name}_classes.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    params = dict(w=w, b=b, classes=classes, mode=mode, alpha=ALPHA, balanced=balanced)
    return dict(variant=name, **metrics), params, predictions


def choose(results):
    """В полном равенстве max возвращает первый опыт в порядке плана."""
    if [r["variant"] for r in results] != list(CONFIG):
        raise ValueError("Нужны результаты всех опытов в порядке плана.")
    return max(results, key=lambda r: (r["macro_f1"], r["accuracy"]))


def comparison(results):
    best = choose(results)
    table = []
    for i, metrics in enumerate(results):
        name = metrics["variant"]
        hypothesis, change = PLAN[name]
        note = "Точка отсчёта"
        if i:
            prev = results[i-1]
            diff = metrics["correct"] - prev["correct"]
            note = f'{diff:+d} верных к {prev["variant"]}'
            if metrics["top3"] < prev["top3"]:
                note += ", снижение top-3"
            if name == best["variant"]:
                note += ", лучший macro-F1"
        table.append(dict(variant=name, hypothesis=hypothesis, change=change, **{
            k: v for k, v in metrics.items() if k != "variant"
        }, delta_macro_f1=metrics["macro_f1"] - results[0]["macro_f1"], conclusion=note))
    return table


def save(results, models):
    best = choose(results)
    table = comparison(results)
    with (OUT / "experiments.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    np.savez(FINAL, **models[best["variant"]])
    return best


class Predictor:
    def __init__(self, path=FINAL):
        with np.load(path, allow_pickle=False) as m:
            self.classes = m["classes"].tolist()
            self.w, self.b, self.mode = m["w"], m["b"], str(m["mode"])
        self.net = encoder() if self.mode != "color" else None

    def predict(self, data):
        image = decode(data)
        x = features([image], self.net) if self.net else color(image)[None, :]
        scores = (design(x, self.mode) @ self.w + self.b)[0]
        return [self.classes[i] for i in np.argsort(-scores)[:3]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true")
    action.add_argument("--predict", type=Path, metavar="PHOTO")
    args = parser.parse_args()
    if args.predict:
        try:
            labels = Predictor().predict(args.predict.read_bytes())
        except (ValueError, OSError) as exc:
            parser.error(f"Проверьте файл снимка и параметры модели. {exc}")
        for i, label in enumerate(labels, 1):
            print(f"{i}. {title(label)}")
        return
    train, val = split_rows()
    net = encoder()
    training = extract(train, net), train
    validation = extract(val, net), val
    results, models = [], {}
    for name in CONFIG:
        row, models[name], _ = run(name, training, validation)
        print(row)
        results.append(row)
    print("Выбран вариант", save(results, models)["variant"])


if __name__ == "__main__":
    main()
