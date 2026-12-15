"""Базовая классификация листьев по цвету. Обучение и проверка на валидации."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from prepare import DATA, OUT, ROOT, ZIP, decode, read_csv, title, write_csv

MODEL = ROOT / "model" / "base.npz"
BINS = 16
ALPHA = 1.0


def color(image):
    """Три гистограммы HSV по 16 интервалов, нормированные по общей сумме."""
    counts = np.asarray(image.convert("HSV").histogram(), dtype=np.float32)
    counts = counts.reshape(3 * BINS, 256 // BINS).sum(axis=1)
    return np.sqrt(counts / counts.sum())


def extract(archive, rows):
    return np.stack([color(decode(archive.read(row["path"]))) for row in rows])


def load_data():
    if not ZIP.is_file() or not (DATA / "split.csv").is_file():
        raise FileNotFoundError("Подготовьте архив и выполните python prepare.py по README.md")
    rows = read_csv(DATA / "split.csv")
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if not train or not val:
        raise ValueError("Нужны обе выборки train и val.")
    for key in ("path", "leaf", "sha256"):
        if {r[key] for r in train}.intersection(r[key] for r in val):
            raise ValueError(f"Обнаружено пересечение train и val по полю {key}.")
    with zipfile.ZipFile(ZIP) as archive:
        return (extract(archive, train), train), (extract(archive, val), val)


def fit(x, rows, alpha=ALPHA):
    """Линейная регрессия на индикаторы классов. Свободный член без штрафа."""
    classes = sorted({row["label"] for row in rows})
    indices = {label: i for i, label in enumerate(classes)}
    y = np.eye(len(classes))[[indices[r["label"]] for r in rows]]
    a = x.astype(np.float64)
    mx, my = a.mean(axis=0), y.mean(axis=0)
    a -= mx
    w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (y - my))
    return w, my - mx @ w, classes


def predict(data, path=MODEL):
    """Вход — байты снимка. Возвращаем три метки по убыванию оценки."""
    with np.load(path, allow_pickle=False) as model:
        scores = color(decode(data)) @ model["w"] + model["b"]
        return model["classes"][np.argsort(-scores)[:3]].tolist()


def evaluate(scores, rows, classes):
    from sklearn.metrics import classification_report, f1_score

    indices = {label: i for i, label in enumerate(classes)}
    truth = np.array([indices[r["label"]] for r in rows])
    order = np.argsort(-scores, axis=1)[:, :3]
    first = order[:, 0]
    metrics = {
        "split": "val",
        "n": len(rows),
        "correct": int((first == truth).sum()),
        "accuracy": float((first == truth).mean()),
        "macro_f1": float(f1_score(truth, first, average="macro")),
        "top3": float((order == truth[:, None]).any(axis=1).mean()),
    }
    by_class = classification_report(
        truth, first, labels=np.arange(len(classes)), target_names=classes,
        zero_division=0, output_dict=True,
    )
    predictions = [
        dict(path=r["path"], leaf=r["leaf"], label=r["label"], pred=classes[i],
             second=classes[j], third=classes[k])
        for r, (i, j, k) in zip(rows, order)
    ]
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "base_predictions.csv", predictions)
    for name, result in [("base_metrics", metrics), ("base_classes", by_class)]:
        (OUT / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return metrics, predictions


def train_and_validate(train, val):
    w, b, classes = fit(*train)
    MODEL.parent.mkdir(exist_ok=True)
    np.savez(MODEL, w=w, b=b, mode="color", classes=classes, alpha=ALPHA, balanced=False)
    x_val, rows = val
    metrics, predictions = evaluate(x_val @ w + b, rows, classes)
    with zipfile.ZipFile(ZIP) as archive:
        labels = predict(archive.read(rows[0]["path"]))
    if labels != [predictions[0][key] for key in ("pred", "second", "third")]:
        raise RuntimeError("После загрузки параметров изменился порядок ответов.")
    return metrics, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true", help="Обучить и проверить модель")
    action.add_argument("--predict", type=Path, metavar="PHOTO", help="Проверить один снимок")
    args = parser.parse_args()
    if args.train:
        metrics, _ = train_and_validate(*load_data())
        print(json.dumps(metrics, indent=2))
    else:
        try:
            labels = predict(args.predict.read_bytes())
        except (OSError, ValueError) as err:
            parser.error(f"Проверьте файл снимка и model/base.npz. {err}")
        for i, label in enumerate(labels, 1):
            print(f"{i}. {title(label)}")
