import numpy as np


def classification_metrics(pred, target, num_classes):
    pred = np.asarray(pred)
    target = np.asarray(target)
    oa = float((pred == target).mean()) if len(target) else 0.0
    per_class = []
    for cls in range(num_classes):
        mask = target == cls
        per_class.append(float((pred[mask] == target[mask]).mean()) if np.any(mask) else 0.0)
    aa = float(np.mean(per_class)) if per_class else 0.0

    confusion = np.zeros((num_classes, num_classes), dtype=np.float64)
    for p, t in zip(pred, target):
        confusion[int(t), int(p)] += 1
    total = confusion.sum()
    po = np.trace(confusion) / total if total > 0 else 0.0
    pe = (confusion.sum(axis=0) * confusion.sum(axis=1)).sum() / (total * total) if total > 0 else 0.0
    kappa = float((po - pe) / (1.0 - pe)) if abs(1.0 - pe) > 1e-12 else 0.0
    return {
        "OA": oa,
        "AA": aa,
        "per_class_AA": per_class,
        "kappa": kappa,
    }
