"""Pedestrian prediction: constant velocity baseline and a small MLP that learns the residual."""
import json

import numpy as np

from .world import ARENA, H, PRED_DT, futures, histories, make_world

FEATURES = 2 * H + 2


def cv_predict(hist):
    last = hist[..., -1, :]
    vel = (hist[..., -1, :] - hist[..., -4, :]) / (3 * PRED_DT)
    k = np.arange(1, H + 1) * PRED_DT
    return last[..., None, :] + vel[..., None, :] * k[:, None]


def features(hist):
    last = hist[..., -1, :]
    rel = (hist - last[..., None, :]) / 2.0
    return np.concatenate([rel.reshape(*rel.shape[:-2], -1), last / ARENA], axis=-1).astype(np.float32)


def dataset(seeds, stride=3):
    xs, ys, cvs = [], [], []
    for s in seeds:
        w = make_world(s)
        hist, fut = histories(w.gt), futures(w.gt)
        ts = np.arange(14, w.gt.shape[0] - 16, stride)
        h, f = hist[ts].reshape(-1, H, 2), fut[ts].reshape(-1, H, 2)
        xs.append(features(h))
        cvs.append(cv_predict(h))
        ys.append(f)
    return np.concatenate(xs), np.concatenate(cvs), np.concatenate(ys)


def ade_fde(pred, truth):
    d = np.linalg.norm(pred - truth, axis=-1)
    return float(d.mean()), float(d[:, -1].mean())


def build_model():
    import torch.nn as nn
    return nn.Sequential(nn.Linear(FEATURES, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2 * H))


def train(train_seeds, test_seeds, epochs=30, seed=0):
    import torch
    torch.manual_seed(seed)
    x, cv, y = dataset(train_seeds)
    xt, cvt, yt = dataset(test_seeds)
    target = torch.tensor((y - cv).reshape(len(y), -1), dtype=torch.float32)
    xin = torch.tensor(x)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = torch.nn.MSELoss()
    for _ in range(epochs):
        perm = torch.randperm(len(xin))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss_fn(model(xin[b]), target[b]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        res = model(torch.tensor(xt)).numpy().reshape(-1, H, 2)
    cv_ade, cv_fde = ade_fde(cvt, yt)
    m_ade, m_fde = ade_fde(cvt + res, yt)
    stats = {"train_samples": int(len(x)), "test_samples": int(len(xt)), "cv_ade": cv_ade, "cv_fde": cv_fde,
             "model_ade": m_ade, "model_fde": m_fde}
    return model, stats


class OnnxPredictor:
    """Runs an exported model with onnxruntime; output is the constant velocity guess plus the learned residual."""

    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def residual(self, feats):
        return self.sess.run(None, {"x": feats})[0].reshape(-1, H, 2)

    def __call__(self, hist):
        return cv_predict(hist) + self.residual(features(hist))


def save_json(path, obj):
    path = __import__("pathlib").Path(path)
    path.parent.mkdir(exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
