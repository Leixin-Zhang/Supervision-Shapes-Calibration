import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


def _as_numpy(array):
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _positive_class_mask(class_num):
    likert_classes = np.arange(class_num)
    return likert_classes >= (class_num // 2)


def ordinal_variance(p):
    """
    p: [N, K]
    """
    p = _as_numpy(p)
    _, K = p.shape
    likert = np.arange(K, dtype=np.float64)

    mean = np.sum(p * likert, axis=1, keepdims=True)
    var = np.sum(p * (likert - mean) ** 2, axis=1)

    return var


def compute_var_spearman(p_pred, p_true):
    v_pred = ordinal_variance(p_pred)
    v_true = ordinal_variance(p_true)
    return spearmanr(v_pred, v_true)[0]


def likert_to_binary(p):
    """
    Collapse a K-class Likert distribution into [negative_prob, positive_prob].
    The positive side is likert_classes >= K // 2.
    """
    p = _as_numpy(p)
    positive_mask = _positive_class_mask(p.shape[1])

    binary = np.zeros((p.shape[0], 2), dtype=np.float64)
    binary[:, 0] = p[:, ~positive_mask].sum(axis=1)
    binary[:, 1] = p[:, positive_mask].sum(axis=1)

    return binary


def binary_to_distribution(prob_preds, class_num):
    """
    Convert binary positive probabilities into a coarse Likert distribution.

    Probability mass is spread uniformly within the negative and positive
    Likert regions, using the same split as likert_to_binary.
    """
    prob_preds = _as_numpy(prob_preds).reshape(-1)
    positive_mask = _positive_class_mask(class_num)
    negative_mask = ~positive_mask

    negative_size = negative_mask.sum()
    positive_size = positive_mask.sum()
    if negative_size == 0 or positive_size == 0:
        raise ValueError("class_num must create both negative and positive regions")

    binary_dists = np.zeros((len(prob_preds), class_num), dtype=np.float64)
    binary_dists[:, negative_mask] = (1.0 - prob_preds[:, None]) / negative_size
    binary_dists[:, positive_mask] = prob_preds[:, None] / positive_size

    return binary_dists


# =========================================================
# Binary ECE
# =========================================================
def compute_ece(y_true, y_prob, n_bins=10):
    """
    Binary Expected Calibration Error.

    Args:
        y_true: [N], hard 0/1 targets
        y_prob: [N], predicted positive probabilities
    """
    y_true = _as_numpy(y_true).reshape(-1)
    y_prob = _as_numpy(y_prob).reshape(-1)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])

        if mask.sum() == 0:
            continue

        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += mask.mean() * abs(acc - conf)

    return ece


# -----------------------------
# KL / JS (stable)
# -----------------------------
def compute_distribution_metrics(pred, target, eps=1e-8):
    pred = _as_numpy(pred)
    target = _as_numpy(target)

    pred = np.clip(pred, eps, 1.0)
    target = np.clip(target, eps, 1.0)

    pred = pred / pred.sum(axis=1, keepdims=True)
    target = target / target.sum(axis=1, keepdims=True)

    kl = np.sum(target * np.log(target / pred), axis=1)
    m = 0.5 * (pred + target)

    js = 0.5 * (
        np.sum(target * np.log(target / m), axis=1)
        + np.sum(pred * np.log(pred / m), axis=1)
    )

    return kl.mean(), js.mean()


# -----------------------------
# Main Evaluator
# -----------------------------
def ordinal_likert_evaluator(
    model,
    dataloader,
    temperature=1.0,
    threshold=0.5,
):
    model.eval()
    device = next(model.parameters()).device

    pred_prob = []
    target_prob = []

    with torch.no_grad():
        for batch in dataloader:
            x, y = batch
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            probs = torch.softmax(logits / temperature, dim=-1)

            pred_prob.append(probs.cpu().numpy())
            target_prob.append(y.cpu().numpy())

    pred_prob = np.concatenate(pred_prob, axis=0)
    target_prob = np.concatenate(target_prob, axis=0)

    _, K = pred_prob.shape
    likert_classes = np.arange(K)

    # =====================================================
    # Likert distribution evaluation
    # =====================================================
    kl_mean, js_mean = compute_distribution_metrics(pred_prob, target_prob)

    pred_cdf = np.cumsum(pred_prob, axis=1)
    target_cdf = np.cumsum(target_prob, axis=1)
    emd = np.mean(np.sum(np.abs(pred_cdf - target_cdf), axis=1))

    pred_mean = np.sum(pred_prob * likert_classes, axis=1)
    target_mean = np.sum(target_prob * likert_classes, axis=1)
    mean_mse = np.mean((pred_mean - target_mean) ** 2)
    mean_pearson = pearsonr(pred_mean, target_mean)[0]

    var_s = compute_var_spearman(pred_prob, target_prob)

    # =====================================================
    # Binary collapse evaluation
    # =====================================================
    pred_scores = likert_to_binary(pred_prob)[:, 1]
    target_scores = likert_to_binary(target_prob)[:, 1]

    brier = np.mean((pred_scores - target_scores) ** 2)
    hard_targets = (target_scores >= 0.5).astype(int)
    hard_preds = (pred_scores >= threshold).astype(int)

    ece = compute_ece(hard_targets, pred_scores)

    precision, recall, f1, _ = precision_recall_fscore_support(
        hard_targets,
        hard_preds,
        average="binary",
        zero_division=0,
    )

    try:
        auc = roc_auc_score(hard_targets, pred_scores)
    except ValueError:
        auc = np.nan

    metrics = {
        "KL": kl_mean,
        "JS": js_mean,
        "EMD": emd,
        "Mean-MSE": mean_mse,
        "Mean-Pearson": mean_pearson,
        "Var-Spearman": var_s,
        "Brier": brier,
        "ECE": ece,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "AUC": auc,
    }

    return metrics, pred_prob


def binary_evaluator(
    model,
    dataloader,
    all_distribution_targets,
    threshold=0.5,
    temperature=1.0,
):
    model.eval()
    device = next(model.parameters()).device

    pred_prob = []
    target_prob = []

    with torch.no_grad():
        for batch in dataloader:
            batch_features, binary_target = batch
            batch_features = batch_features.to(device)
            binary_target = binary_target.to(device)
            outputs = model(batch_features)

            prob_preds = torch.sigmoid(outputs / temperature).reshape(-1)
            binary_target = binary_target.float().reshape(-1)

            pred_prob.extend(prob_preds.cpu().numpy())
            target_prob.extend(binary_target.cpu().numpy())

    pred_prob = np.asarray(pred_prob, dtype=np.float64)
    target_prob = np.asarray(target_prob, dtype=np.float64)

    # =====================================================
    # Binary metrics
    # =====================================================
    hard_targets = (target_prob >= 0.5).astype(int)
    hard_preds = (pred_prob >= threshold).astype(int)

    ece = compute_ece(hard_targets, pred_prob, n_bins=10)

    precision, recall, f1, _ = precision_recall_fscore_support(
        hard_targets,
        hard_preds,
        average="binary",
        zero_division=0,
    )

    try:
        auc = roc_auc_score(hard_targets, pred_prob)
    except ValueError:
        auc = np.nan

    # =====================================================
    # Compare binary predictions against Likert distributions
    # =====================================================
    all_distribution_targets = _as_numpy(all_distribution_targets)
    if all_distribution_targets.shape[0] != pred_prob.shape[0]:
        raise ValueError(
            "all_distribution_targets must have the same sample order and length "
            "as dataloader predictions"
        )

    _, C = all_distribution_targets.shape
    likert_classes = np.arange(C)
    soft_binary_targets = likert_to_binary(all_distribution_targets)[:, 1]
    brier = np.mean((pred_prob - soft_binary_targets) ** 2)
    pred_dist = binary_to_distribution(pred_prob, class_num=C)

    kl_mean, js_mean = compute_distribution_metrics(
        pred_dist,
        all_distribution_targets,
    )

    pred_cdf = np.cumsum(pred_dist, axis=1)
    target_cdf = np.cumsum(all_distribution_targets, axis=1)
    emd = np.mean(np.sum(np.abs(pred_cdf - target_cdf), axis=1))

    pred_mean = np.sum(pred_dist * likert_classes, axis=1)
    target_mean = np.sum(all_distribution_targets * likert_classes, axis=1)
    mean_mse = np.mean((pred_mean - target_mean) ** 2)
    mean_pearson = pearsonr(pred_mean, target_mean)[0]

    var_s = compute_var_spearman(pred_dist, all_distribution_targets)

    metrics = {
        "KL": kl_mean,
        "JS": js_mean,
        "EMD": emd,
        "Mean-MSE": mean_mse,
        "Mean-Pearson": mean_pearson,
        "Var-Spearman": var_s,
        "Brier": brier,
        "ECE": ece,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "AUC": auc,
    }

    return metrics, pred_prob
