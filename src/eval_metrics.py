"""Metrics computed during training (per epoch, on the train and validation sets) and model selection.

Naming: metrics with the ``_soft`` suffix are the *uncertainty-weighted* (UW) variants described in
Section 5.3 of the paper (each example is weighted by the fraction of raters that chose the mode label).
``MAE_soft`` is the model-selection metric used in the paper ("MAE (UW)" on the validation set).

For the ordinal methods the hard prediction is the number of sub-task logits above 0 (OR-CNN / CORAL) or the
number of unconditional threshold probabilities above 0.5 (CORN), following the original methods. Multi-class
probabilities for ordinal models are obtained by differencing the (unconditional) threshold probabilities.
"""
import os

import numpy as np
import torch
import torch.nn as nn


def sigmoid(z):
    return 1/(1 + np.exp(-z))


class BestModelTracker:
    """Keeps the model state with the best validation value of ``model_select_metric`` seen so far."""

    LOWER_IS_BETTER = {"loss", "cross_entropy", "wasserstein1", "MAE", "MAE_soft", "RMSE", "RMSE_soft"}
    HIGHER_IS_BETTER = {"accuracy", "accuracy_soft", "F1", "F1_soft", "QWK", "QWK_soft", "LWK", "LWK_soft"}
    TRACKED = ["loss", "cross_entropy", "wasserstein1", "accuracy", "accuracy_soft", "f1", "f1_soft", "mae", "mae_soft",
               "rmse", "rmse_soft", "qwk", "qwk_soft", "lwk", "lwk_soft"]

    def __init__(self, model_select_metric, model_save_path):
        if model_select_metric not in self.LOWER_IS_BETTER | self.HIGHER_IS_BETTER:
            raise ValueError(f"Unknown model selection metric: {model_select_metric}")
        self.model_select_metric = model_select_metric
        self.lower_is_better = model_select_metric in self.LOWER_IS_BETTER
        self.best_val = float('inf') if self.lower_is_better else float('-inf')
        self.best_epoch = 0
        self.best_val_metrics = {}
        self.best_train_metrics = {}
        self.model_save_path = model_save_path
        self.best_model_path = None

    def get_best_model_state(self):
        if self.best_model_path is not None:
            return torch.load(self.best_model_path)
        else:
            return None

    @staticmethod
    def _snapshot(loss, metrics):
        snap = {"loss": loss}
        for name in ["cross_entropy", "wasserstein1", "accuracy", "accuracy_soft", "F1", "F1_soft", "MAE", "MAE_soft",
                     "RMSE", "RMSE_soft", "QWK", "QWK_soft", "LWK", "LWK_soft"]:
            v = metrics.metrics[name]
            snap[name.lower()] = float(v)
        return snap

    def _current_value(self, val_loss, val_metrics):
        if self.model_select_metric == "loss":
            return val_loss
        return float(val_metrics.metrics[self.model_select_metric])

    def update_best_model(self, val_loss, val_metrics, train_loss, train_metrics, epoch, model_state):
        self.best_val = self._current_value(val_loss, val_metrics)
        self.best_val_metrics = self._snapshot(val_loss, val_metrics)
        self.best_train_metrics = self._snapshot(train_loss, train_metrics)
        self.best_epoch = epoch
        model_save_name = f"{self.model_select_metric}_best_model.pth"
        self.best_model_path = os.path.join(self.model_save_path, model_save_name)
        torch.save(model_state, self.best_model_path)

    def maybe_update_best_model(self, val_loss, val_metrics, train_loss, train_metrics, epoch, model_state):
        value = self._current_value(val_loss, val_metrics)
        best_so_far = value < self.best_val if self.lower_is_better else value > self.best_val
        if best_so_far:
            self.update_best_model(val_loss, val_metrics, train_loss, train_metrics, epoch, model_state)

    def print_best_model_val_metrics(self):
        print(f"Validation Results for Model Selected with {self.model_select_metric}:")
        for k, v in self.best_val_metrics.items():
            print(f"Best Validation {k}: {v:.4f}")
        print(f"Best Validation Epoch: {self.best_epoch}")

    def summary_dict(self):
        """Flat dict of the train/val metrics at the selected epoch (same keys as logged to wandb in the paper runs)."""
        d = {}
        for k, v in self.best_val_metrics.items():
            d[f"{self.model_select_metric}_select_val_{k}"] = v
        for k, v in self.best_train_metrics.items():
            d[f"{self.model_select_metric}_select_train_{k}"] = v
        d[f"{self.model_select_metric}_select_val_epoch"] = self.best_epoch
        if self.best_model_path is not None:
            d[f"{self.model_select_metric}_select_best_model_path"] = os.path.join(os.getcwd(), self.best_model_path)
        return d

    def log_best_model_metrics(self, wandb_run):
        for k, v in self.summary_dict().items():
            wandb_run.summary[k] = v


class EvalMetrics:
    def __init__(self, label_dim, device, dataset_len, batch_size, soft_labels=False, ordinal_labels=False,
                 sord_labels=False, corn=False, save_preds=False):
        """
        Args:
            label_dim: dimensionality of the model output / training target (4 for multi-class, 3 for ordinal)
            dataset_len, batch_size: used to pre-allocate arrays for saved predictions
            soft_labels / ordinal_labels / sord_labels / corn: how to interpret outputs and targets
            save_preds: keep item-level raw outputs, targets and confidences (``severity_preds`` etc.)
        """
        self.label_dim = label_dim
        self.device = device
        self.ordinal_labels = ordinal_labels
        self.sord_labels = sord_labels
        self.corn = corn
        self.n_classes = self.label_dim if not self.ordinal_labels else (self.label_dim + 1)
        self.dataset_len = dataset_len
        self.batch_size = batch_size
        self.soft_labels = soft_labels
        assert not (self.soft_labels and self.sord_labels), "Soft labels and SORD labels are not currently supported"
        assert not (self.ordinal_labels and self.sord_labels), "Ordinal labels and SORD labels are not currently supported"
        self.save_preds = save_preds
        self.cross_entropy = nn.CrossEntropyLoss().to(device)
        self.metrics = {
            "correct_count_hard": 0,
            "correct_count_soft": 0,
            "total_count_soft": 0,
            "accuracy": 0,
            "accuracy_soft": 0,
            "cross_entropy": 0,
            "wasserstein1": 0,
            "CM": torch.zeros((self.n_classes, self.n_classes), dtype=torch.float, device=device),
            "CM_soft": torch.zeros((self.n_classes, self.n_classes), dtype=torch.float, device=device),
            "TP": torch.zeros(self.n_classes, dtype=torch.float, device=device),
            "FP": torch.zeros(self.n_classes, dtype=torch.float, device=device),
            "FN": torch.zeros(self.n_classes, dtype=torch.float, device=device),
            "TN": torch.zeros(self.n_classes, dtype=torch.float, device=device),
            "TP_soft": torch.zeros(self.n_classes, dtype=torch.float, device=device),
            "FP_soft": torch.zeros(self.n_classes, dtype=torch.float, device=device),
            "FN_soft": torch.zeros(self.n_classes, dtype=torch.float, device=device),
            "TN_soft": torch.zeros(self.n_classes, dtype=torch.float, device=device),
            "MAE": 0,
            "RMSE": 0,
            "MAE_soft": 0,
            "RMSE_soft": 0,
            "severity_preds": np.zeros((dataset_len, self.label_dim)),
            "severity_labels": np.zeros((dataset_len, self.label_dim)) if (self.soft_labels or self.ordinal_labels or self.sord_labels) else np.zeros(dataset_len),
            "severity_confidences": np.zeros(dataset_len),
            "subject_ids": [None] * dataset_len,
        }
        self.metrics_to_log = ["accuracy", "accuracy_soft", "cross_entropy", "wasserstein1", "F1", "F1_soft", "MAE", "RMSE", "MAE_soft", "RMSE_soft", "CM", "CM_soft", "QWK", "QWK_soft", "LWK", "LWK_soft"]

    def print_metrics(self, metric_type):
        m = self.metrics
        print(f"{metric_type} -- Acc: {m['accuracy']:.4f}, Acc Soft: {m['accuracy_soft']:.4f}, CE: {m['cross_entropy']:.4f}, "
              f"Wasserstein1: {m['wasserstein1']:.4f}, F1: {m['F1']:.4f}, F1 Soft: {m['F1_soft']:.4f}, MAE: {m['MAE']:.4f}, "
              f"RMSE: {m['RMSE']:.4f}, MAE Soft: {m['MAE_soft']:.4f}, RMSE Soft: {m['RMSE_soft']:.4f}, QWK: {m['QWK']:.4f}, "
              f"QWK Soft: {m['QWK_soft']:.4f}, LWK: {m['LWK']:.4f}, LWK Soft: {m['LWK_soft']:.4f}")

    def compute_metrics_epoch(self):
        self.metrics["accuracy"] = self.metrics["correct_count_hard"] / self.dataset_len
        self.metrics["cross_entropy"] = self.metrics["cross_entropy"] / self.dataset_len
        self.metrics["wasserstein1"] = self.metrics["wasserstein1"] / self.dataset_len
        self.metrics["CM"] = self.metrics["CM"] / self.dataset_len
        self.metrics["QWK"] = self.compute_weighted_kappa(self.metrics["CM"], weights='quadratic')
        self.metrics["LWK"] = self.compute_weighted_kappa(self.metrics["CM"], weights='linear')
        self.metrics["MAE"] = self.metrics["MAE"] / self.dataset_len
        self.metrics["RMSE"] = np.sqrt(self.metrics["RMSE"] / self.dataset_len)
        self.metrics["F1"] = torch.mean(2 * self.metrics["TP"] / (2 * self.metrics["TP"] + self.metrics["FP"] + self.metrics["FN"]))
        self.metrics["accuracy_soft"] = self.metrics["correct_count_soft"] / self.metrics["total_count_soft"]
        self.metrics["CM_soft"] = self.metrics["CM_soft"] / self.metrics["total_count_soft"]
        self.metrics["QWK_soft"] = self.compute_weighted_kappa(self.metrics["CM_soft"], weights='quadratic')
        self.metrics["LWK_soft"] = self.compute_weighted_kappa(self.metrics["CM_soft"], weights='linear')
        self.metrics["MAE_soft"] = self.metrics["MAE_soft"] / self.metrics["total_count_soft"]
        self.metrics["RMSE_soft"] = np.sqrt(self.metrics["RMSE_soft"] / self.metrics["total_count_soft"])
        recall_soft = self.metrics["TP_soft"] / (self.metrics["TP_soft"] + self.metrics["FN_soft"])
        precision_soft = self.metrics["TP_soft"] / (self.metrics["TP_soft"] + self.metrics["FP_soft"])
        f1_soft = 2 * precision_soft * recall_soft / (precision_soft + recall_soft)
        f1_soft = torch.where(torch.isnan(f1_soft), torch.zeros_like(f1_soft), f1_soft)
        self.metrics["F1_soft"] = torch.mean(f1_soft)

    def get_ordinal_severity_probs_from_corn(self, pred_severity):
        if isinstance(pred_severity, torch.Tensor):
            pred_severity_probs = torch.sigmoid(pred_severity)
            ordinal_severity_probs = torch.zeros((pred_severity_probs.shape[0], 3), dtype=torch.float, device=pred_severity_probs.device)
        else:
            pred_severity_probs = sigmoid(pred_severity)
            ordinal_severity_probs = np.zeros((pred_severity_probs.shape[0], 3))
        ordinal_severity_probs[:, 0] = pred_severity_probs[:, 0]
        ordinal_severity_probs[:, 1] = pred_severity_probs[:, 0] * pred_severity_probs[:, 1]
        ordinal_severity_probs[:, 2] = pred_severity_probs[:, 0] * pred_severity_probs[:, 1] * pred_severity_probs[:, 2]
        return ordinal_severity_probs

    def get_pred_severity_hard(self, pred_severity):
        _, pred_severity_hard = torch.max(pred_severity, 1)
        if self.ordinal_labels:
            if self.corn:
                pred_severity_probs = self.get_ordinal_severity_probs_from_corn(pred_severity)
                pred_severity_hard = torch.sum((pred_severity_probs > 0.5), 1)
            else:
                pred_severity_hard = torch.sum((pred_severity > 0), 1)
        return pred_severity_hard

    def get_pred_severity_hard_np(self, pred_severity):
        pred_severity_hard = np.argmax(pred_severity, 1)
        if self.ordinal_labels:
            if self.corn:
                pred_severity_probs = self.get_ordinal_severity_probs_from_corn(pred_severity)
                pred_severity_hard = np.sum(pred_severity_probs > 0.5, 1)
            else:
                pred_severity_hard = np.sum(pred_severity > 0, 1)
        return pred_severity_hard

    def get_mc_severity_probs_from_ordinal(self, ordinal_severity_probs):
        n = len(ordinal_severity_probs)
        if isinstance(ordinal_severity_probs, torch.Tensor):
            mc_severity_probs = torch.zeros((n, self.n_classes), dtype=torch.float, device=ordinal_severity_probs.device)
        else:
            mc_severity_probs = np.zeros((n, self.n_classes))
        mc_severity_probs[:, 0] = 1 - ordinal_severity_probs[:, 0]
        mc_severity_probs[:, 1] = ordinal_severity_probs[:, 0] - ordinal_severity_probs[:, 1]
        mc_severity_probs[:, 2] = ordinal_severity_probs[:, 1] - ordinal_severity_probs[:, 2]
        mc_severity_probs[:, 3] = ordinal_severity_probs[:, 2]
        return mc_severity_probs

    def get_true_severity_hard(self, true_severity):
        true_severity_hard = true_severity
        if self.soft_labels or self.sord_labels:
            true_severity_probs = true_severity
            if self.ordinal_labels:
                true_severity_probs = self.get_mc_severity_probs_from_ordinal(true_severity)
            _, true_severity_hard = torch.max(true_severity_probs, 1)
        elif self.ordinal_labels:
            true_severity_hard = torch.sum(true_severity, 1)
        return true_severity_hard

    def get_true_severity_hard_np(self, true_severity):
        true_severity_hard = true_severity
        if self.soft_labels or self.sord_labels:
            true_severity_probs = true_severity
            if self.ordinal_labels:
                true_severity_probs = self.get_mc_severity_probs_from_ordinal(true_severity)
            true_severity_hard = np.argmax(true_severity_probs, 1)
        elif self.ordinal_labels:
            true_severity_hard = np.sum(true_severity, 1)
        return true_severity_hard

    def get_pred_severity_mc_logits_and_probs(self, pred_severity):
        pred_severity_mc_logits = pred_severity
        pred_severity_mc_probs = torch.softmax(pred_severity_mc_logits, dim=-1)
        if self.ordinal_labels:
            if self.corn:
                pred_severity_probs = self.get_ordinal_severity_probs_from_corn(pred_severity)
            else:
                pred_severity_probs = torch.sigmoid(pred_severity)
            pred_severity_mc_probs = self.get_mc_severity_probs_from_ordinal(pred_severity_probs)
            pred_severity_mc_logits = torch.log(pred_severity_mc_probs + 1e-8) # epsilon for stability
        return pred_severity_mc_logits, pred_severity_mc_probs

    def compute_metrics_batch(self, pred_severity, true_severity, label_confidence, label_dist, batch_idx, subject_ids=None):
        """
        Args:
            pred_severity: raw model outputs (logits), shape (B, label_dim)
            true_severity: training targets in the format matching the loss, shape (B,) or (B, label_dim)
            label_confidence: fraction of raters agreeing with the mode label, shape (B,)
            label_dist: empirical rater distribution over the K classes, shape (B, K)
            batch_idx: index of the batch (used to place saved predictions)
        """
        start_idx = batch_idx * self.batch_size
        _batch_size = pred_severity.shape[0]

        # get hard version of predictions and targets
        pred_severity_hard = self.get_pred_severity_hard(pred_severity)
        true_severity_hard = self.get_true_severity_hard(true_severity)

        # get mc version of predictions and targets
        pred_severity_mc_logits, pred_severity_mc_probs = self.get_pred_severity_mc_logits_and_probs(pred_severity)

        # compute hard metrics
        self.metrics["correct_count_hard"] += self.count_correct_pred(pred_severity_hard, true_severity_hard)
        self.metrics["cross_entropy"] += self.cross_entropy(pred_severity_mc_logits, label_dist).item() * _batch_size
        self.metrics["wasserstein1"] += self.wasserstein1_ordinal_torch(pred_severity_mc_probs, label_dist)
        self.metrics["CM"] += self.compute_cm(pred_severity_hard, true_severity_hard)
        self.metrics["MAE"] += self.compute_absolute_error(pred_severity_hard, true_severity_hard)
        self.metrics["RMSE"] += self.compute_squared_error(pred_severity_hard, true_severity_hard)
        self.metrics["TP"] += CMMetric("tp", self.n_classes, self.device)(pred_severity_hard, true_severity_hard)
        self.metrics["FP"] += CMMetric("fp", self.n_classes, self.device)(pred_severity_hard, true_severity_hard)
        self.metrics["FN"] += CMMetric("fn", self.n_classes, self.device)(pred_severity_hard, true_severity_hard)
        self.metrics["TN"] += CMMetric("tn", self.n_classes, self.device)(pred_severity_hard, true_severity_hard)

        # compute soft (uncertainty-weighted) metrics
        self.metrics["total_count_soft"] += label_confidence.sum().item()
        self.metrics["correct_count_soft"] += self.compute_soft_metric(pred_severity_hard, true_severity_hard, label_confidence, self.count_correct_pred).item()
        self.metrics["CM_soft"] += self.compute_soft_metric(pred_severity_hard, true_severity_hard, label_confidence, self.compute_cm)
        self.metrics["MAE_soft"] += self.compute_soft_metric(pred_severity_hard, true_severity_hard, label_confidence, self.compute_absolute_error).item()
        self.metrics["RMSE_soft"] += self.compute_soft_metric(pred_severity_hard, true_severity_hard, label_confidence, self.compute_squared_error).item()
        self.metrics["TP_soft"] += self.compute_soft_metric(pred_severity_hard, true_severity_hard, label_confidence, CMMetric("tp", self.n_classes, self.device))
        self.metrics["FP_soft"] += self.compute_soft_metric(pred_severity_hard, true_severity_hard, label_confidence, CMMetric("fp", self.n_classes, self.device))
        self.metrics["FN_soft"] += self.compute_soft_metric(pred_severity_hard, true_severity_hard, label_confidence, CMMetric("fn", self.n_classes, self.device))
        self.metrics["TN_soft"] += self.compute_soft_metric(pred_severity_hard, true_severity_hard, label_confidence, CMMetric("tn", self.n_classes, self.device))

        # save item-level predictions and targets
        if self.save_preds:
            self.metrics["severity_preds"][start_idx:start_idx+self.batch_size] = pred_severity.cpu().numpy()
            self.metrics["severity_labels"][start_idx:start_idx+self.batch_size] = true_severity.cpu().numpy()
            self.metrics["severity_confidences"][start_idx:start_idx+self.batch_size] = label_confidence.cpu().numpy()
            if subject_ids is not None:
                self.metrics["subject_ids"][start_idx:start_idx+_batch_size] = list(subject_ids)

    def compute_weighted_kappa(self, cm, weights='quadratic'):
        n_classes = cm.shape[0]
        sum0 = torch.sum(cm, dim=0)
        sum1 = torch.sum(cm, dim=1)
        # get expected confusion matrix
        expected = torch.outer(sum0, sum1) / torch.sum(sum0)
        # get quadratic weight matrix
        w_mat = torch.zeros([n_classes, n_classes], device=cm.device)
        w_mat += torch.arange(n_classes, device=cm.device)
        if weights == 'quadratic':
            w_mat = (w_mat - w_mat.T) ** 2
        elif weights == 'linear':
            w_mat = torch.abs(w_mat - w_mat.T)
        else:
            raise ValueError(f"Invalid weights: {weights}")
        # get kappa
        k = torch.sum(w_mat * cm) / torch.sum(w_mat * expected)
        return float(1 - k)

    def wasserstein1_ordinal_torch(self, p, q, reduce=True):
        dists = (torch.cumsum(p, dim=-1) - torch.cumsum(q, dim=-1)).abs().sum(dim=-1)
        if reduce:
            return dists.sum().item()
        return dists

    def compute_absolute_error(self, pred_severity_hard, true_severity_hard, reduce=True):
        ae = (pred_severity_hard - true_severity_hard).abs()
        if reduce:
            return ae.sum().item()
        return ae

    def compute_squared_error(self, pred_severity_hard, true_severity_hard, reduce=True):
        se = (pred_severity_hard - true_severity_hard) ** 2
        if reduce:
            return se.sum().item()
        return se

    def count_correct_pred(self, pred_severity_hard, true_severity_hard, reduce=True):
        cp = (pred_severity_hard == true_severity_hard)
        if reduce:
            return cp.sum().item()
        return cp

    def compute_soft_metric(self, pred_severity_hard, true_severity_hard, label_confidence, metric_fn):
        metric_vals = metric_fn(pred_severity_hard, true_severity_hard, reduce=False)
        weight_shape = [metric_vals.shape[0]] + [1] * (metric_vals.ndim - 1)
        metric_val = (metric_vals * label_confidence.view(weight_shape)).sum(axis=0)
        return metric_val

    def compute_cm(self, pred_severity_hard, true_severity_hard, reduce=True):
        cm = torch.zeros((pred_severity_hard.shape[0], self.n_classes, self.n_classes), dtype=torch.float, device=self.device)
        for i in range(self.n_classes):
            for j in range(self.n_classes):
                cm[:, i, j] = torch.logical_and(true_severity_hard == i, pred_severity_hard == j)
        if reduce:
            return cm.sum(dim=0)
        return cm


class CMMetric:
    def __init__(self, metric_name, n_classes, device):
        self.metric_name = metric_name
        self.n_classes = n_classes
        self.device = device
        if metric_name == "tp":
            self.metric_fn = self.is_tp
        elif metric_name == "fp":
            self.metric_fn = self.is_fp
        elif metric_name == "fn":
            self.metric_fn = self.is_fn
        elif metric_name == "tn":
            self.metric_fn = self.is_tn

    def __call__(self, pred_severity_hard, true_severity_hard, reduce=True):
        counts = torch.zeros((pred_severity_hard.shape[0], self.n_classes), dtype=torch.float, device=self.device)
        for i in range(self.n_classes):
            counts[:, i] = self.metric_fn(pred_severity_hard, true_severity_hard, i)
        if reduce:
            return counts.sum(dim=0)
        return counts

    def is_tp(self, pred_severity_hard, true_severity_hard, i):
        return torch.logical_and(true_severity_hard == i, pred_severity_hard == i)

    def is_fp(self, pred_severity_hard, true_severity_hard, i):
        return torch.logical_and(true_severity_hard != i, pred_severity_hard == i)

    def is_fn(self, pred_severity_hard, true_severity_hard, i):
        return torch.logical_and(true_severity_hard == i, pred_severity_hard != i)

    def is_tn(self, pred_severity_hard, true_severity_hard, i):
        return torch.logical_and(true_severity_hard != i, pred_severity_hard != i)
