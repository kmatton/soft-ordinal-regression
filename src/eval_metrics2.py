"""Offline evaluation metrics used to produce the tables and figures in the paper.

This module scores a set of *ensembled* raw model outputs for one test fold (see ``analysis/paper_results.py``)
and adds the metrics that are not computed during training: any-rater accuracy, Brier score, TVD,
coverage error, AUROC, Spearman correlation, calibration curves / ECE, and risk-coverage curves / AURC.

It extends ``eval_metrics.EvalMetrics`` (same conventions for hard predictions and multi-class probabilities)
and is kept as a separate class because it was a separate file (``eval_metrics2.py``) in the original code.
"""
import numpy as np
from sklearn.metrics import auc
import ot
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import SpearmanCorrCoef
from torchmetrics.classification import MulticlassAUROC

from eval_metrics import EvalMetrics as TrainEvalMetrics, CMMetric, sigmoid  # noqa: F401 (re-exported)


class EvalMetrics(TrainEvalMetrics):
    def __init__(self, label_dim, device, dataset_len, batch_size, soft_labels=False, ordinal_labels=False,
                 sord_labels=False, corn=False, save_preds=False):
        super().__init__(label_dim, device, dataset_len, batch_size, soft_labels, ordinal_labels, sord_labels, corn, save_preds)
        self.auc = MulticlassAUROC(num_classes=self.n_classes, average='macro').to(device)
        self.spearman = SpearmanCorrCoef().to(device)
        self.metrics.update({
            "correct_count_any": 0,
            "cross_entropy_hard": 0,
            "brier_score": 0,
            "brier_score_soft": 0,
            "TVD": 0,
            "ece": 0,
            "calibration_results": [],
            "error_rates": [],
            "uw_risks": [],
            "ar_risks": [],
            "mae_risks": [],
            "mae_uw_risks": [],
            "error_rate_auc": [],
            "uw_auc": [],
            "ar_auc": [],
            "mae_auc": [],
            "mae_uw_auc": [],
            "coverage_error": 0,
            "coverage_error_soft": 0,
            "OT_plan": torch.zeros((self.n_classes, self.n_classes), dtype=torch.float, device=device),
            "AUC": 0,
            "Spearman": 0,
            "Spearman_soft": 0,
        })

    def compute_metrics_epoch(self):
        super().compute_metrics_epoch()
        self.metrics["accuracy_any"] = self.metrics["correct_count_any"] / self.dataset_len
        self.metrics["cross_entropy_hard"] = self.metrics["cross_entropy_hard"] / self.dataset_len
        self.metrics["brier_score"] = self.metrics["brier_score"] / self.dataset_len
        self.metrics["brier_score_soft"] = self.metrics["brier_score_soft"] / self.dataset_len
        self.metrics["coverage_error"] = self.metrics["coverage_error"] / self.dataset_len
        self.metrics["coverage_error_soft"] = self.metrics["coverage_error_soft"] / self.dataset_len
        self.metrics["TVD"] = self.metrics["TVD"] / self.dataset_len
        self.metrics["ece"] = self.metrics["ece"] / self.dataset_len
        self.metrics["OT_plan"] = self.metrics["OT_plan"] / self.dataset_len

    def get_pred_severity_mc_logits_and_probs(self, pred_severity, correct_probs=False):
        pred_severity_mc_logits = pred_severity
        pred_severity_mc_probs = torch.softmax(pred_severity_mc_logits, dim=-1)
        if self.ordinal_labels:
            if self.corn:
                pred_severity_probs = self.get_ordinal_severity_probs_from_corn(pred_severity)
            else:
                pred_severity_probs = torch.sigmoid(pred_severity)
            pred_severity_mc_probs = self.get_mc_severity_probs_from_ordinal(pred_severity_probs)
            if correct_probs:
                # set negative probs to 0 (rank-inconsistent OR-CNN outputs can give negative class probabilities)
                pred_severity_mc_probs = torch.where(pred_severity_mc_probs < 0, torch.zeros_like(pred_severity_mc_probs), pred_severity_mc_probs)
            pred_severity_mc_logits = torch.log(pred_severity_mc_probs + 1e-8) # epsilon for stability
        return pred_severity_mc_logits, pred_severity_mc_probs

    def compute_calibration_metrics(self, pred_severity, label_dist):
        pred_severity_mc_logits, pred_severity_mc_probs = self.get_pred_severity_mc_logits_and_probs(pred_severity)
        cal_dict = self.confidence_reliability_soft_torch_simple(pred_severity_mc_probs, label_dist)
        ece = self.ece_from_curve_torch_simple(cal_dict)
        return cal_dict, ece

    def compute_metrics_batch(self, pred_severity, true_severity, label_confidence, label_dist, batch_idx, subject_ids=None):
        """Same arguments as ``eval_metrics.EvalMetrics.compute_metrics_batch``. AUROC, Spearman and the
        risk-coverage curves are only meaningful when the whole evaluation set is passed as a single batch,
        which is how the analysis scripts call this."""
        start_idx = batch_idx * self.batch_size
        _batch_size = pred_severity.shape[0]

        # get hard version of predictions and targets
        pred_severity_hard = self.get_pred_severity_hard(pred_severity)
        true_severity_hard = self.get_true_severity_hard(true_severity)

        # get mc version of predictions and targets
        pred_severity_mc_logits, pred_severity_mc_probs = self.get_pred_severity_mc_logits_and_probs(pred_severity)
        pred_severity_mc_logits_corrected, pred_severity_mc_probs_corrected = self.get_pred_severity_mc_logits_and_probs(pred_severity, correct_probs=True)

        # compute hard metrics
        self.metrics["correct_count_hard"] += self.count_correct_pred(pred_severity_hard, true_severity_hard)
        self.metrics["correct_count_any"] += self.count_correct_pred_any(pred_severity_hard, label_dist)
        self.metrics["cross_entropy"] += self.cross_entropy(pred_severity_mc_logits_corrected, label_dist).item() * _batch_size
        true_severity_hard_one_hot = F.one_hot(true_severity_hard.detach().to(torch.long), num_classes=self.n_classes)
        self.metrics["brier_score"] += self.compute_squared_error(pred_severity_mc_probs, true_severity_hard_one_hot)
        self.metrics["cross_entropy_hard"] += self.cross_entropy(pred_severity_mc_logits_corrected, true_severity_hard_one_hot.to(torch.float)).item() * _batch_size
        self.metrics["brier_score_soft"] += self.compute_squared_error(pred_severity_mc_probs, label_dist)
        self.metrics["TVD"] += self.compute_tvd(pred_severity_mc_probs, label_dist)
        self.metrics["coverage_error"] += self.compute_coverage_error(pred_severity_mc_probs, true_severity_hard)
        cal_dict, ece = self.compute_calibration_metrics(pred_severity, label_dist)
        self.metrics["ece"] += ece * _batch_size
        self.metrics["calibration_results"].append(cal_dict)
        error_rates, uw_risks, ar_risks, mae_risks, mae_uw_risks, error_rate_auc, uw_auc, ar_auc, mae_auc, mae_uw_auc, confs_sorted = self.get_risk_coverage(pred_severity_mc_probs, label_dist, pred_severity_hard, true_severity_hard, label_confidence)
        self.metrics["error_rates"] = error_rates
        self.metrics["uw_risks"] = uw_risks
        self.metrics["ar_risks"] = ar_risks
        self.metrics["mae_risks"] = mae_risks
        self.metrics["mae_uw_risks"] = mae_uw_risks
        self.metrics["error_rate_auc"] = error_rate_auc
        self.metrics["uw_auc"] = uw_auc
        self.metrics["ar_auc"] = ar_auc
        self.metrics["mae_auc"] = mae_auc
        self.metrics["mae_uw_auc"] = mae_uw_auc
        self.metrics["confs_sorted"] = confs_sorted
        self.metrics["wasserstein1"] += self.wasserstein1_ordinal_torch(pred_severity_mc_probs, label_dist)
        self.metrics["CM"] += self.compute_cm(pred_severity_hard, true_severity_hard)
        self.metrics["OT_plan"] += self.compute_ot_plan(pred_severity_mc_probs, label_dist)
        self.metrics["MAE"] += self.compute_absolute_error(pred_severity_hard, true_severity_hard)
        self.metrics["RMSE"] += self.compute_squared_error(pred_severity_hard, true_severity_hard)
        self.metrics["TP"] += CMMetric("tp", self.n_classes, self.device)(pred_severity_hard, true_severity_hard)
        self.metrics["FP"] += CMMetric("fp", self.n_classes, self.device)(pred_severity_hard, true_severity_hard)
        self.metrics["FN"] += CMMetric("fn", self.n_classes, self.device)(pred_severity_hard, true_severity_hard)
        self.metrics["TN"] += CMMetric("tn", self.n_classes, self.device)(pred_severity_hard, true_severity_hard)
        # note AUROC and Spearman are computed each batch, but we only really use them at the end of experiments
        # when we pass the whole evaluation dataset as the batch
        self.metrics["AUC"] += self.auc(pred_severity_mc_probs, true_severity_hard.to(torch.long))
        self.metrics["Spearman"] += self.spearman(pred_severity_hard.to(torch.float), true_severity_hard.to(torch.float))
        severity_values = torch.tensor([[0, 1, 2, 3]], device=pred_severity_mc_probs.device)
        expected_pred_severity = torch.sum(severity_values * pred_severity_mc_probs, dim=1)
        expected_true_severity = torch.sum(severity_values * label_dist, dim=1)
        self.metrics["Spearman_soft"] += self.spearman(expected_pred_severity, expected_true_severity)
        # compute uncertainty-weighted metrics
        self.metrics["total_count_soft"] += label_confidence.sum().item()
        self.metrics["correct_count_soft"] += self.compute_soft_metric(pred_severity_hard, true_severity_hard, label_confidence, self.count_correct_pred).item()
        self.metrics["coverage_error_soft"] += self.compute_soft_metric(pred_severity_mc_probs, true_severity_hard, label_confidence, self.compute_coverage_error)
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

    def compute_tvd(self, p, q, reduce=True):
        tvd = 0.5 * torch.sum(torch.abs(p - q), dim=1)
        if reduce:
            return tvd.sum().item()
        return tvd

    def compute_coverage_error(self, pred_severity_mc_probs, true_severity_hard, reduce=True):
        # 0-based rank per row (0 = best)
        ranks0 = torch.argsort(torch.argsort(pred_severity_mc_probs, dim=1, descending=True), dim=1)

        # rank of the true label for each example (0-based)
        r0 = ranks0.gather(1, true_severity_hard.to(torch.long).view(-1, 1)).squeeze(1)

        # coverage error is typically 1-based
        ce = r0 + 1

        if reduce:
            return ce.sum().item()
        return ce

    def count_correct_pred_any(self, pred_severity_hard, label_dist, reduce=True):
        # Ensure shape consistency
        pred_severity_hard = pred_severity_hard.view(-1)  # shape (N,)

        # Get a boolean mask where label distribution > 0
        label_support = label_dist > 0  # shape (N, 4)

        # For each example, check if the predicted class index has support
        matches = label_support[torch.arange(label_dist.size(0)), pred_severity_hard]

        if reduce:
            return matches.sum().item()
        return matches

    def compute_ot_plan(self, pred_severity_mc_probs, label_dist):
        pred_severity_mc_probs_npy = pred_severity_mc_probs.cpu().numpy()
        label_dist_npy = label_dist.cpu().numpy()
        C = np.abs(np.arange(self.n_classes)[:, None] - np.arange(self.n_classes)[None, :]).astype(float)
        F_ = np.zeros((self.n_classes, self.n_classes), float)
        for idx in range(pred_severity_mc_probs_npy.shape[0]):
            T = ot.emd(pred_severity_mc_probs_npy[idx], label_dist_npy[idx], C)   # optimal plan
            F_ += T
        return torch.tensor(F_, dtype=torch.float, device=self.device)

    def get_risk_coverage(self, pred_severity_mc_probs, label_dist, pred_severity_hard, true_severity_hard, label_confidence):
        """Risk-coverage curves (Section 5.3): examples are sorted by the confidence of the top prediction,
        and the risk (error rate etc.) is computed cumulatively over the ``n`` most confident examples."""
        # 1) Get argmax class & its confidence, then sort by confidence desc
        top = pred_severity_mc_probs.argmax(dim=1)                                        # (N,)
        conf = pred_severity_mc_probs.gather(1, top.unsqueeze(1)).squeeze(1)              # (N,)
        confs_sorted, sort_index = torch.sort(conf, descending=True)

        pred_sorted = top[sort_index].long()
        true_sorted = true_severity_hard[sort_index].long()
        w_sorted = label_confidence[sort_index].float()
        label_dist_sorted = label_dist[sort_index]                                             # (N, K)

        N = pred_sorted.numel()
        denom = torch.arange(1, N + 1, device=self.device, dtype=torch.float32)
        denom_cpu = denom.cpu().numpy()

        # Useful base signals
        correct = (pred_sorted == true_sorted).float()
        abs_err = (pred_sorted - true_sorted).abs().float()

        # "Any-rater correct": predicted class has nonzero probability in true distribution
        support = (label_dist_sorted > 0)                                                      # (N, K)
        correct_any = support[torch.arange(N, device=self.device), pred_sorted].float()

        # Weighted stuff
        w_cum = w_sorted.cumsum(0)

        # 2) Cumulative aggregations -> curves in O(N)
        error_rates = (1.0 - correct.cumsum(0) / denom).cpu().numpy()
        error_rate_auc = auc(denom_cpu / (N + 1), error_rates)

        ar_risks = (1.0 - correct_any.cumsum(0) / denom).cpu().numpy()
        ar_auc = auc(denom_cpu / (N + 1), ar_risks)

        uw_risks = (1.0 - (correct * w_sorted).cumsum(0) / w_cum).cpu().numpy()
        uw_auc = auc(denom_cpu / (N + 1), uw_risks)

        mae_risks = (abs_err.cumsum(0) / denom).cpu().numpy()
        mae_auc = auc(denom_cpu / (N + 1), mae_risks)

        mae_uw_risks = ((abs_err * w_sorted).cumsum(0) / w_cum).cpu().numpy()
        mae_uw_auc = auc(denom_cpu / (N + 1), mae_uw_risks)

        return error_rates, uw_risks, ar_risks, mae_risks, mae_uw_risks, error_rate_auc, uw_auc, ar_auc, mae_auc, mae_uw_auc, confs_sorted

    @torch.no_grad()
    def confidence_reliability_soft_torch_simple(
        self,
        p_pred,  # (N, K) predicted probabilities (rows sum to 1)
        y_true,  # (N, K) soft labels (rows sum to 1)
        num_bins = 10,
    ):
        """
        Calibration curve with soft labels: the "true" accuracy in a confidence bin is the mean soft-label
        probability of the predicted class (Section 5.3).

        Returns a dict with
        bin_centers (B,), bin_pred (B,), bin_true (B,), bin_count (B,)
        where:
        bin_pred[b] = mean predicted confidence in bin b
        bin_true[b] = mean *soft correctness* in bin b (mean y_true at argmax class)
        bin_count[b] = number of samples in bin b
        """
        assert p_pred.ndim == 2 and p_pred.shape == y_true.shape
        device = p_pred.device
        N, K = p_pred.shape

        # Argmax class and its confidence
        top = p_pred.argmax(dim=1)                                # (N,)
        conf = p_pred.gather(1, top.unsqueeze(1)).squeeze(1)      # (N,)
        actual = y_true.gather(1, top.unsqueeze(1)).squeeze(1)    # (N,)

        # Equal-width binning on [0,1]
        B = num_bins
        bin_ids = torch.clamp((conf * B).floor().long(), 0, B - 1)  # (N,)
        bin_count = torch.bincount(bin_ids, minlength=B)            # (B,)
        sum_conf  = torch.bincount(bin_ids, weights=conf,  minlength=B)
        sum_actual= torch.bincount(bin_ids, weights=actual, minlength=B)

        # Means per bin (NaN for empty bins)
        bin_pred = torch.full((B,), float('nan'), device=device, dtype=sum_conf.dtype)
        bin_true = torch.full((B,), float('nan'), device=device, dtype=sum_actual.dtype)
        nz = bin_count > 0
        bin_pred[nz] = sum_conf[nz] / bin_count[nz]
        bin_true[nz] = sum_actual[nz] / bin_count[nz]

        bin_centers = (torch.arange(B, device=device).float() + 0.5) / B

        cal_dict = {
            "bin_centers": bin_centers,
            "bin_pred": bin_pred,
            "bin_true": bin_true,
            "bin_count": bin_count.float(),
        }
        return cal_dict

    @torch.no_grad()
    def ece_from_curve_torch_simple(self, curve, norm="l1"):
        """Expected Calibration Error over non-empty bins (L1 or L2 gap)."""
        pred, true, cnt = curve["bin_pred"], curve["bin_true"], curve["bin_count"]
        mask = torch.isfinite(pred) & torch.isfinite(true) & (cnt > 0)
        if not torch.any(mask):
            return torch.tensor(float("nan"), device=pred.device)
        gap = (pred[mask] - true[mask]).abs() if norm == "l1" else (pred[mask] - true[mask]).pow(2)
        return (cnt[mask] * gap).sum() / cnt[mask].sum()
