"""Loss functions used for the experiments in the paper.

Mapping from the names used in the paper to the configuration here:

===========  ==================================================================================
Paper name   Loss / settings
===========  ==================================================================================
CE           ``MyCrossEntropyLoss`` with hard labels (``dataset.soft_labels=false``)
CE-Soft      ``MyCrossEntropyLoss`` with soft labels (``dataset.soft_labels=true``)
OR-CNN       ``OrdinalCrossEntropyLoss(corn=False, soft=False)``
OR-Soft      ``OrdinalCrossEntropyLoss(corn=False, soft=True)``  (proposed method, Eq. 2 in the paper)
CORAL        OR-CNN loss with ``model.coral=true`` (shared weights + per-task bias, see ``layers.py``)
CORAL-Soft   OR-Soft loss with ``model.coral=true``
CORN         ``OrdinalCrossEntropyLoss(corn=True, soft=False, normalize_per_task=False)``
SORD-AE/SE   ``MyCrossEntropyLoss`` on SORD-smoothed targets (``dataset.sord_labels=true``)
===========  ==================================================================================

The ordinal losses operate on K-1 = 3 binary sub-tasks (``normal vs. >= mild``, ``<= mild vs. >= moderate``,
``<= moderate vs. severe``). Targets for the sub-tasks are produced by ``dataset.VocalFoldDataset``:
hard targets are 0/1 indicators, soft targets are the empirical probability that the label exceeds the
rank (``p_i^{>k}`` in the paper).
"""
import torch
import torch.nn as nn


class MyCrossEntropyLoss(nn.Module):
    """Multi-class cross entropy. Works with class-index targets (hard labels) or probability
    vectors (soft labels / SORD labels), as ``torch.nn.CrossEntropyLoss`` does."""

    def __init__(self):
        super(MyCrossEntropyLoss, self).__init__()
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, outputs, labels):
        return self.loss_fn(outputs, labels)


class OrdinalCrossEntropyLoss(nn.Module):
    """Sum of binary cross entropy losses over the K-1 ordinal sub-tasks.

    Args:
        corn: use the CORN formulation (Shi et al., 2023): task k is trained only on examples whose label
            is at least rank k, and the model output for task k is the *conditional* probability.
        soft: use soft targets (OR-Soft / CORAL-Soft). The targets for task k are the empirical
            probabilities that the label exceeds rank k, which turns each term into a weighted BCE.
        normalize_per_task: if True, each task loss is divided by the number of examples used for that
            task and the three task losses are averaged. If False (``corn-gn`` / "global normalisation",
            the setting used for CORN in the paper), the summed task losses are divided by the total
            number of (example, task) pairs used.

    ``soft=True, corn=True`` is an experimental soft-CORN variant that was explored but is not
    reported in the paper.
    """

    def __init__(self, corn=False, soft=False, normalize_per_task=True):
        super(OrdinalCrossEntropyLoss, self).__init__()
        self.corn = corn
        self.soft = soft
        self.soft_corn = soft and corn
        self.normalize_per_task = normalize_per_task
        self.mild_loss_fn = nn.BCEWithLogitsLoss(reduction='sum') if not self.soft_corn else nn.CrossEntropyLoss(reduction='sum')
        self.moderate_loss_fn = nn.BCEWithLogitsLoss(reduction='sum') if not self.soft_corn else nn.CrossEntropyLoss(reduction='sum')
        self.severe_loss_fn = nn.BCEWithLogitsLoss(reduction='sum') if not self.soft_corn else nn.CrossEntropyLoss(reduction='sum')

    def get_standard_subsets(self, outputs, labels):
        outputs_mild = outputs[:, 0]
        outputs_moderate = outputs[:, 1]
        outputs_severe = outputs[:, 2]
        labels_mild = labels[:, 0]
        labels_moderate = labels[:, 1]
        labels_severe = labels[:, 2]
        return outputs_mild, outputs_moderate, outputs_severe, labels_mild, labels_moderate, labels_severe

    def get_corn_subsets(self, labels, outputs_moderate, labels_moderate, outputs_severe, labels_severe):
        # for moderate task, use only examples with label >= mild
        mask = labels[:, 0] > 0
        outputs_moderate = outputs_moderate[mask]
        labels_moderate = labels_moderate[mask]
        # for severe task, use only examples with label >= moderate
        mask = labels[:, 1] > 0
        outputs_severe = outputs_severe[mask]
        labels_severe = labels_severe[mask]
        return outputs_moderate, outputs_severe, labels_moderate, labels_severe

    def get_soft_corn_subsets(self, outputs_mild, outputs_moderate, outputs_severe, labels_mild, labels_moderate, labels_severe):
        # note: labels mild correspond to the probality that the example is at least mild
        prob_normal = 1 - labels_mild
        mild_weights = torch.stack([prob_normal, labels_mild], dim=1)
        mild_preds = torch.stack([torch.zeros_like(outputs_mild), outputs_mild], dim=1)
        prob_mild = labels_mild - labels_moderate
        moderate_weights = torch.stack([prob_mild, labels_moderate], dim=1)
        moderate_preds = torch.stack([torch.zeros_like(outputs_moderate), outputs_moderate], dim=1)
        prob_moderate = labels_moderate - labels_severe
        severe_weights = torch.stack([prob_moderate, labels_severe], dim=1)
        severe_preds = torch.stack([torch.zeros_like(outputs_severe), outputs_severe], dim=1)
        return mild_preds, moderate_preds, severe_preds, mild_weights, moderate_weights, severe_weights

    def get_data_subsets(self, outputs, labels):
        outputs_mild, outputs_moderate, outputs_severe, labels_mild, labels_moderate, labels_severe = self.get_standard_subsets(outputs, labels)
        if self.corn:
            if self.soft:
                outputs_mild, outputs_moderate, outputs_severe, labels_mild, labels_moderate, labels_severe = self.get_soft_corn_subsets(outputs_mild, outputs_moderate, outputs_severe, labels_mild, labels_moderate, labels_severe)
            else:
                outputs_moderate, outputs_severe, labels_moderate, labels_severe = self.get_corn_subsets(labels, outputs_moderate, labels_moderate, outputs_severe, labels_severe)
        return outputs_mild, outputs_moderate, outputs_severe, labels_mild, labels_moderate, labels_severe

    def forward(self, outputs, labels):
        outputs_mild, outputs_moderate, outputs_severe, labels_mild, labels_moderate, labels_severe = self.get_data_subsets(outputs, labels)
        loss_mild = self.mild_loss_fn(outputs_mild, labels_mild)
        loss_moderate = self.moderate_loss_fn(outputs_moderate, labels_moderate)
        loss_severe = self.severe_loss_fn(outputs_severe, labels_severe)
        div_by = 3
        if self.soft_corn:
            # divide loss by effective weight
            mild_size = torch.sum(labels_mild)
            moderate_size = torch.sum(labels_moderate)
            severe_size = torch.sum(labels_severe)
            if self.normalize_per_task:
                loss_mild /= mild_size if mild_size > 0 else 1
                loss_moderate /= moderate_size if moderate_size > 0 else 1
                loss_severe /= severe_size if severe_size > 0 else 1
            else:
                div_by = mild_size + moderate_size + severe_size
        else:
            if self.normalize_per_task:
                # divide loss by batch size
                loss_mild /= outputs_mild.shape[0]
                loss_moderate /= outputs_moderate.shape[0]
                loss_severe /= outputs_severe.shape[0]
            else:
                div_by = outputs_mild.shape[0] + outputs_moderate.shape[0] + outputs_severe.shape[0]
        return (loss_mild + loss_moderate + loss_severe) / div_by
