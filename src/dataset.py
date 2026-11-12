"""Vocal fold image dataset.

Expected layout of ``data_path``::

    <data_path>/Normal/Normal_001_Ab.png, Normal_001_Ad.png, ...
    <data_path>/Mild/Mild_001_Ab.png, ...
    <data_path>/Moderate/...
    <data_path>/Severe/...

Subject ids have the form ``<Severity>_<nnn>``; ``_Ab`` is the abducted (open) image and ``_Ad`` the adducted
(closed) image. The paper uses adducted images only (``img_position_filter="Ad"``).

Labels are read from ``<label_dir>/<label_df_file>`` (default ``label_df.csv``), a table with one row per
subject: ``subject_id, rater_0, rater_1, ..., consensus``. Rater columns hold integer severity ratings
(0=Normal, 1=Mild, 2=Moderate, 3=Severe).

Label types produced by ``__getitem__``:

* ``severity``: the training target, whose form depends on the flags
  (hard class index / soft distribution / SORD distribution / ordinal 0-1 vector / soft ordinal vector).
* ``soft_severity``: the empirical rater distribution (always provided, used for evaluation).
* ``confidence``: the fraction of raters that chose the mode label (used for the uncertainty-weighted metrics).

Note: for hard labels the class index is taken from the subject id prefix (``Mild_001`` -> 1), which equals the
mode of the rater distribution for every subject in the dataset (ties were removed when the dataset was built).
"""
import os

import cv2
from hydra.utils import instantiate
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


SEVERITY_TO_ORDINAL = {"Normal": 0, "Mild": 1, "Moderate": 2, "Severe": 3}


class VocalFoldDataset(Dataset):
    def __init__(self, data_path, subject_ids, preprocessor, transforms_config, img_position_filter=None,
                 soft_labels=False, ordinal_labels=False, sord_labels=False, sord_dist_metric="absolute",
                 label_dir=None, label_df_file="label_df.csv"):
        self.data_path = data_path
        self.label_dir = label_dir if label_dir is not None else data_path
        self.file_paths = self.get_file_paths(subject_ids)
        self.preprocessor = preprocessor
        self.transforms_config = transforms_config
        self.transform = instantiate(transforms_config)
        self.img_position_filter = img_position_filter
        self.soft_labels = soft_labels
        self.ordinal_labels = ordinal_labels
        self.sord_labels = sord_labels
        assert not (self.soft_labels and self.sord_labels), "Soft labels and SORD labels are not currently supported"
        assert not (self.ordinal_labels and self.sord_labels), "Ordinal labels and SORD labels are not currently supported"
        self.sord_dist_metric = sord_dist_metric

        # filter the file paths if a filter is provided
        if self.img_position_filter is not None:
            self.file_paths = self.filter_image_paths(self.file_paths)

        # load the severity df
        self.severity_df = pd.read_csv(os.path.join(self.label_dir, label_df_file), index_col=0)
        self.rater_columns = [c for c in self.severity_df.columns if c.startswith("rater")]

    def get_files_for_subject(self, subject_id):
        """
        Helper function to construct file paths a given subject ID>
        """
        severity = subject_id.split("_")[0]
        folder = os.path.join(self.data_path, severity)
        file_pattern_1 = f"{subject_id}_Ab.png"
        file_pattern_2 = f"{subject_id}_Ad.png"
        return [os.path.join(folder, file_pattern_1), os.path.join(folder, file_pattern_2)]

    def get_file_paths(self, subject_ids):
        file_paths = []
        for subject_id in subject_ids:
            file_paths.extend(self.get_files_for_subject(subject_id))
        return file_paths

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        image_path = self.file_paths[idx]

        # load the image
        image = VocalFoldDataset.read_image(image_path)

        # get the severity label
        severity_label = self.get_severity_label(os.path.basename(image_path))

        # get the confidence in the severity label
        confidence = self.get_severity_label_confidence(os.path.basename(image_path))

        # get the soft severity label
        soft_severity_label = self.extract_severity_label_soft(os.path.basename(image_path))

        # preprocess the image
        image = self.preprocessor.preprocess_image(image, image_path)

        ex = {"image": image}
        ex = self.transform(**ex)

        ex["severity"] = severity_label
        ex["confidence"] = confidence
        ex["soft_severity"] = soft_severity_label
        ex["subject_id"] = self.subject_id_from_file_name(os.path.basename(image_path))
        return ex

    def filter_image_paths(self, file_paths):
        if self.img_position_filter is None:
            return file_paths
        else:
            return [fp for fp in file_paths if self.img_position_filter in os.path.basename(fp)]

    @staticmethod
    def read_image(file_path):
        image = cv2.imread(file_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    @staticmethod
    def subject_id_from_file_name(file_name):
        return "_".join(file_name.split("_")[:2])

    def get_severity_label(self, file_name):
        if self.soft_labels:
            severity_label = self.extract_severity_label_soft(file_name)
        else:
            severity_label = VocalFoldDataset.extract_severity_label(file_name)
            if self.sord_labels:
                severity_label = self.convert_to_sord(severity_label)

        if self.ordinal_labels:
            severity_label = self.convert_to_ordinal(severity_label)

        return severity_label

    def convert_to_sord(self, severity_label):
        """
        Convert the severity label to SORD.
        """
        # convert labels to one hot
        label_ranks = torch.arange(4)
        # get distance between each rank and the true label
        if self.sord_dist_metric == "absolute":
            sord_dist = - torch.abs(label_ranks - severity_label)
        elif self.sord_dist_metric == "squared":
            sord_dist = - (label_ranks - severity_label) ** 2
        else:
            raise ValueError(f"Invalid SORD distance: {self.sord_dist_metric}")
        # apply soft max to each row
        sord_dist = F.softmax(sord_dist.to(torch.float), dim=-1)
        return sord_dist

    def convert_to_ordinal(self, severity_label):
        """
        Convert the severity label to ordinal.
        """
        if self.soft_labels:
            return self.convert_to_ordinal_soft(severity_label)
        else:
            return self.convert_to_ordinal_hard(severity_label)

    def convert_to_ordinal_hard(self, severity_label):
        """
        Convert the severity label to ordinal.
        """
        ordinal_severity_label_tensor = torch.zeros(3, dtype=torch.float)
        if severity_label >= 1:
            ordinal_severity_label_tensor[0] = 1
        if severity_label >= 2:
            ordinal_severity_label_tensor[1] = 1
        if severity_label >= 3:
            ordinal_severity_label_tensor[2] = 1
        return ordinal_severity_label_tensor

    def convert_to_ordinal_soft(self, severity_label):
        """
        Convert the severity label to ordinal.
        """
        ordinal_severity_label_tensor = torch.zeros(3, dtype=torch.float)
        ordinal_severity_label_tensor[0] = torch.sum(severity_label[1:])
        ordinal_severity_label_tensor[1] = torch.sum(severity_label[2:])
        ordinal_severity_label_tensor[2] = torch.sum(severity_label[3:])
        return ordinal_severity_label_tensor

    def get_severity_label_confidence(self, image_path):
        # get the confidence in the severity label
        severity_probs = self.extract_severity_label_soft(os.path.basename(image_path))
        severity_hard = torch.argmax(severity_probs)
        confidence = severity_probs[severity_hard]
        return confidence

    def extract_severity_label_soft(self, file_name):
        """
        Extract the severity label from the label df.
        """
        subject_id = self.subject_id_from_file_name(file_name)
        annotator_ratings = self.severity_df.loc[subject_id][self.rater_columns].values
        severity_label_tensor = torch.zeros(4, dtype=torch.float)
        # fill in the ratings (by adding a count to the severity_label_tensor)
        for rating in annotator_ratings:
            severity_label_tensor[int(rating)] += 1
        # normalize the ratings
        severity_label_tensor = severity_label_tensor / severity_label_tensor.sum()
        return severity_label_tensor

    @staticmethod
    def extract_severity_label(file_name):
        """
        Extract the severity label from the filename.
        """
        # Extract severity from the filename
        severity = file_name.split('_')[0]
        severity_label = SEVERITY_TO_ORDINAL[severity]
        severity_label = torch.tensor(severity_label, dtype=torch.long)
        return severity_label
