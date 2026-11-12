"""Train and evaluate one model (one method, one test fold, one seed).

Usage (from the repository root)::

    python src/run_experiment.py -cn default_config_ordinal dataset.soft_labels=true \
        dataset.test_id_file=test_set_list_fold_1.json seed=0 experiment.name=ordinal-soft experiment.do_test=true

See ``scripts/`` for the exact commands used for every table in the paper and ``conf/`` for the
configuration groups (hydra). Outputs (hydra config, log, checkpoints, prediction CSVs and ``summary.json``)
are written to the hydra run directory (``outputs/`` or ``multirun/`` under the current working directory).
Logging to Weights & Biases is optional (``wandb_mode=disabled`` turns it off).
"""
import os
from copy import deepcopy
import json
import random

import torch
import numpy as np
import pandas as pd
import wandb
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from dataset import VocalFoldDataset
from eval_metrics import BestModelTracker, EvalMetrics
from models import ResNetModel, get_encoder_weights
from process_data import PreProcessor


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MODEL_SELECT_METRICS = ["cross_entropy", "accuracy", "accuracy_soft", "F1", "F1_soft", "MAE", "MAE_soft",
                                "RMSE", "RMSE_soft", "QWK", "QWK_soft", "LWK", "LWK_soft", "wasserstein1"]


def resolve_repo_path(path):
    """Paths in the configs may be given relative to the repository root."""
    if path is None:
        return None
    path = str(path)
    if os.path.isabs(path):
        return path
    return os.path.join(REPO_ROOT, path)


# =============================================================================
# Seed setting
# =============================================================================

def set_all_seeds(seed, deterministic=False):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        print("using GPU and setting seeds")
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU

    if deterministic:
        print("Setting deterministic mode")
        # Set environment variable for hash randomization
        os.environ['PYTHONHASHSEED'] = str(seed)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

        # Enable deterministic algorithms
        torch.use_deterministic_algorithms(True)
        # note: these lines are not compatible with ray, so to run in
        # determinstic mode need to comment back in the lines and not run with ray
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False


# =============================================================================
# Model / dataset factories
# =============================================================================

def get_model(model_config, num_classes):
    if "resnet" in model_config.model_name:
        model_weights = get_encoder_weights(model_config.model_name)
        return ResNetModel(model_weights, num_classes, model_config.retrain_all, model_config.coral)
    else:
        raise ValueError(f"Unknown model name: {model_config.model_name}")


def get_dataset(subject_ids, preprocessor, transforms_config, dataset_config, label_dir):
    return VocalFoldDataset(dataset_config.data_path, subject_ids, preprocessor, transforms_config,
                            dataset_config.img_position_filter, dataset_config.soft_labels, dataset_config.ordinal_labels,
                            dataset_config.get("sord_labels", False), dataset_config.get("sord_dist_metric", "absolute"),
                            label_dir=label_dir, label_df_file=dataset_config.label_df_file)


# =============================================================================
# Experiment class
# =============================================================================

class Experiment:
    """
    Trains one model and evaluates it on the validation set and (optionally) the held-out test fold.
    """

    def __init__(self, config):
        self.config = config
        self.seed = config.seed
        self.max_train_size = config.experiment.get("max_train_size", None)
        self.run_name = f"{self.config.experiment.name}_seed{self.seed}"
        self.dataset_config = config.dataset
        self.model_config = config.model
        self.transforms_config = config.transforms
        self.preprocessing_config = config.preprocessing
        self.loss_config = config.loss
        if self.dataset_config.ordinal_labels and self.dataset_config.soft_labels:
            self.loss_config.criterion.soft = True
        self.criterion = instantiate(self.loss_config.criterion)
        self.corn = False
        if self.dataset_config.ordinal_labels:
            self.corn = self.criterion.corn
        self.data_path = resolve_repo_path(self.dataset_config.data_path)
        self.label_dir = resolve_repo_path(self.dataset_config.get("label_dir", None)) or self.data_path
        self.num_classes = self.dataset_config.num_classes
        self.do_test = config.experiment.get("do_test", False)
        self.batch_size = config.experiment.batch_size
        self.max_epochs = config.experiment.max_epochs
        self.model_save_path = os.path.join(config.experiment.model_save_path, self.run_name)
        if not os.path.exists(self.model_save_path):
            os.makedirs(self.model_save_path)
        self.learning_rate = config.experiment.learning_rate
        self.val_ratio = config.experiment.val_ratio
        self.model_select_metrics = list(config.experiment.get("model_select_metrics", DEFAULT_MODEL_SELECT_METRICS))
        self.wandb_mode = config.get("wandb_mode", "online")
        self.log_wandb = self.wandb_mode != "disabled"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using device:", self.device)
        self.summary = {}

    def get_train_val_test_split(self):
        """
        Splits the data into train, validation, and test sets.
        """
        # load file with test ids
        with open(os.path.join(self.label_dir, self.dataset_config.test_id_file), 'r') as f:
            test_ids = json.load(f)

        # load label_df
        label_df = pd.read_csv(os.path.join(self.label_dir, self.dataset_config.label_df_file))

        # get df with only train/val ids
        train_val_df = label_df[~label_df["subject_id"].isin(test_ids)]

        # Stratified split
        train_ids, val_ids = train_test_split(
            train_val_df["subject_id"].tolist(),
            test_size=self.val_ratio,
            stratify=train_val_df["consensus"].tolist(),
            random_state=self.seed
        )

        # sample if max_train_size is set and train_ids is too long
        if self.max_train_size is not None and len(train_ids) > self.max_train_size:
            print(f"Sampling {self.max_train_size} train ids from {len(train_ids)}")
            train_ids = random.sample(train_ids, self.max_train_size)

        return train_ids, val_ids, test_ids

    def create_dataloaders(self, train_ids, val_ids, test_ids):
        """
        Creates PyTorch DataLoaders
        """
        preprocessor = PreProcessor(
            color_norm_config=self.preprocessing_config.color_normalization,
            crop_scheme=self.preprocessing_config.crop_scheme,
            ab_crop_width_fraction=self.preprocessing_config.get("ab_crop_width_fraction", 0.9),
            ad_crop_width_fraction=self.preprocessing_config.get("ad_crop_width_fraction", 0.7),
            target_size=self.preprocessing_config.target_size,
            fixed_aspect_ratio=self.preprocessing_config.fixed_aspect_ratio
            )

        # evaluation transforms: only the final ToTensor (and Normalize, if present)
        eval_transforms_config = deepcopy(self.transforms_config)
        eval_transforms_idx = -1
        if eval_transforms_config['transforms'][-2]['_target_'] == 'albumentations.Normalize':
            eval_transforms_idx = -2
        eval_transforms_config['transforms'] = eval_transforms_config['transforms'][eval_transforms_idx:]

        train_dataset = get_dataset(train_ids, preprocessor, self.transforms_config, self.dataset_config, self.label_dir)
        val_dataset = get_dataset(val_ids, preprocessor, eval_transforms_config, self.dataset_config, self.label_dir)
        test_dataset = get_dataset(test_ids, preprocessor, eval_transforms_config, self.dataset_config, self.label_dir)

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.dataset_config.num_workers)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.dataset_config.num_workers)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.dataset_config.num_workers)
        return train_loader, val_loader, test_loader

    def new_eval_metrics(self, dataset_len, save_preds=False):
        return EvalMetrics(
            self.num_classes,
            self.device,
            dataset_len,
            self.batch_size,
            self.dataset_config.soft_labels,
            self.dataset_config.ordinal_labels,
            self.dataset_config.get("sord_labels", False),
            self.corn,
            save_preds=save_preds)

    def train_model(self, model, train_loader, val_loader, optimizer):
        """
        Training loop. Logs metrics (optionally to wandb) and keeps the best model for each selection metric.
        """
        best_model_trackers = [BestModelTracker(metric, self.model_save_path) for metric in self.model_select_metrics]

        for epoch in range(self.max_epochs):

            model.train()
            train_loss = 0.0
            train_metrics = self.new_eval_metrics(len(train_loader.dataset))
            for batch_idx, batch in enumerate(train_loader):
                input, target = batch["image"].to(self.device), batch["severity"].to(self.device)
                label_confidence = batch["confidence"].to(self.device)
                soft_severity = batch["soft_severity"].to(self.device)
                optimizer.zero_grad()
                output = model(input)
                loss = self.criterion(output, target)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(input)
                with torch.no_grad():
                    train_metrics.compute_metrics_batch(output, target, label_confidence, soft_severity, batch_idx)
            train_loss /= len(train_loader.dataset)
            train_metrics.compute_metrics_epoch()

            # Validation
            model.eval()
            val_loss = 0.0
            val_metrics = self.new_eval_metrics(len(val_loader.dataset))
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    input, target = batch["image"].to(self.device), batch["severity"].to(self.device)
                    label_confidence = batch["confidence"].to(self.device)
                    soft_severity = batch["soft_severity"].to(self.device)
                    output = model(input)
                    loss = self.criterion(output, target)
                    val_loss += loss.item() * len(input)
                    val_metrics.compute_metrics_batch(output, target, label_confidence, soft_severity, batch_idx)
            val_loss /= len(val_loader.dataset)
            val_metrics.compute_metrics_epoch()

            # print metrics
            print(f"Epoch [{epoch+1}/{self.max_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            train_metrics.print_metrics("Train")
            val_metrics.print_metrics("Val")

            # log metrics to wandb
            if self.log_wandb:
                train_metrics_to_log = {f"train_{metric}": train_metrics.metrics[metric] for metric in train_metrics.metrics_to_log}
                val_metrics_to_log = {f"val_{metric}": val_metrics.metrics[metric] for metric in val_metrics.metrics_to_log}
                metrics_dict = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    **train_metrics_to_log,
                    **val_metrics_to_log
                }
                wandb.log(metrics_dict)

            # track model with best performance so far
            for tracker in best_model_trackers:
                tracker.maybe_update_best_model(val_loss, val_metrics, train_loss, train_metrics, epoch, model.state_dict())

        return model, best_model_trackers

    def evaluate_model(self, model, eval_loader, eval_type):
        """
        Evaluates the model and saves item-level predictions to ``predictions/<eval_type>.csv``.
        """
        model.eval()
        eval_loss = 0.0
        eval_metrics = self.new_eval_metrics(len(eval_loader.dataset), save_preds=True)
        with torch.no_grad():
            for batch_idx, batch in enumerate(eval_loader):
                input, target = batch["image"].to(self.device), batch["severity"].to(self.device)
                label_confidence = batch["confidence"].to(self.device)
                soft_severity = batch["soft_severity"].to(self.device)
                output = model(input)
                loss = self.criterion(output, target)
                eval_loss += loss.item() * len(input)
                eval_metrics.compute_metrics_batch(output, target, label_confidence, soft_severity, batch_idx, subject_ids=batch["subject_id"])
        eval_loss /= len(eval_loader.dataset)
        eval_metrics.compute_metrics_epoch()

        # print eval results
        eval_metrics.print_metrics(eval_type)

        # record scalar metrics
        metrics_dict = {f"{eval_type}_loss": eval_loss}
        for metric in eval_metrics.metrics_to_log:
            value = eval_metrics.metrics[metric]
            if isinstance(value, torch.Tensor):
                value = value.tolist() if value.ndim > 0 else value.item()
            metrics_dict[f"{eval_type}_{metric}"] = value
        self.summary.update(metrics_dict)
        if self.log_wandb:
            for key, value in metrics_dict.items():
                wandb.run.summary[key] = value

        # save the item-level predictions (raw model outputs), targets and confidences
        preds = eval_metrics.metrics["severity_preds"]
        labels = eval_metrics.metrics["severity_labels"]
        confidences = eval_metrics.metrics["severity_confidences"]
        rows = []
        for i in range(len(preds)):
            row = {"subject_id": eval_metrics.metrics["subject_ids"][i], "confidence": float(confidences[i])}
            for j in range(preds.shape[1]):
                row[f"output_{j}"] = float(preds[i, j])
            label_i = np.atleast_1d(labels[i])
            for j in range(len(label_i)):
                row[f"label_{j}"] = float(label_i[j])
            rows.append(row)
        os.makedirs("predictions", exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join("predictions", f"{eval_type}.csv"), index=False)
        if self.log_wandb:
            predictions_table = wandb.Table(columns=["Predicted", "Label", "Confidence"],
                                            data=[[p, l, c] for p, l, c in zip(preds, labels, confidences)])
            wandb.log({f"{eval_type}_predictions_table": predictions_table})

    def run_experiment(self):
        """
        - Splits the subjects into train / validation / test
        - Creates DataLoaders
        - Instantiates, trains, and evaluates the model
        - Saves results locally (and to wandb if enabled)
        """
        if self.log_wandb:
            wandb.init(project=self.config.wandb_project,
                       name=self.run_name,
                       entity=self.config.get("wandb_entity", None),
                       mode=self.wandb_mode,
                       config=OmegaConf.to_container(self.config, resolve=True)
                       )
        train_ids, val_ids, test_ids = self.get_train_val_test_split()
        with open("splits.json", "w") as f:
            json.dump({"train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids}, f)
        if self.log_wandb:
            wandb.log({"train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids})
        train_loader, val_loader, test_loader = self.create_dataloaders(train_ids, val_ids, test_ids)
        model = get_model(self.model_config, self.num_classes)
        model.to(self.device)
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=self.learning_rate)

        # Train the model
        model, best_model_trackers = self.train_model(model, train_loader, val_loader, optimizer)

        # Save the final model
        final_model_path = os.path.join(self.model_save_path, f"final_model_epoch_{self.max_epochs}.pth")
        torch.save(model.state_dict(), final_model_path)
        self.summary["final_model_path"] = os.path.join(os.getcwd(), final_model_path)

        # Evaluate the final model
        self.evaluate_model(model, val_loader, "final-model-validation")
        if self.do_test:
            self.evaluate_model(model, test_loader, "final-model-test")

        # Evaluate the best models
        for model_tracker in best_model_trackers:
            self.summary.update(model_tracker.summary_dict())
            if self.log_wandb:
                model_tracker.log_best_model_metrics(wandb.run)
            best_model_state = model_tracker.get_best_model_state()
            if best_model_state is not None:
                model.load_state_dict(best_model_state)
                self.evaluate_model(model, val_loader, f"best-{model_tracker.model_select_metric}-model-validation")
                if self.do_test:
                    self.evaluate_model(model, test_loader, f"best-{model_tracker.model_select_metric}-model-test")
            else:
                print(f"No best model found for {model_tracker.model_select_metric}")

        with open("summary.json", "w") as f:
            json.dump(self.summary, f, indent=1, default=float)
        if self.log_wandb:
            wandb.finish()


@hydra.main(config_path="conf", config_name="default_config", version_base="1.1")
def main(cfg: DictConfig):
    # Print the final resolved configuration
    print(OmegaConf.to_yaml(cfg))

    # Set random seeds
    set_all_seeds(cfg.seed, cfg.deterministic)

    experiment = Experiment(cfg)

    # Run the experiment
    experiment.run_experiment()


if __name__ == '__main__':
    main()
