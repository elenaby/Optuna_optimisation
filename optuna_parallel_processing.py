import os
import copy
import torch
import optuna
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, Optional, Callable, Type, Tuple
import multiprocessing
from config.config import ModelConfig
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
# from optuna.visualization import plot_optimization_history, plot_param_importances, plot_parallel_coordinate
import plotly
import seaborn as sns
from training_utils import train_epoch, validate

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import optuna
from optuna.trial import Trial

import copy
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Type

BATCH_SIZE_CHOICES = [4, 8]
DROPOUT_RATE_CHOICES = [0.1, 0.2, 0.3, 0.4, 0.5]



def custom_collate_fn(batch):
    inputs, targets = zip(*batch)

    # Handle input padding here as you're currently doing
    max_len = max(input_.shape[0] for input_ in inputs)
    padded_inputs = torch.stack([
        F.pad(input_, (0, 0, 0, max_len - input_.shape[0])) for input_ in inputs
    ])

    # FIX: Use torch.stack instead of torch.tensor
    targets = torch.stack(targets).float()  # Ensure correct shape and type

    return padded_inputs, targets

def _optuna_worker(worker_id, study_name, storage, n_trials,
                   model_class, model_init_kwargs,
                   train_split, val_split,
                   device_id, default_batch_size, max_epochs):

    torch.cuda.set_device(device_id)
    print(f"Worker {worker_id} using GPU {device_id}: {torch.cuda.get_device_name(device_id)}")

    def objective(trial: Trial):
        torch.cuda.empty_cache()
        try:
            # Suggest hyperparameters
            
            lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
            batch_size = trial.suggest_categorical("batch_size", BATCH_SIZE_CHOICES)
            dropout_rate = trial.suggest_categorical("dropout_rate", DROPOUT_RATE_CHOICES)
            weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

            # Create model
            model = model_class(
                conf=model_init_kwargs['conf'],
                n_token=trial.suggest_int("n_token", 1, 10),
                n_masked_patch=trial.suggest_int("n_masked_patch", 3, 20),
                mask_drop=trial.suggest_float("mask_drop", 0.2, 0.7)
            ).to(f"cuda:{device_id}")

            # Data loaders
            train_loader = DataLoader(
                train_split,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=custom_collate_fn
            )
            val_loader = DataLoader(
                val_split,
                batch_size=batch_size,
                collate_fn=custom_collate_fn
            )

            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            best_val_loss = float('inf')

            # Training loop
            for epoch in range(max_epochs):
                model.train()
                for batch in train_loader:
                    # inputs = [x.to(f"cuda:{device_id}") for x in batch[0]]  # List[Tensor[n_patches_i, 1024]]
                    inputs = batch[0].to(f"cuda:{device_id}")
                    print('Optimisation debugging:')
                    
                    targets = batch[1].to(f"cuda:{device_id}").float()  # Ensure targets are float
                    print(f"targets.shape: {targets.shape}")
                    
                    optimizer.zero_grad()
                    # Model returns (token_preds, slide_preds, attns)
                    _, slide_preds, _ = model(inputs)
                    
                    # Ensure shapes match: squeeze slide_preds if needed
                    slide_preds = slide_preds.squeeze(-1)  # From [batch_size, 1] to [batch_size]
                    
                    loss = F.mse_loss(slide_preds, targets)
                    loss.backward()
                    optimizer.step()

                # Validation loop
                model.eval()
                val_loss = 0
                with torch.no_grad():
                    for batch in val_loader:
                        # inputs = [x.to(f"cuda:{device_id}") for x in batch[0]]
                        inputs = batch[0].to(f"cuda:{device_id}")
                        targets = batch[1].to(f"cuda:{device_id}").float()

                        # Only need slide_preds for loss calculation
                        _, slide_preds, _ = model(inputs)
                        slide_preds = slide_preds.squeeze(-1)


                        
                        val_loss += F.mse_loss(slide_preds, targets).item()

                avg_val_loss = val_loss / len(val_loader)
                trial.report(avg_val_loss, epoch)

                if trial.should_prune():
                    raise optuna.TrialPruned()

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss

            return best_val_loss

        except Exception as e:
            print(f"Trial failed: {str(e)}")
            raise

    # Shared study
    try:
        study = optuna.load_study(study_name=study_name, storage=storage)
    except:
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction="minimize",
            load_if_exists=True
        )

    study.optimize(objective, n_trials=n_trials)
    return None

from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
import numpy as np

class HyperparameterOptimizer:
    def __init__(
        self,
        model_class: Type[nn.Module],
        model_config,
        full_dataset,  # <- changed
        device_id: int = 0,
        default_batch_size: int = 1,
        max_epochs: int = 15,
        val_fraction: float = 0.2,  # <- new argument
        random_seed: int = 42       # <- for reproducibility
    ):
        self.model_class = model_class
        self.base_config = model_config
        self.device_id = device_id
        self.default_batch_size = default_batch_size
        self.max_epochs = max_epochs

        # Split dataset into train and validation
        total_size = len(full_dataset)
        indices = np.arange(total_size)
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_fraction,
            random_state=random_seed,
            shuffle=True
        )
        self.train_split = Subset(full_dataset, train_idx)
        self.val_split = Subset(full_dataset, val_idx)

    def init_model(self, trial: Trial = None) -> nn.Module:
        config = copy.deepcopy(self.base_config)

        if trial:
            config.n_token = trial.suggest_int("n_token", 1, 10)
            config.n_masked_patch = trial.suggest_int("n_masked_patch", 3, 20)
            config.mask_drop = trial.suggest_float("mask_drop", 0.2, 0.7)

        model = self.model_class(
            conf=config,
            n_token=config.n_token,
            n_masked_patch=config.n_masked_patch,
            mask_drop=config.mask_drop
        )
        device = torch.device(f"cuda:{self.device_id}" if torch.cuda.is_available() else "cpu")
        model.to(device)

        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        model.apply(init_weights)

        return model

    def optimize(
        self,
        n_trials: int = 100,
        n_parallel: int = 2,
        study_name: str = "optimization_study",
        storage: str = "sqlite:///optuna_study.db"
    ) -> optuna.study.Study:

        study = optuna.create_study(
            direction="minimize",
            study_name=study_name,
            storage=storage,
            load_if_exists=True
        )

        # Prepare args for each worker
        worker_args_list = []
        for i in range(n_parallel):
            worker_args_list.append({
                'model_class': self.model_class,
                'model_init_kwargs': {'conf': self.base_config},
                'train_split': self.train_split,
                'val_split': self.val_split,
                'device_id': i % torch.cuda.device_count(),
                'default_batch_size': self.default_batch_size,
                'max_epochs': self.max_epochs
            })

        with ProcessPoolExecutor(
            max_workers=n_parallel,
            mp_context=multiprocessing.get_context('spawn')
        ) as executor:
            futures = [
                executor.submit(
                    _optuna_worker,
                    worker_id=i,
                    study_name=study_name,
                    storage=storage,
                    n_trials=n_trials // n_parallel,
                    **worker_args_list[i]
                )
                for i in range(n_parallel)
            ]

            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"Trial failed in worker: {str(e)}")

        return study