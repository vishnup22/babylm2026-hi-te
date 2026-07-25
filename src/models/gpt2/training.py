# training.py
# -----------------------------
# Pretraining script

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from time import time
from torch.utils.data import DataLoader
import os
import math
import wandb
import gc
import pickle
from accelerate import Accelerator

from utils import get_config, setup_experiment, setup_wandb
from models import initialize_model_and_optimizers, save_epoch_checkpoint
from data_utils import load_babylm_data

def compute_checkpoint_steps(epoch_steps, words_per_epoch, n_epochs):
    """Compute global step numbers at which to save checkpoints.
    Checkpoints at: every 1M words until 10M, every 10M until 100M, every 100M until 1B.

    The max reachable global_step is n_epochs * epoch_steps - 1, so the final milestone
    is clamped to that step to guarantee it still gets saved even though the exact
    word-count-derived step would otherwise fall outside the valid range."""
    milestones = []
    # 1-10M
    milestones.extend(range(1_000_000, min(10_000_001, words_per_epoch * n_epochs + 1), 1_000_000))
    # 10-100M
    milestones.extend(range(10_000_000, min(100_000_001, words_per_epoch * n_epochs + 1), 10_000_000))
    # 100M-1B
    total_words = words_per_epoch * n_epochs
    milestones.extend(range(100_000_000, min(1_000_000_001, total_words + 1), 100_000_000))

    # To steps
    steps_per_word = epoch_steps / words_per_epoch
    max_step = epoch_steps * n_epochs - 1
    checkpoint_steps = {}
    for words in sorted(set(milestones)):
        step = min(int(words * steps_per_word), max_step)
        if step > 0:
            label = f"{words // 1_000_000}M" if words < 1_000_000_000 else f"{words // 1_000_000_000}B"
            checkpoint_steps[step] = label

    return checkpoint_steps


def full_train_loop(cfg, accelerator, model, optimizer, scheduler, dataloader):
    # Start
    start_time = time()
    epoch_size = len(dataloader)
    words_per_epoch = cfg["words_per_epoch"]
    checkpoint_steps = compute_checkpoint_steps(epoch_size, words_per_epoch, cfg["n_epochs"])
    if accelerator.is_main_process:
        print(f"Epoch size: {epoch_size} steps ({words_per_epoch // 1_000_000}M words/epoch)")
        print(f"Intermediate checkpoints at: {', '.join(checkpoint_steps.values())}")

    for epoch in range(cfg["n_epochs"]):
        # Clear cache
        torch.cuda.empty_cache()

        tr_metrics = train_epoch(cfg, accelerator, model, optimizer, scheduler, dataloader, epoch, epoch_size, start_time, checkpoint_steps)
        if accelerator.is_main_process:
            print(f"Epoch {epoch}; train loss: {tr_metrics['loss']}")
            metric_path = os.path.join(cfg["logdir"], f"epoch_{epoch}_metrics.pth")
            torch.save(tr_metrics, metric_path)

            checkpoint_dir = cfg["checkpoint_dir"]
            save_epoch_checkpoint(accelerator.unwrap_model(model), optimizer, scheduler, epoch, checkpoint_dir)
        accelerator.wait_for_everyone()

def unpack_batch(minibatch, device):
    input_tokens = minibatch[0].to(device)
    target_tokens = minibatch[1].to(device)
    target_mask = minibatch[2].to(device)

    return input_tokens, target_tokens, target_mask

def train_epoch(cfg, accelerator, model, optimizer, scheduler, dataloader, epoch, epoch_size, start_time, checkpoint_steps):
    model.train()
    total_loss = 0
    total_tokens = 0
    temp_loss = 0
    temp_tokens = 0

    device = accelerator.device

    num_steps = len(dataloader)
    for train_step, minibatch in enumerate(tqdm(dataloader, disable=not accelerator.is_local_main_process)):
        input_tokens, target_tokens, target_mask = unpack_batch(minibatch, device)
        num_tokens = torch.sum(target_mask).item()
        B = input_tokens.shape[0]

        # Forward pass
        with accelerator.autocast():
            logits = model(input_tokens)['logits']
            log_probs = F.log_softmax(logits, dim=2)
            token_log_probs = torch.gather(log_probs, 2, target_tokens.unsqueeze(2)).squeeze(2)
            
        # Backward
        loss = - torch.sum(token_log_probs * target_mask) / torch.sum(target_mask)
        accelerator.backward(loss)
        if cfg["gradient_clip_norm"] != -1: 
            accelerator.clip_grad_norm_(model.parameters(), cfg['gradient_clip_norm'])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        gathered_loss = accelerator.gather_for_metrics(loss.detach().unsqueeze(0)).mean().item()
        gathered_tokens = accelerator.gather_for_metrics(
            torch.tensor([num_tokens], device=device, dtype=torch.long)
        ).sum().item()

        total_loss += gathered_loss * gathered_tokens
        total_tokens += gathered_tokens
        temp_loss += gathered_loss * gathered_tokens
        temp_tokens += gathered_tokens

        if accelerator.is_main_process and cfg["use_wandb"] and (train_step % 10 == 0 and train_step > 0):
            # Compute steps
            steps = epoch_size * epoch + train_step
            wandb_train_epoch(
                temp_loss / temp_tokens, steps, start_time
            )

            temp_loss = 0
            temp_tokens = 0

        # Checkpoint save
        global_step = epoch * epoch_size + train_step
        if accelerator.is_main_process and global_step in checkpoint_steps:
            label = checkpoint_steps[global_step]
            print(f"\n  Saving checkpoint at {label} words (step {global_step})")
            save_epoch_checkpoint(accelerator.unwrap_model(model), optimizer, scheduler, label, cfg["checkpoint_dir"])

    return {"loss" : total_loss / total_tokens}
        
def wandb_train_epoch(loss, step, start_time):
    time_elapsed = (time() - start_time) / 60
    curr_dict = {
        f"train_metrics/time_elapsed" : time_elapsed,
        f"train_metrics/batch_train_loss" : loss,
    }
    wandb.log(curr_dict, step=step)

def main():
    """Run pretraining end-to-end. Data is loaded before the model/optimizer/scheduler
    because num_training_steps and num_warmup_steps -- needed to build the scheduler --
    are only known once the dataloader's length is known."""
    # Setup experiment
    cfg = get_config()
    accelerator = Accelerator(mixed_precision="bf16")

    setup_experiment(cfg)
    if cfg["use_wandb"] and accelerator.is_main_process:
        setup_wandb(cfg)
    if accelerator.is_main_process:
        print("Env init")
        print(f"Using accelerate with {accelerator.num_processes} process(es) on device {accelerator.device}")

    # Load data
    dataloader = load_babylm_data(cfg)
    epoch_steps = len(dataloader)
    cfg["num_training_steps"] = epoch_steps * cfg["n_epochs"]
    cfg["num_warmup_steps"] = int(cfg["num_training_steps"] * cfg["warmup_ratio"])
    if accelerator.is_main_process:
        print(f"Training steps: {cfg['num_training_steps']} "
              f"({epoch_steps}/epoch x {cfg['n_epochs']} epochs, "
              f"{cfg['num_warmup_steps']} warmup)")

    # Load model
    model, optimizer, scheduler = initialize_model_and_optimizers(cfg)
    dataloader, model, optimizer, scheduler = accelerator.prepare(
        dataloader, model, optimizer, scheduler
    )
    if accelerator.is_main_process:
        print("Models loaded")

    # Perform training
    full_train_loop(cfg, accelerator, model, optimizer, scheduler, dataloader)
    

if __name__ == "__main__":
    main()
