import copy
import logging
import math
import os
import time
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
import utils
import yaml
from checkpoints import (
    checkpoint_config,
    load_training_checkpoint,
    save_training_checkpoint,
)
from config import Config
from reproducibility import init_reproducibility
from torch.utils.data import DataLoader
from tqdm import tqdm

from aiice import AIICE


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super(ConvLSTMCell, self).__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2

        self.Wxi = nn.Conv2d(
            input_channels, hidden_channels, kernel_size, padding=padding
        )
        self.Whi = nn.Conv2d(
            hidden_channels, hidden_channels, kernel_size, padding=padding, bias=False
        )
        self.w_ci = nn.Parameter(torch.zeros(1, hidden_channels, 1, 1))

        self.Wxf = nn.Conv2d(
            input_channels, hidden_channels, kernel_size, padding=padding
        )
        self.Whf = nn.Conv2d(
            hidden_channels, hidden_channels, kernel_size, padding=padding, bias=False
        )
        self.w_cf = nn.Parameter(torch.zeros(1, hidden_channels, 1, 1))

        self.Wxo = nn.Conv2d(
            input_channels, hidden_channels, kernel_size, padding=padding
        )
        self.Who = nn.Conv2d(
            hidden_channels, hidden_channels, kernel_size, padding=padding, bias=False
        )
        self.w_co = nn.Parameter(torch.zeros(1, hidden_channels, 1, 1))

        self.Wxc = nn.Conv2d(
            input_channels, hidden_channels, kernel_size, padding=padding
        )
        self.Whc = nn.Conv2d(
            hidden_channels, hidden_channels, kernel_size, padding=padding, bias=False
        )

    def forward(self, x, prev_state):
        batch_size, _, height, width = x.size()

        if prev_state is None:
            h_prev = torch.zeros(
                batch_size,
                self.hidden_channels,
                height,
                width,
                device=x.device,
                dtype=x.dtype,
            )
            c_prev = torch.zeros(
                batch_size,
                self.hidden_channels,
                height,
                width,
                device=x.device,
                dtype=x.dtype,
            )
        else:
            h_prev, c_prev = prev_state

        i = torch.sigmoid(self.Wxi(x) + self.Whi(h_prev) + self.w_ci * c_prev)

        f = torch.sigmoid(self.Wxf(x) + self.Whf(h_prev) + self.w_cf * c_prev)

        c = f * c_prev + i * torch.tanh(self.Wxc(x) + self.Whc(h_prev))

        o = torch.sigmoid(self.Wxo(x) + self.Who(h_prev) + self.w_co * c)

        h = o * torch.tanh(c)

        return h, (h, c)

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        device = next(self.parameters()).device
        return (
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device),
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device),
        )


class ConvLSTMEncoderDecoder(nn.Module):
    """Многошаговая модель Encoder-Decoder"""

    def __init__(self, num_prediction_steps: int):
        super(ConvLSTMEncoderDecoder, self).__init__()

        self.num_prediction_steps = num_prediction_steps

        self.encoder_lstm1 = ConvLSTMCell(1, 32)
        self.encoder_lstm2 = ConvLSTMCell(32, 16)

        self.decoder_lstm1 = ConvLSTMCell(1, 16)
        self.decoder_lstm2 = ConvLSTMCell(16, 32)

        self.conv1 = nn.Conv2d(32, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 8, 3, padding=1)
        self.conv3 = nn.Conv2d(8, 1, 1, padding=0)
        self.relu = nn.ReLU()

    def forward(self, input_sequences):
        x = input_sequences.permute(1, 0, 2, 3)
        x = x.unsqueeze(2)  # [input_seq_len, batch, 1, height, width]

        encoder_state1 = None
        encoder_state2 = None

        for t in range(x.size(0)):
            frame = x[t]

            h1, encoder_state1 = self.encoder_lstm1(frame, encoder_state1)
            h2, encoder_state2 = self.encoder_lstm2(h1, encoder_state2)

        h_enc1, c_enc1 = encoder_state1
        h_enc2, c_enc2 = encoder_state2
        decoder_state1 = (h_enc2, c_enc2)
        decoder_state2 = (h_enc1, c_enc1)

        all_predictions = []
        current_input = x[-1]

        for step in range(self.num_prediction_steps):
            d1, decoder_state1 = self.decoder_lstm1(current_input, decoder_state1)
            d2, decoder_state2 = self.decoder_lstm2(d1, decoder_state2)

            out = self.relu(self.conv1(d2))
            out = self.relu(self.conv2(out))
            out = self.conv3(out)

            prediction = out.squeeze(1)
            all_predictions.append(prediction)
            current_input = out

        return torch.stack(all_predictions, dim=0).permute(1, 0, 2, 3).contiguous()


def run(
    logger: logging.Logger,
    cfg: Config,
    sea: str | None,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
):
    experiment_path = f"{cfg.output_path}/convlstm/{sea}"
    os.makedirs(experiment_path, exist_ok=True)

    best_loss_value = math.inf
    best_iteration = 0
    best_model: nn.Module | None = None

    for i, experiment in enumerate(cfg.run.experiments):

        i_experiment_path = f"{experiment_path}/{i}"
        os.makedirs(i_experiment_path, exist_ok=True)

        init_reproducibility(
            seed=cfg.run.seed,
            deterministic=cfg.run.deterministic,
            logger=logger,
        )
        if cfg.run.seed is not None and train_dataloader.generator is not None:
            train_dataloader.generator.manual_seed(cfg.run.seed)
        loss_value, model = train(
            logger=logger,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            experiment_path=i_experiment_path,
            out_time_point=cfg.aiice.forecast_len,
            args=experiment,
            device=cfg.device,
            seed=cfg.run.seed,
            deterministic=cfg.run.deterministic,
            resume_from=cfg.run.resume_from,
            checkpoint_metadata=checkpoint_config(cfg, sea, experiment),
        )

        if loss_value < best_loss_value:
            best_iteration = i
            best_model = model
            best_loss_value = loss_value

    logger.info(f"Best loss model is here: {experiment_path}/{best_iteration}")

    aiice = AIICE(
        pre_history_len=cfg.aiice.pre_history_len,
        forecast_len=cfg.aiice.forecast_len,
        batch_size=cfg.aiice.batch_size,
        start=cfg.aiice.test_start_date,
        step=cfg.aiice.step,
        sea=sea,
        device=cfg.device,
        threads=cfg.aiice.threads,
    )
    report = aiice.bench(
        model=best_model,
        # path=f"{experiment_path}/gif/",
        plot_workers=8,
    )
    with open(f"{experiment_path}/best-model-{best_iteration}-report.yaml", "w") as f:
        yaml.safe_dump(report, f)

    logger.info("Eval is done!")


def train(
    logger: logging.Logger,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    experiment_path: str,
    out_time_point: int,
    args: dict[str, Any],
    device: str,
    seed: int | None,
    deterministic: bool,
    checkpoint_metadata: dict[str, Any],
    resume_from: str | None = None,
) -> tuple[float, nn.Module]:

    cuda_active = torch.cuda.is_available() and torch.device(device).type == "cuda"
    if cuda_active:
        torch.cuda.reset_peak_memory_stats(device)

    model = ConvLSTMEncoderDecoder(num_prediction_steps=out_time_point).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args["lr"])
    scheduler = optim.lr_scheduler.CyclicLR(
        optimizer,
        base_lr=args["lr"],
        max_lr=0.005,
        step_size_up=30,
        mode="triangular2",
        cycle_momentum=False,
    )

    criterion = nn.L1Loss()
    resume_state = (
        load_training_checkpoint(
            path=resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=checkpoint_metadata,
            device=device,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
        )
        if resume_from is not None
        else {}
    )
    start_epoch = resume_state.get("epoch", 0)
    training_seconds_before = resume_state.get("training_seconds", 0.0)
    previous_peak_allocated_gib = resume_state.get("peak_gpu_allocated_gib")
    previous_peak_reserved_gib = resume_state.get("peak_gpu_reserved_gib")
    resume_stopped_early = resume_state.get("stopped_early", False)
    loss_history: list[float] = resume_state.get("loss_history", [])
    val_loss_history: list[float] = resume_state.get("val_loss_history", [])
    epoch_seconds = resume_state.get("epoch_seconds", [])
    best_val_loss = resume_state.get("best_val_loss", math.inf)
    early_stopping_val_loss = resume_state.get("early_stopping_val_loss", math.inf)
    best_train_loss = resume_state.get("best_train_loss", math.inf)
    best_epoch: int | None = resume_state.get("best_epoch")
    best_state_dict: dict[str, Any] | None = resume_state.get("best_state_dict")
    epochs_no_improve = resume_state.get("epochs_no_improve", 0)
    del resume_state
    if resume_from is not None:
        logger.info(f"Resumed training from {resume_from} after epoch {start_epoch}")

    accumulate_steps = int(args.get("accumulate_steps", 1))
    if accumulate_steps < 1:
        raise ValueError("accumulate_steps must be at least 1")

    if cuda_active:
        torch.cuda.synchronize(device)
    training_started = time.perf_counter()

    end_epoch = start_epoch if resume_stopped_early else args["max_epoch"]
    for epoch in range(start_epoch, end_epoch):
        epoch_started = time.perf_counter()

        model.train()
        loss = 0
        num_batches = len(train_dataloader)
        optimizer.zero_grad(set_to_none=True)

        for batch_index, (x, y) in enumerate(tqdm(train_dataloader)):
            if batch_index % accumulate_steps == 0:
                current_group_size = min(
                    accumulate_steps, num_batches - batch_index
                )

            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            train_loss = criterion(outputs, y)
            (train_loss / current_group_size).backward()

            is_group_end = (batch_index + 1) % accumulate_steps == 0
            is_last_batch = batch_index + 1 == num_batches
            if is_group_end or is_last_batch:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            loss += train_loss.item()

        loss = loss / len(train_dataloader)
        scheduler.step()
        loss_history.append(loss)

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        with torch.no_grad():
            for x, y in val_dataloader:
                x = x.to(device)
                y = y.to(device)
                batch_size = x.size(0)
                val_loss_sum += criterion(model(x), y).item() * batch_size
                val_samples += batch_size

        if val_samples == 0:
            raise ValueError("validation dataloader must contain at least one sample")
        val_loss = val_loss_sum / val_samples
        val_loss_history.append(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f'-- epoch : {epoch + 1}/{args["max_epoch"]}, '
            f"train_loss={loss:.6f}, val_loss={val_loss:.6f}, {current_lr=}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_train_loss = loss
            best_epoch = epoch + 1
            best_state_dict = copy.deepcopy(model.state_dict())

        if val_loss < early_stopping_val_loss - args["min_delta"]:
            early_stopping_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        should_stop = epochs_no_improve >= args["patience"]
        if should_stop:
            logger.warning("EARLY STOPPING TRIGGERED")

        if cuda_active:
            torch.cuda.synchronize(device)
        epoch_seconds.append(time.perf_counter() - epoch_started)

        save_training_checkpoint(
            path=f"{experiment_path}/last.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            training_state={
                "epoch": epoch + 1,
                "loss_history": loss_history,
                "val_loss_history": val_loss_history,
                "epoch_seconds": epoch_seconds,
                "best_val_loss": best_val_loss,
                "early_stopping_val_loss": early_stopping_val_loss,
                "best_train_loss": best_train_loss,
                "best_epoch": best_epoch,
                "best_state_dict": best_state_dict,
                "epochs_no_improve": epochs_no_improve,
                "stopped_early": should_stop,
                "training_seconds": (
                    training_seconds_before + time.perf_counter() - training_started
                ),
                "peak_gpu_allocated_gib": (
                    max(
                        previous_peak_allocated_gib or 0.0,
                        torch.cuda.max_memory_allocated(device) / 1024**3,
                    )
                    if cuda_active
                    else None
                ),
                "peak_gpu_reserved_gib": (
                    max(
                        previous_peak_reserved_gib or 0.0,
                        torch.cuda.max_memory_reserved(device) / 1024**3,
                    )
                    if cuda_active
                    else None
                ),
            },
            config=checkpoint_metadata,
            device=device,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
        )

        if should_stop:
            break

    training_seconds = training_seconds_before + time.perf_counter() - training_started
    peak_allocated_gib = None
    peak_reserved_gib = None
    if cuda_active:
        peak_allocated_gib = max(
            previous_peak_allocated_gib or 0.0,
            torch.cuda.max_memory_allocated(device) / 1024**3,
        )
        peak_reserved_gib = max(
            previous_peak_reserved_gib or 0.0,
            torch.cuda.max_memory_reserved(device) / 1024**3,
        )
        logger.info(
            "-- peak GPU memory: "
            f"allocated={peak_allocated_gib:.2f} GiB, "
            f"reserved={peak_reserved_gib:.2f} GiB"
        )

    if best_state_dict is None or best_epoch is None:
        raise RuntimeError("training finished without a validation checkpoint")

    model.load_state_dict(best_state_dict)
    torch.save(model.state_dict(), f"{experiment_path}/model.pt")
    utils.plot_loss_history(
        train_history=loss_history,
        val_history=val_loss_history,
        save_path=f"{experiment_path}/loss_history.png",
        best_epoch=best_epoch,
    )
    logger.info(
        f"- End of training (best validation loss: {best_val_loss:.6f}, "
        f"epoch: {best_epoch})"
    )

    epochs_completed = len(epoch_seconds)
    training_summary = {
        "epochs_completed": epochs_completed,
        "training_seconds": round(training_seconds, 3),
        "mean_epoch_seconds": round(training_seconds / epochs_completed, 3)
        if epochs_completed
        else None,
        "epoch_seconds": [round(seconds, 3) for seconds in epoch_seconds],
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "train_loss_at_best_epoch": best_train_loss,
        "stopped_early": epochs_completed < args["max_epoch"],
        "seed": seed,
        "deterministic": deterministic,
        "peak_gpu_allocated_gib": round(peak_allocated_gib, 2)
        if peak_allocated_gib is not None
        else None,
        "peak_gpu_reserved_gib": round(peak_reserved_gib, 2)
        if peak_reserved_gib is not None
        else None,
    }
    with open(f"{experiment_path}/training-summary.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(training_summary, f, sort_keys=False)

    logger.info("- All savings are done!")
    return best_val_loss, model
