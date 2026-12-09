# -*- coding: utf-8-*-
import argparse
import os
from timeit import default_timer as timer

import numpy as np
import torch
try:
    from easydict import EasyDict as edict
except ImportError:
    class edict(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

from algorithm.context_support_dataset import (
    ContextSupportedTrafficDataset,
    build_context_memory,
)
from algorithm.dataset import CleanDataset
from algorithm.context_diffusion.context_support import (
    ContextSupportModule,
    local_conditional_support_scores,
    support_losses,
)
from algorithm.context_diffusion.model import Diffusion_Pretrain
from utils.common_utils import Logger, dir_check, ws


def setup_seed(seed=2026):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def get_params():
    parser = argparse.ArgumentParser("Context-Supported Probabilistic Anomaly Detection")
    parser.add_argument("--data", type=str, default="manhattan")
    parser.add_argument("--hidden_size", type=int, default=32)
    parser.add_argument("--N", type=int, default=200)
    parser.add_argument("--beta_schedule", type=str, default="quad")
    parser.add_argument("--beta_end", type=float, default=0.1)
    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument("--ss", type=str, default="ddim_multi")
    parser.add_argument("--T_h", type=int, default=11)
    parser.add_argument("--T_w", type=int, default=168)
    parser.add_argument("--T_p", type=int, default=1)
    parser.add_argument("--n_samples", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--epoch", type=int, default=300)
    parser.add_argument("--early_stop", type=int, default=20)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--wd", type=float, default=1e-5)
    parser.add_argument("--context_top_k", type=int, default=8)
    parser.add_argument("--context_temperature", type=float, default=0.1)
    parser.add_argument("--context_grain_horizon", type=int, default=6)
    parser.add_argument("--lambda_time_support", type=float, default=0.4)
    parser.add_argument("--lambda_node_support", type=float, default=0.6)
    parser.add_argument("--lambda_ctx_pred", type=float, default=0.1)
    parser.add_argument("--lambda_ctx_proto", type=float, default=0.05)
    parser.add_argument("--support_eta", type=float, default=0.5)
    parser.add_argument("--eval_only", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--eval_ckpt", type=str, default="")
    return vars(parser.parse_args())


def default_config(params):
    config = edict()
    config.PATH_MOD = ws + "/output/model/"
    config.PATH_LOG = ws + "/output/log/"
    config.PATH_FORECAST = ws + "/output/forecast/"
    os.makedirs(config.PATH_MOD, exist_ok=True)
    os.makedirs(config.PATH_LOG, exist_ok=True)
    os.makedirs(config.PATH_FORECAST, exist_ok=True)

    config.data = edict()
    config.data.name = params["data"]
    config.data.path = ws + "/data/dataset/"
    config.data.feature_file = config.data.path + config.data.name + "/data.npy"
    config.data.time_file = config.data.path + config.data.name + "/time_features.txt"
    config.data.spatial = config.data.path + config.data.name + "/adjacency.npy"

    
    if config.data.name == "manhattan":
        config.data.num_features = 2
        config.data.num_vertices = 69
        config.data.points_per_hour = 1
        config.data.val_start_idx = int(8759 * 0.7)
        config.data.test_start_idx = 7882
    elif config.data.name == 'nyc':
        config.data.num_features = 4
        config.data.num_vertices = 862
        config.data.points_per_hour = 2
        config.data.val_start_idx = int(16848 * 0.6)
        config.data.test_start_idx = 13871
    elif config.data.name == "chicago":
        config.data.num_features = 4
        config.data.num_vertices = 77
        config.data.points_per_hour = 2
        config.data.val_start_idx = int(11664 * 0.6)
        config.data.test_start_idx = 10175
    else:
        raise NotImplementedError(
            "Only manhattan, nyc, and chicago are configured in this project template."
        )

    config.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config.model = edict()
    config.model.T_h = params["T_h"]
    config.model.T_w = params["T_w"]
    config.model.T_p = params["T_p"]
    config.model.V = config.data.num_vertices
    config.model.F = config.data.num_features
    config.model.device = config.device
    config.model.d_h = params["hidden_size"]
    config.model.N = params["N"]
    config.model.sample_steps = params["sample_steps"]
    config.model.sample_strategy = params["ss"]
    config.model.beta_end = params["beta_end"]
    config.model.beta_schedule = params["beta_schedule"]
    config.model.channel_multipliers = [1, 2]
    config.model.supports_len = 4

    config.context_top_k = params["context_top_k"]
    config.context_temperature = params["context_temperature"]
    config.support_eta = params["support_eta"]
    config.context_grain_horizon = max(1, params["context_grain_horizon"])
    config.lambda_time_support = params["lambda_time_support"]
    config.lambda_node_support = params["lambda_node_support"]
    config.lambda_ctx_pred = params["lambda_ctx_pred"]
    config.lambda_ctx_proto = params["lambda_ctx_proto"]

    config.n_samples = params["n_samples"]
    config.batch_size = params["batch_size"]
    config.eval_batch_size = params["eval_batch_size"]
    config.epoch = params["epoch"]
    config.early_stop = params["early_stop"]
    config.val_interval = max(1, params["val_interval"])
    config.lr = params["lr"]
    config.wd = params["wd"]
    config.eval_only = params["eval_only"]
    config.eval_ckpt = params["eval_ckpt"]
    config.logger = Logger()
    return config


def median_of_means(x_hat, num_groups=4):
    B, S, F, V, T = x_hat.shape
    if S < num_groups or S % num_groups != 0:
        return x_hat.mean(dim=1)
    grouped = x_hat.view(B, num_groups, S // num_groups, F, V, T)
    return grouped.mean(dim=2).median(dim=1).values


def empirical_crps(y_true, y_pred_samples):
    term_obs = np.mean(np.abs(y_pred_samples - y_true[:, None, ...]), axis=1)
    pairwise = np.abs(y_pred_samples[:, :, None, :, :] - y_pred_samples[:, None, :, :, :])
    term_sample = 0.5 * np.mean(pairwise, axis=(1, 2))
    return np.mean(term_obs - term_sample, axis=-1)


def compute_node_metrics(x_hat_multi, x_real, support_scores, config):
    x_hat_mom = median_of_means(x_hat_multi)
    f_x = x_real[:, :, :, -config.model.T_p:].squeeze(-1)
    f_x_hat = x_hat_mom[:, :, :, -config.model.T_p:].squeeze(-1)
    f_x_hat_multi = x_hat_multi[:, :, :, :, -config.model.T_p:].squeeze(-1)

    y_true = f_x.permute(0, 2, 1).cpu().numpy()
    y_pred = f_x_hat.permute(0, 2, 1).cpu().numpy()
    y_samples = f_x_hat_multi.permute(0, 1, 3, 2).cpu().numpy()

    mse = np.mean((y_pred - y_true) ** 2, axis=-1)
    mae = np.mean(np.abs(y_pred - y_true), axis=-1)
    crps = empirical_crps(y_true, y_samples)
    lower = np.percentile(y_samples, 5, axis=1)
    upper = np.percentile(y_samples, 95, axis=1)
    alpha = 0.1
    mis = (upper - lower) + 2 / alpha * np.maximum(lower - y_true, 0) + 2 / alpha * np.maximum(y_true - upper, 0)
    mis = np.mean(mis, axis=-1)

    u_density = support_scores["density"].detach().cpu().numpy()
    u_dispersion = support_scores["dispersion"].detach().cpu().numpy()
    u_compat = support_scores["compatibility"].detach().cpu().numpy()
    support_score = support_scores["support_score"].detach().cpu().numpy()
    return np.stack(
        [mse, mae, crps, mis, u_density, u_dispersion, u_compat, support_score],
        axis=-1
    ).astype(np.float32)


def make_loaders(clean_data, config):
    train_dataset = ContextSupportedTrafficDataset(
        clean_data,
        (config.model.T_w, config.data.val_start_idx - config.model.T_p + 1),
        config
    )
    val_dataset = ContextSupportedTrafficDataset(
        clean_data,
        (config.data.val_start_idx + config.model.T_p, config.data.test_start_idx - config.model.T_p + 1),
        config
    )
    test_dataset = ContextSupportedTrafficDataset(
        clean_data,
        (config.data.test_start_idx+ config.model.T_p, -1),
        config
    )

    train_loader = torch.utils.data.DataLoader(train_dataset, config.batch_size, shuffle=True, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, config.eval_batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, config.eval_batch_size, shuffle=False)
    return train_dataset, train_loader, val_loader, test_loader


def batch_to_tensors(batch, device):
    future, history, time_ctx, node_ctx, sample_idx = batch
    future = future.to(device)
    history = history.to(device)
    time_ctx = time_ctx.to(device)
    node_ctx = node_ctx.to(device)
    sample_idx = sample_idx.to(device)

    x = torch.cat((history, future), dim=1).transpose(1, 3)
    x_masked = torch.cat((history, torch.zeros_like(future)), dim=1).transpose(1, 3)
    return future, x, x_masked, time_ctx, node_ctx, sample_idx


def checkpoint_config(config):
    model_config = dict(config.model)
    if "device" in model_config:
        model_config["device"] = str(model_config["device"])
    return {
        "data": dict(config.data),
        "model": model_config,
        "context_top_k": config.context_top_k,
        "context_temperature": config.context_temperature,
        "context_grain_horizon": config.context_grain_horizon,
        "lambda_time_support": config.lambda_time_support,
        "lambda_node_support": config.lambda_node_support,
        "lambda_ctx_pred": config.lambda_ctx_pred,
        "lambda_ctx_proto": config.lambda_ctx_proto,
        "support_eta": config.support_eta,
        "n_samples": config.n_samples,
        "batch_size": config.batch_size,
        "eval_batch_size": config.eval_batch_size,
        "epoch": config.epoch,
        "early_stop": config.early_stop,
        "val_interval": config.val_interval,
        "lr": config.lr,
        "wd": config.wd,
    }


def build_run_tag(config):
    eta_tag = f"eta{config.support_eta:g}".replace(".", "p")
    return f"main_{eta_tag}"


def evaluate(
    model,
    support_module,
    loader,
    clean_data,
    config,
    n_samples=1,
    save_path=None,
    prediction_save_path=None,
):
    model.eval()
    support_module.eval()
    all_metrics = []
    mae_values = []
    rmse_values = []
    history_mae_values = []
    history_rmse_values = []
    all_x_hat_multi = []
    with torch.no_grad():
        for batch in loader:
            future, x, x_masked, time_ctx, node_ctx, sample_idx = batch_to_tensors(batch, config.device)
            grain = support_module(time_ctx, node_ctx, sample_indices=None)
            support_scores = local_conditional_support_scores(future, grain)
            context_cond = grain["context_cond"]
            x_hat = model(x_masked, n_samples=n_samples, context_cond=context_cond)
            if x_hat.shape[-1] != config.model.T_h + config.model.T_p:
                x_hat = x_hat.transpose(2, 4)

            x_real = clean_data.reverse_normalization(x.detach().cpu())
            x_hat = clean_data.reverse_normalization(x_hat.detach().cpu())

            # Save every probabilistic prediction sample after inverse normalization.
            if prediction_save_path is not None:
                all_x_hat_multi.append(x_hat)

            node_metrics = compute_node_metrics(x_hat, x_real, support_scores, config)
            all_metrics.append(node_metrics)
            mae_values.append(node_metrics[:, :, 1].mean())
            rmse_values.append(np.sqrt(node_metrics[:, :, 0].mean()))

            x_hat_det = median_of_means(x_hat)
            h_true = x_real[:, :, :, :config.model.T_h].cpu().numpy()
            h_pred = x_hat_det[:, :, :, :config.model.T_h].cpu().numpy()
            history_mae_values.append(np.mean(np.abs(h_pred - h_true)))
            history_rmse_values.append(np.sqrt(np.mean((h_pred - h_true) ** 2)))

    result = np.concatenate(all_metrics, axis=0)
    if save_path is not None:
        np.save(save_path, result)
        print("Saved context-supported test metrics:", save_path, result.shape)

    if prediction_save_path is not None and all_x_hat_multi:
        x_hat_multi = torch.cat(all_x_hat_multi, dim=0)
        np.save(prediction_save_path, x_hat_multi.numpy())
        print("Saved raw multi-sample predictions:", prediction_save_path, x_hat_multi.shape)

    return {
        "mae": float(np.mean(mae_values)),
        "rmse": float(np.mean(rmse_values)),
        "history_mae": float(np.mean(history_mae_values)),
        "history_rmse": float(np.mean(history_rmse_values)),
        "result": result,
    }


def main(params):
    setup_seed()
    torch.set_num_threads(2)
    config = default_config(params)
    config.run_tag = build_run_tag(config)
    config.log_path = config.PATH_LOG + f"context_supported_train_{config.run_tag}.log"
    dir_check(config.log_path)
    config.logger.open(config.log_path, mode="w")
    config.logger.write(str(config) + "\n", is_terminal=False)

    clean_data = CleanDataset(config)
    config.model.A = clean_data.adj
    train_dataset, train_loader, val_loader, test_loader = make_loaders(clean_data, config)

    memory_bank = build_context_memory(clean_data, train_dataset, config)
    memory_bank = {k: v.to(config.device) for k, v in memory_bank.items()}

    model = Diffusion_Pretrain(config.model).to(config.device)
    support_module = ContextSupportModule(config, memory_bank).to(config.device)

    best_path = os.path.join(config.PATH_MOD, f"context_{config.data.name}_supported_denoiser_{config.run_tag}_{config.context_top_k}_{config.context_temperature}_{config.support_eta}_best.pt")
    latest_path = os.path.join(config.PATH_MOD, f"context_{config.data.name}_supported_denoiser_{config.run_tag}_{config.context_top_k}_{config.context_temperature}_{config.support_eta}_latest.pt")

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(support_module.parameters()),
        lr=config.lr,
        weight_decay=config.wd
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    print("Trainable parameters:", sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in support_module.parameters()))
    config.logger.write(
        "      |-----Train Loss------|--Context Support--|----Val Future----|----Val History---|\n",
        is_terminal=True
    )
    config.logger.write(
        f"Epoch | Loss    Ldiff   Lctx    Support CSGU   | Val MAE  Val RMSE  | MAE      RMSE      Time | eta={config.support_eta}\n",
        is_terminal=True
    )

    if config.eval_only:
        ckpt_path = config.eval_ckpt or best_path
        checkpoint = torch.load(ckpt_path, map_location=config.device)
        model.load_state_dict(checkpoint["model"])
        support_module.load_state_dict(checkpoint["support_module"])
        evaluate(
            model,
            support_module,
            test_loader,
            clean_data,
            config,
            n_samples=config.n_samples,
            save_path=config.PATH_FORECAST + f"result_context_supported_test_{config.run_tag}_{config.context_top_k}_{config.context_temperature}_{config.support_eta}.npy",
            prediction_save_path=config.PATH_FORECAST + f"x_hat_multi_{config.data.name}_context_supported_test_{config.run_tag}_{config.context_top_k}_{config.context_temperature}_{config.support_eta}.npy",
        )
        return

    best_mae = np.inf
    best_epoch = -1
    for epoch in range(config.epoch):
        model.train()
        support_module.train()
        start_time = timer()
        avg_loss = avg_diff = avg_ctx = avg_support = avg_csgu = 0.0
        n = 0

        for i, batch in enumerate(train_loader):
            future, x, x_masked, time_ctx, node_ctx, sample_idx = batch_to_tensors(batch, config.device)
            grain = support_module(time_ctx, node_ctx, sample_indices=sample_idx)
            rho = grain["support_degree"].detach()
            l_diff = 10.0 * model.loss(
                x,
                x_masked,
                context_cond=grain["context_cond"],
                support_weight=rho,
                support_eta=config.support_eta
            )
            l_ctx, ctx_log = support_losses(
                grain,
                future,
                lambda_pred=config.lambda_ctx_pred,
                lambda_proto=config.lambda_ctx_proto
            )
            loss = l_diff + l_ctx

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(support_module.parameters()), 5.0)
            optimizer.step()

            n += 1
            avg_loss += (loss.item() - avg_loss) / n
            avg_diff += (l_diff.item() - avg_diff) / n
            avg_ctx += (l_ctx.item() - avg_ctx) / n
            avg_support += (float(ctx_log["support"]) - avg_support) / n
            avg_csgu += (float(ctx_log["csgu"]) - avg_csgu) / n

            progress = epoch + (i + 1) / len(train_loader)
            train_elapsed = timer() - start_time
            progress_message = (
                f"{progress:6.1f}| {avg_loss:<7.4f} {avg_diff:<7.4f} {avg_ctx:<7.4f} "
                f"{avg_support:<7.4f} {avg_csgu:<7.4f} | training... {train_elapsed:.1f}s"
            )
            print("\r" + progress_message, end="", flush=True)

        print()

        elapsed = timer() - start_time
        do_val = (epoch + 1) % config.val_interval == 0 or epoch == config.epoch - 1
        if do_val:
            val_info = evaluate(model, support_module, val_loader, clean_data, config, n_samples=1)
            scheduler.step(val_info["mae"])
            message = (
                f"{epoch:5d} | {avg_loss:<7.4f} {avg_diff:<7.4f} {avg_ctx:<7.4f} "
                f"{avg_support:<7.4f} {avg_csgu:<7.4f} | "
                f"{val_info['mae']:<8.2f} {val_info['rmse']:<9.2f} | "
                f"{val_info['history_mae']:<8.2f} {val_info['history_rmse']:<9.2f} {elapsed:.1f}s\n"
            )
        else:
            message = (
                f"{epoch:5d} | {avg_loss:<7.4f} {avg_diff:<7.4f} {avg_ctx:<7.4f} "
                f"{avg_support:<7.4f} {avg_csgu:<7.4f} | "
                f"{'skip':<8} {'skip':<9} | "
                f"{'skip':<8} {'skip':<9} {elapsed:.1f}s\n"
            )
        config.logger.write(message, is_terminal=True)

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "support_module": support_module.state_dict(),
            "config": checkpoint_config(config),
        }
        torch.save(checkpoint, latest_path)
        if do_val and val_info["mae"] < best_mae:
            best_mae = val_info["mae"]
            best_epoch = epoch
            torch.save(checkpoint, best_path)
            print("Saved best model:", best_path)

        if do_val and epoch - best_epoch > config.early_stop:
            break

    checkpoint = torch.load(best_path, map_location=config.device)
    model.load_state_dict(checkpoint["model"])
    support_module.load_state_dict(checkpoint["support_module"])
    evaluate(
        model,
        support_module,
        test_loader,
        clean_data,
        config,
        n_samples=config.n_samples,
        save_path=config.PATH_FORECAST + f"result_{config.data.name}_context_supported_test_{config.run_tag}eta_1_{config.context_top_k}_{config.context_temperature}_{config.support_eta}.npy",
        prediction_save_path=config.PATH_FORECAST + f"x_hat_multi_{config.data.name}_context_supported_test_{config.run_tag}eta_1_{config.context_top_k}_{config.context_temperature}_{config.support_eta}.npy",
    )


if __name__ == "__main__":
    main(get_params())

