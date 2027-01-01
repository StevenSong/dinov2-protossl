# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import argparse
import copy
import json
import logging
import math
import os
from functools import partial

from fvcore.common.checkpoint import PeriodicCheckpointer
import numpy as np
import torch

from dinov2.data import SamplerType, make_data_loader, make_dataset
from dinov2.data import collate_data_and_cast, DataAugmentationDINO, CellAugmentationDINO, CXRAugmentationDINO, MaskingGenerator
import dinov2.distributed as distributed
from dinov2.fsdp import FSDPCheckpointer
from dinov2.logging import MetricLogger
from dinov2.utils.config import setup
from dinov2.utils.utils import CosineScheduler

from dinov2.train.ssl_meta_arch import SSLMetaArch


torch.backends.cuda.matmul.allow_tf32 = True  # PyTorch 1.12 sets this to False by default
logger = logging.getLogger("dinov2")
# what the run read, from a dataset that has a data_record (CXRPretrain); the export copies it into its meta
DATA_RECORD_FILE = "data_manifest.json"


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("DINOv2 training", add_help=add_help)
    parser.add_argument("--config-file", default="", metavar="FILE", help="path to config file")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Whether to not attempt to resume from the checkpoint directory. ",
    )
    parser.add_argument("--eval-only", action="store_true", help="perform evaluation only")
    parser.add_argument("--eval", type=str, default="", help="Eval type to perform")
    parser.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. For Yacs configs, use
space-separated "PATH.KEY VALUE" pairs.
For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="",
        type=str,
        help="Output directory to save logs and checkpoints",
    )

    return parser


def build_optimizer(cfg, params_groups):
    return torch.optim.AdamW(params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))


def build_schedulers(cfg):
    def iterations(epochs):
        # to whole iterations: a short schedule's warmups and freezes can be fractions of an epoch
        return round(epochs * cfg.train.OFFICIAL_EPOCH_LENGTH)

    lr = dict(
        base_value=cfg.optim["lr"],
        final_value=cfg.optim["min_lr"],
        total_iters=iterations(cfg.optim["epochs"]),
        warmup_iters=iterations(cfg.optim["warmup_epochs"]),
        start_warmup_value=0,
    )
    wd = dict(
        base_value=cfg.optim["weight_decay"],
        final_value=cfg.optim["weight_decay_end"],
        total_iters=iterations(cfg.optim["epochs"]),
    )
    momentum = dict(
        base_value=cfg.teacher["momentum_teacher"],
        final_value=cfg.teacher["final_momentum_teacher"],
        total_iters=iterations(cfg.optim["epochs"]),
    )
    teacher_temp = dict(
        base_value=cfg.teacher["teacher_temp"],
        final_value=cfg.teacher["teacher_temp"],
        total_iters=iterations(cfg.teacher["warmup_teacher_temp_epochs"]),
        warmup_iters=iterations(cfg.teacher["warmup_teacher_temp_epochs"]),
        start_warmup_value=cfg.teacher["warmup_teacher_temp"],
    )

    lr_schedule = CosineScheduler(**lr)
    wd_schedule = CosineScheduler(**wd)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temp)
    head_teacher_temp = cfg.proto.head_teacher_temp
    head_warmup_teacher_temp = cfg.proto.head_warmup_teacher_temp
    teacher_temp.update(
        base_value=cfg.teacher["teacher_temp"] if head_teacher_temp is None else head_teacher_temp,
        final_value=cfg.teacher["teacher_temp"] if head_teacher_temp is None else head_teacher_temp,
        start_warmup_value=(
            cfg.teacher["warmup_teacher_temp"] if head_warmup_teacher_temp is None else head_warmup_teacher_temp
        ),
    )
    head_teacher_temp_schedule = CosineScheduler(**teacher_temp)
    last_layer_lr_schedule = CosineScheduler(**lr)

    # mimicking the original schedules
    last_layer_lr_schedule.schedule[: iterations(cfg.optim["freeze_last_layer_epochs"])] = 0
    backbone_lr_schedule = backbone_lr_schedule_from(
        lr_schedule,
        frozen_iters=iterations(cfg.optim["freeze_backbone_epochs"]),
        warmup_iters=iterations(cfg.optim["warmup_epochs"]),
    )

    logger.info("Schedulers ready.")

    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        head_teacher_temp_schedule,
        last_layer_lr_schedule,
        backbone_lr_schedule,
    )


def backbone_lr_schedule_from(lr_schedule, *, frozen_iters, warmup_iters):
    """
    ProtoSSL (ProtoViT's warm stage): the student backbone's lr, 0 for frozen_iters, then ramped linearly over
    warmup_iters back to lr_schedule (a copy of it, the same object when frozen_iters is 0)
    """
    if frozen_iters <= 0:
        return lr_schedule
    out = copy.deepcopy(lr_schedule)
    schedule = out.schedule
    frozen_iters = min(frozen_iters, len(schedule))
    schedule[:frozen_iters] = 0
    ramp = np.arange(1, len(schedule) - frozen_iters + 1) / max(warmup_iters, 1)
    schedule[frozen_iters:] *= np.minimum(ramp, 1.0)
    return out


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr, backbone_lr=None):
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        group_lr = lr
        if is_last_layer:
            group_lr = last_layer_lr
        elif backbone_lr is not None and param_group.get("is_backbone", False):
            group_lr = backbone_lr
        param_group["lr"] = group_lr * lr_multiplier


def do_test(cfg, model, iteration):
    new_state_dict = model.teacher.state_dict()

    if distributed.is_main_process():
        iterstring = str(iteration)
        eval_dir = os.path.join(cfg.train.output_dir, "eval", iterstring)
        os.makedirs(eval_dir, exist_ok=True)
        # save teacher checkpoint
        teacher_ckp_path = os.path.join(eval_dir, "teacher_checkpoint.pth")
        torch.save({"teacher": new_state_dict}, teacher_ckp_path)


def record_data(cfg, dataset):
    record = getattr(dataset, "data_record", None)
    if record is None or not distributed.is_main_process():
        return
    path = os.path.join(cfg.train.output_dir, DATA_RECORD_FILE)
    if os.path.exists(path):
        # a resumed run must train on the data it started on
        with open(path) as f:
            recorded = json.load(f)
        if recorded != record:
            raise ValueError(f"{path} records {recorded}, this run reads {record}")
        return
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    logger.info(f"data: {record}")


def write_head_usage(cfg, model, iteration, start_iter):
    # train.head_usage: the epoch that ends at iteration, appended to head_usage.json (one JSON object per line, as
    # training_metrics.json, so stage_run's rewind cuts both). iterations: those counted, fewer than the epoch's after
    # a resume within it
    stats = model.head_usage_record()
    epoch_length = cfg.train.OFFICIAL_EPOCH_LENGTH
    if stats is None or not distributed.is_main_process():
        return
    record = {
        "iteration": iteration,
        "epoch": (iteration + 1) // epoch_length,
        "iterations": iteration + 1 - max(start_iter, iteration + 1 - epoch_length),
        **stats,
    }
    with open(os.path.join(cfg.train.output_dir, "head_usage.json"), "a") as f:
        f.write(json.dumps(record) + "\n")
    logger.info(f"head usage: {record}")


def end_iteration(cfg, max_iter):
    # the number of iterations a run trains (train.stop_iteration + 1, else the schedule's max_iter)
    stop = cfg.train.stop_iteration
    if stop is None:
        return max_iter
    period = cfg.evaluation.eval_period_iterations
    if not 0 <= stop < max_iter or period <= 0 or (stop + 1) % period:
        raise ValueError(
            f"train.stop_iteration {stop} must be a teacher checkpoint iteration (evaluation.eval_period_iterations"
            f" {period}) before the schedule's end ({max_iter})"
        )
    return stop + 1


def do_train(cfg, model, resume=False):
    model.train()
    inputs_dtype = torch.half
    fp16_scaler = model.fp16_scaler  # for mixed precision training

    # setup optimizer

    optimizer = build_optimizer(cfg, model.get_params_groups())
    (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        head_teacher_temp_schedule,
        last_layer_lr_schedule,
        backbone_lr_schedule,
    ) = build_schedulers(cfg)

    # checkpointer
    checkpointer = FSDPCheckpointer(model, cfg.train.output_dir, optimizer=optimizer, save_to_disk=True)

    start_iter = checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume).get("iteration", -1) + 1

    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    max_iter = cfg.optim.epochs * OFFICIAL_EPOCH_LENGTH
    # iterations this run trains through; the schedules keep max_iter
    end_iter = end_iteration(cfg, max_iter)

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer,
        period=3 * OFFICIAL_EPOCH_LENGTH,
        max_iter=max_iter,
        max_to_keep=3,
    )

    # setup data preprocessing

    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    n_tokens = (img_size // patch_size) ** 2
    mask_generator = MaskingGenerator(
        input_size=(img_size // patch_size, img_size // patch_size),
        max_num_patches=0.5 * img_size // patch_size * img_size // patch_size,
    )

    if cfg.train.cell_augmentation:
        data_transform = CellAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
        )
    elif cfg.train.cxr_augmentation:
        data_transform = CXRAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
            tone_curve_sd=cfg.train.cxr_tone_curve_sd,
            spectrum_sd=cfg.train.cxr_spectrum_sd,
        )
    else:
        data_transform = DataAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
        )

    # ProtoSSL: per-source centering and train.head_usage need each sample's source dataset, the dataset's target
    # (CXRPretrain only)
    per_source = cfg.train.centering == "sinkhorn_knopp_per_source" or cfg.train.head_usage
    collate_fn = partial(
        collate_data_and_cast,
        mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
        mask_probability=cfg.ibot.mask_sample_probability,
        n_tokens=n_tokens,
        mask_generator=mask_generator,
        dtype=inputs_dtype,
        with_sources=per_source,
    )

    # setup data loader

    dataset = make_dataset(
        dataset_str=cfg.train.dataset_path,
        transform=data_transform,
        target_transform=None if per_source else lambda _: (),
    )
    record_data(cfg, dataset)
    # sampler_type = SamplerType.INFINITE
    sampler_type = SamplerType.SHARDED_INFINITE
    data_loader = make_data_loader(
        dataset=dataset,
        batch_size=cfg.train.batch_size_per_gpu,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        # distinct per (train.seed, resume iteration); train.seed 0 keeps DINOv2's seed=start_iter
        seed=cfg.train.seed * 1_000_000 + start_iter,
        sampler_type=sampler_type,
        sampler_advance=0,  # TODO(qas): fix this -- start_iter * cfg.train.batch_size_per_gpu,
        drop_last=True,
        collate_fn=collate_fn,
    )

    # training loop

    iteration = start_iter

    logger.info("Starting training from iteration {}".format(start_iter))
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    header = "Training"

    for data in metric_logger.log_every(
        data_loader,
        10,
        header,
        end_iter,
        start_iter,
    ):
        current_batch_size = data["collated_global_crops"].shape[0] / 2
        if iteration > end_iter:
            return

        # apply schedules

        lr = lr_schedule[iteration]
        wd = wd_schedule[iteration]
        mom = momentum_schedule[iteration]
        teacher_temp = teacher_temp_schedule[iteration]
        last_layer_lr = last_layer_lr_schedule[iteration]
        backbone_lr = backbone_lr_schedule[iteration]
        apply_optim_scheduler(optimizer, lr, wd, last_layer_lr, backbone_lr)

        # compute losses

        optimizer.zero_grad(set_to_none=True)
        loss_dict = model.forward_backward(
            data,
            teacher_temp=teacher_temp,
            head_teacher_temp=head_teacher_temp_schedule[iteration],
            centering=model.centering_at(iteration),
        )

        # clip gradients

        if fp16_scaler is not None:
            if cfg.optim.clip_grad:
                fp16_scaler.unscale_(optimizer)
                for v in model.student.values():
                    v.clip_grad_norm_(cfg.optim.clip_grad)
            fp16_scaler.step(optimizer)
            fp16_scaler.update()
        else:
            if cfg.optim.clip_grad:
                for v in model.student.values():
                    v.clip_grad_norm_(cfg.optim.clip_grad)
            optimizer.step()

        # perform teacher EMA update

        model.update_teacher(mom)

        # logging

        if distributed.get_global_size() > 1:
            for v in loss_dict.values():
                torch.distributed.all_reduce(v)
        loss_dict_reduced = {k: v.item() / distributed.get_global_size() for k, v in loss_dict.items()}

        if math.isnan(sum(loss_dict_reduced.values())):
            logger.info("NaN detected")
            raise AssertionError
        losses_reduced = sum(loss for k, loss in loss_dict_reduced.items() if not k.startswith("diag_"))

        metric_logger.update(lr=lr)
        metric_logger.update(wd=wd)
        metric_logger.update(mom=mom)
        metric_logger.update(last_layer_lr=last_layer_lr)
        if cfg.optim.freeze_backbone_epochs > 0:
            metric_logger.update(backbone_lr=backbone_lr)
        metric_logger.update(current_batch_size=current_batch_size)
        metric_logger.update(total_loss=losses_reduced, **loss_dict_reduced)

        if cfg.train.head_usage and (iteration + 1) % OFFICIAL_EPOCH_LENGTH == 0:
            write_head_usage(cfg, model, iteration, start_iter)

        # checkpointing and testing

        if cfg.evaluation.eval_period_iterations > 0 and (iteration + 1) % cfg.evaluation.eval_period_iterations == 0:
            do_test(cfg, model, f"training_{iteration}")
            torch.cuda.synchronize()
        periodic_checkpointer.step(iteration)
        # train.stop_iteration off the periodic checkpoints (every 3 epochs): a full checkpoint there too, so the run
        # resumes into its full schedule from where it stopped, not from the periodic one before
        if iteration + 1 == end_iter < max_iter and (iteration + 1) % periodic_checkpointer.period:
            checkpointer.save(f"model_{iteration:07d}", iteration=iteration)

        iteration = iteration + 1
    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def main(args):
    cfg = setup(args)

    model = SSLMetaArch(cfg).to(torch.device("cuda"))
    model.prepare_for_distributed_training()

    logger.info("Model:\n{}".format(model))
    if args.eval_only:
        iteration = (
            FSDPCheckpointer(model, save_dir=cfg.train.output_dir)
            .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
            .get("iteration", -1)
            + 1
        )
        return do_test(cfg, model, f"manual_{iteration}")

    do_train(cfg, model, resume=not args.no_resume)


if __name__ == "__main__":
    args = get_args_parser(add_help=True).parse_args()
    main(args)
