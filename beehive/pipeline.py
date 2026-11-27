"""Pipeline: prepare -> train -> evaluate -> plots -> latent export (``python run_nn.py --help``)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .config import parse_args  # noqa: E402
from .data_prep import check_prepared_dataset, prepare_dataset  # noqa: E402


def _data_provenance(dataset, args, train_data) -> dict:
    return {
        "prepared_dir": str(dataset.directory),
        "prepare_config": dataset.config,
        "columns": args.columns,
        "train_blocks_fraction": args.train_blocks_fraction,
        "train_rows": int(train_data.splits["train"].size),
    }


def main(argv: list[str] | None = None) -> None:
    # Never fail on characters the console code page lacks (Windows).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parse_args(argv)
    if args.skip_prepare:
        check_prepared_dataset(args)
    else:
        prepare_dataset(args)
    if args.prepare_only:
        return

    # Heavy imports only when a model stage runs.
    from mmvae import encode_latents, evaluate, load_checkpoint, resolve_device, save_latents, train

    from .dataset import BeehiveDataset
    from .modalities import build_configs
    from .report import report_evaluation
    from .run import Run

    dataset = BeehiveDataset.load(args.prepared_dir)
    if not args.skip_train:
        data, infos = dataset.view(args.modalities, args.columns)
        model_config, loss_config, train_config = build_configs(args, infos)
        if args.train_blocks_fraction < 1.0:
            data = dataset.with_training_blocks(data, args.train_blocks_fraction, args.split_random_state)
            print(f"Training on {args.train_blocks_fraction:.0%} of the training day blocks ({data.splits['train'].size} rows).")
        train(model_config, loss_config, train_config, data, args.models_dir, metadata={"data": _data_provenance(dataset, args, data)})
    if args.skip_evaluate and args.skip_plots and not args.export_latents:
        return

    device = resolve_device(args.device)
    model, meta = load_checkpoint(args.models_dir / "model_best.pt", map_location=device)
    model.to(device)
    trained = meta["train_config"]
    columns = meta.get("data", {}).get("columns", {})
    for key, used in (("context_len", trained["context_len"]), ("horizon", trained["horizon"]), ("columns", columns)):
        if used != getattr(args, key):
            print(f"Note: using the checkpoint's {key} = {used} (command line: {getattr(args, key)}).")
    data, infos = dataset.view(model.names, columns)
    for spec in model.config.modalities:
        if data.dims[spec.name] != spec.dim:
            raise ValueError(f"The model expects modality '{spec.name}' with {spec.dim} features; {args.prepared_dir} provides {data.dims[spec.name]}.")
    run = Run(args, dataset, model, device, trained["context_len"], trained["horizon"], data, infos)
    print(f"\nUsing {args.models_dir / 'model_best.pt'} (epoch {meta['epoch']}), modalities {list(model.names)}")

    evaluation = None
    if not args.skip_evaluate:
        origins = run.origins(max_windows=args.max_eval_windows)
        evaluation = evaluate(model, run.data, origins, run.context_len, run.horizon, args.eval_batch_size, device)
        report_evaluation(run, evaluation, args.output_dir)
    if not args.skip_plots:
        from .plots import plot_experiment

        plot_experiment(run, evaluation)
        if not args.skip_latent_plots:
            from .latent_plots import plot_latent_space

            plot_latent_space(run)
    if args.export_latents:
        latents, times = {}, {}
        for split in run.data.splits:
            origins = run.origins(split, horizon=0)
            if origins.size:
                latents[split] = encode_latents(model, run.data, origins, run.context_len, args.eval_batch_size, device)
                times[split] = dataset.times[origins]
        args.output_dir.mkdir(parents=True, exist_ok=True)
        save_latents(args.output_dir / "latents.npz", latents, times)
        print(f"Saved latents of {sum(lat.origins.size for lat in latents.values())} windows to {args.output_dir / 'latents.npz'}")
    print("\nPipeline complete.")
