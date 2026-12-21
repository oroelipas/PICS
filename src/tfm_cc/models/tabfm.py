"""Load the native TabFM classification backend."""

from pathlib import Path


_TABFM_SAFETENSORS_CACHE = {}


def tabfm_classification_config(tabfm_model):
    """Pinned v1.0.0 architecture; support the loader API removed in tabfm1.0.1.

    Fallback matches classification/config.json at HF revision
    77cb9cc1b4fd3a9c77fbb9552c218200bb4dab83.
    """
    if hasattr(tabfm_model, "ClassificationConfig"):
        return tabfm_model.ClassificationConfig().to_dict()
    return dict(embed_dim=256, max_classes=10, col_num_blocks=3,
                col_nhead=4, col_num_inds=256, row_num_blocks=3,
                row_nhead=8, row_num_cls=8, icl_num_blocks=24,
                icl_nhead=8, ff_factor=4, feature_group_size=3,
                num_freq=32, decoder_hidden=None, is_classifier=True)


def load_tabfm_pytorch(tabfm_model, checkpoint_path, device, use_cache):
    """Use TabFM's loader, with a pinned safetensors-layout compatibility path."""
    try:
        import inspect
        kwargs = {"dtype": None} if "dtype" in inspect.signature(tabfm_model.load).parameters else {}
        return tabfm_model.load(
            **kwargs,
            model_type="classification",
            checkpoint_path=checkpoint_path,
            device=device,
            use_cache=use_cache,
        )
    except FileNotFoundError:
        if checkpoint_path is None:
            from huggingface_hub import hf_hub_download

            checkpoint = Path(
                hf_hub_download(
                    repo_id=tabfm_model.HF_REPO_ID,
                    filename="classification/model.safetensors",
                )
            )
        else:
            checkpoint = Path(checkpoint_path)
            candidates = (
                checkpoint / "classification" / "model.safetensors",
                checkpoint / "model.safetensors",
            ) if checkpoint.is_dir() else (checkpoint,)
            checkpoint = next((path for path in candidates if path.is_file()), checkpoint)
        if not checkpoint.is_file() or checkpoint.suffix != ".safetensors":
            raise
        cache_key = (str(checkpoint.resolve()), device)
        if use_cache and cache_key in _TABFM_SAFETENSORS_CACHE:
            return _TABFM_SAFETENSORS_CACHE[cache_key]

        from safetensors.torch import load_file

        model = tabfm_model.TabFM(**tabfm_classification_config(tabfm_model))
        model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
        if device is not None:
            model = model.to(device)
        model.eval()
        if use_cache:
            _TABFM_SAFETENSORS_CACHE[cache_key] = model
        return model
