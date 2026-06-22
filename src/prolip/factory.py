"""
Reference code: https://github.com/mlfoundations/open_clip/blob/v2.24.0/src/open_clip/factory.py
"""
"""
1. Model Configuration Management:
_rescan_model_configs: Scans for JSON configuration files in predefined paths and loads them into _MODEL_CONFIGS.
Ensures that only valid configurations (with required keys like embed_dim, vision_cfg, and text_cfg) are loaded.
list_models: Returns a list of available model names based on the loaded configurations.
add_model_config: Adds a new configuration file or directory to the registry and rescans for configurations.
get_model_config: Retrieves the configuration for a specific model by name.
2. Model Creation:
create_model: The main function for creating models. It: Loads the model configuration. Initializes the appropriate model class (CLIP, CustomTextCLIP, or ProLIP) based on the configuration.
Handles precision settings (e.g., fp32, fp16, bf16) and converts weights if necessary. Loads pretrained weights from a checkpoint if provided. Sets up preprocessing configurations for the model.
create_model_and_transforms: Extends create_model by also creating preprocessing pipelines for training and validation.
create_model_from_pretrained: A simplified version of create_model_and_transforms for loading pretrained models and their preprocessing pipelines.
3. Loss Function Creation:
create_loss: Creates the appropriate loss function based on the task: ProLIPLoss for ProLIP tasks.SigLipLoss for SigLip tasks.ClipLoss for standard CLIP tasks.
Configures the loss function with arguments like rank, world_size, and task-specific parameters.
4. Preprocessing and Tokenization:
get_tokenizer: Creates a tokenizer for text based on the model configuration.
Supports Hugging Face tokenizers (HFTokenizer) and custom configurations.
image_transform_v2: Used in create_model_and_transforms to create image preprocessing pipelines for training and validation.
5. Checkpoint Management:
load_state_dict: Loads a state dictionary from a checkpoint file. Handles different checkpoint formats (e.g., PyTorch state dictionaries, TorchScript modules).
convert_key: Converts keys in a state dictionary to match the model's expected format (e.g., renaming layers, handling normalization layers).
load_checkpoint: Loads a checkpoint into a model.
Handles compatibility issues (e.g., resizing positional embeddings, converting keys) and logs any mismatches.
6. Utility Functions:
resize_pos_embed and resize_text_pos_embed: Resize positional embeddings in the state dictionary to match the model's expected size.
convert_weights_to_lp: Converts model weights to low precision (e.g., fp16, bf16) for memory efficiency.
set_model_preprocess_cfg:  Sets preprocessing configurations (e.g., image size, normalization parameters) in the model.
"""

import json
import logging
import re
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

from .model import ProLIP, convert_weights_to_lp, \
    get_cast_dtype, resize_prolip_pos_embed, resize_prolip_text_pos_embed, resize_prolip_tok_embed, set_model_preprocess_cfg
from .clip_model import CLIP, CustomTextCLIP, convert_to_custom_text_state_dict
from .loss import ProLIPLoss
from .clip_loss import ClipLoss, SigLipLoss
from .transform import image_transform_v2, AugmentationCfg, PreprocessCfg, merge_preprocess_dict, merge_preprocess_kwargs
from .tokenizer import HFTokenizer, DEFAULT_CONTEXT_LENGTH

_MODEL_CONFIG_PATHS = [Path(__file__).parent / "model_configs/"]
_MODEL_CONFIGS = {}  # directory (model_name: config) of model architecture configs


def _natural_key(string_):
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', string_.lower())]


def _rescan_model_configs():
    global _MODEL_CONFIGS

    config_ext = ('.json',)
    config_files = []
    for config_path in _MODEL_CONFIG_PATHS:
        if config_path.is_file() and config_path.suffix in config_ext:
            config_files.append(config_path)
        elif config_path.is_dir():
            for ext in config_ext:
                config_files.extend(config_path.glob(f'*{ext}'))

    for cf in config_files:
        with open(cf, 'r') as f:
            model_cfg = json.load(f)
            if all(a in model_cfg for a in ('embed_dim', 'vision_cfg', 'text_cfg')):
                _MODEL_CONFIGS[cf.stem] = model_cfg

    _MODEL_CONFIGS = {k: v for k, v in sorted(_MODEL_CONFIGS.items(), key=lambda x: _natural_key(x[0]))}


_rescan_model_configs()  # initial populate of model config registry


def list_models():
    """ enumerate available model architectures based on config files """
    return list(_MODEL_CONFIGS.keys())


def add_model_config(path):
    """ add model config path or file and update registry """
    if not isinstance(path, Path):
        path = Path(path)
    _MODEL_CONFIG_PATHS.append(path)
    _rescan_model_configs()


def get_model_config(model_name):
    if model_name in _MODEL_CONFIGS:
        return deepcopy(_MODEL_CONFIGS[model_name])
    else:
        return None


def get_tokenizer(
        model_name: str = '',
        context_length: Optional[int] = None,
        **kwargs,
):
    config = get_model_config(model_name)
    assert config is not None, f"No valid model config found for {model_name}."

    text_config = config.get('text_cfg', {})
    if 'tokenizer_kwargs' in text_config:
        tokenizer_kwargs = dict(text_config['tokenizer_kwargs'], **kwargs)
    else:
        tokenizer_kwargs = kwargs

    if context_length is None:
        context_length = text_config.get('context_length', DEFAULT_CONTEXT_LENGTH)

    if 'hf_tokenizer_name' in text_config:
        tokenizer = HFTokenizer(
            text_config['hf_tokenizer_name'],
            context_length=context_length,
            **tokenizer_kwargs,
        )
    else:
        raise ValueError("simple tokenizer is not supported.")

    return tokenizer


def load_state_dict(checkpoint_path: str, map_location='cpu'):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif isinstance(checkpoint, torch.jit.ScriptModule):
        state_dict = checkpoint.state_dict()
        for key in ["input_resolution", "context_length", "vocab_size"]:
            state_dict.pop(key, None)
    else:
        state_dict = checkpoint
    if next(iter(state_dict.items()))[0].startswith('module'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    return state_dict


def convert_key(key):
    # Replace visual.trunk.blocks with visual.transformer.resblocks
    if key == 'visual.trunk.pos_embed':
        return 'visual.positional_embedding'
    elif key == 'visual.trunk.patch_embed.proj.weight':
        return 'visual.conv1.weight'
    key = key.replace('visual.trunk.blocks', 'visual.transformer.resblocks')

    # Handle normalization layers
    key = key.replace('.norm1', '.ln_1')
    key = key.replace('.norm2', '.ln_2')

    # Handle attention projection layers
    key = key.replace('.attn.qkv.weight', '.attn.in_proj_weight')
    key = key.replace('.attn.qkv.bias', '.attn.in_proj_bias')
    key = key.replace('.attn.proj.weight', '.attn.out_proj.weight')
    key = key.replace('.attn.proj.bias', '.attn.out_proj.bias')

    # Handle fully connected layers in MLP
    key = key.replace('.mlp.fc1.weight', '.mlp.c_fc.weight')
    key = key.replace('.mlp.fc1.bias', '.mlp.c_fc.bias')
    key = key.replace('.mlp.fc2.weight', '.mlp.c_proj.weight')
    key = key.replace('.mlp.fc2.bias', '.mlp.c_proj.bias')

    return key


def load_checkpoint(model, checkpoint_path, strict=True, force_resize=False, n_cls=2):
    state_dict = load_state_dict(checkpoint_path)
    # detect old format and make compatible with new format
    if 'positional_embedding' in state_dict and not hasattr(model, 'positional_embedding'):
        state_dict = convert_to_custom_text_state_dict(state_dict)
    # If loading a non-SigLIP model for SigLIP training. See https://github.com/mlfoundations/open_clip/issues/712
    if 'logit_bias' not in state_dict and model.logit_bias is not None:
        # XXX updated 0 -> -10
        state_dict["logit_bias"] = -10 * torch.ones_like(state_dict["logit_scale"])
        # XXX added
        state_dict["logit_scale"] = np.log(10) * torch.ones_like(state_dict["logit_scale"])
    # Certain text transformers no longer expect position_ids after transformers==4.31
    position_id_key = 'text.transformer.embeddings.position_ids'
    if position_id_key in state_dict and not hasattr(model, position_id_key):
        del state_dict[position_id_key]
    prev_keys = set(state_dict.keys())
    state_dict = {convert_key(k): v for k, v in state_dict.items()}
    converted_keys = set(state_dict.keys())

    do_resize = False
    if prev_keys != converted_keys:
        do_resize = True
    if force_resize:
        do_resize = True
    if do_resize:
        if n_cls:
            # XXX
            resize_pos_embed(state_dict, model)
        resize_text_pos_embed(state_dict, model, n_cls=n_cls)
        resize_tok_embed(state_dict, model)
    else:
        logging.info("Skipping resize....")

    if prev_keys != converted_keys:
        logging.info("Local state dict and model state dict have different key names. Set strict load False")
        strict = False
    try:
        incompatible_keys = model.load_state_dict(state_dict, strict=strict)
    except RuntimeError:
        import traceback
        logging.error(traceback.format_exc())
        logging.info("Local state dict and model state dict have different key names. Set strict load False")
        strict = False
        incompatible_keys = model.load_state_dict(state_dict, strict=strict)
    return incompatible_keys


def create_model(
        model_name: str,
        pretrained: Optional[str] = None,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_custom_text: bool = False,
        force_patch_dropout: Optional[float] = None,
        force_image_size: Optional[Union[int, Tuple[int, int]]] = None,
        force_preprocess_cfg: Optional[Dict[str, Any]] = None,
        pretrained_image: bool = False,
        pretrained_hf: bool = True,
        cache_dir: Optional[str] = None,
        output_dict: Optional[bool] = None,
        require_pretrained: bool = False,
        force_resize_pos_emb: bool = False,
        n_cls: int = 2,
        **model_kwargs,
):
    force_preprocess_cfg = force_preprocess_cfg or {}
    preprocess_cfg = asdict(PreprocessCfg())
    model_name = model_name.replace('/', '-')  # for callers using old naming with / in ViT names
    checkpoint_path = None
    model_cfg = None

    if isinstance(device, str):
        device = torch.device(device)

    model_cfg = model_cfg or get_model_config(model_name)
    if model_cfg is not None:
        logging.info(f'Loaded {model_name} model config.')
    else:
        logging.error(f'Model config for {model_name} not found; available models {list_models()}.')
        raise RuntimeError(f'Model config for {model_name} not found.')

    if force_quick_gelu:
        # override for use of QuickGELU on non-OpenAI transformer models
        model_cfg["quick_gelu"] = True

    if force_patch_dropout is not None:
        # override the default patch dropout value
        model_cfg["vision_cfg"]["patch_dropout"] = force_patch_dropout

    if force_image_size is not None:
        # override model config's image size
        model_cfg["vision_cfg"]["image_size"] = force_image_size

    is_timm_model = 'timm_model_name' in model_cfg.get('vision_cfg', {})
    if pretrained_image:
        if is_timm_model:
            # pretrained weight loading for timm models set via vision_cfg
            model_cfg['vision_cfg']['timm_model_pretrained'] = True
        else:
            assert False, 'pretrained image towers currently only supported for timm models'

    # cast_dtype set for fp16 and bf16 (manual mixed-precision), not set for 'amp' or 'pure' modes
    cast_dtype = get_cast_dtype(precision)
    is_hf_model = 'hf_model_name' in model_cfg.get('text_cfg', {})
    if is_hf_model:
        # load pretrained weights for HF text model IFF no CLIP weights being loaded
        model_cfg['text_cfg']['hf_model_pretrained'] = pretrained_hf and not pretrained
    custom_text = model_cfg.pop('custom_text', False) or force_custom_text or is_hf_model

    model_cfg = dict(model_cfg, **model_kwargs)  # merge cfg dict w/ kwargs (kwargs overrides cfg)

    # NOTE Default mode: ProLIP
    if custom_text == "CLIP":
        model = CLIP(**model_cfg, cast_dtype=cast_dtype)
    elif custom_text:
        model = CustomTextCLIP(**model_cfg, cast_dtype=cast_dtype)
    else:
        model = ProLIP(**model_cfg, cast_dtype=cast_dtype)

    if precision in ("fp16", "bf16"):
        dtype = torch.float16 if 'fp16' in precision else torch.bfloat16
        # manual mixed precision that matches original OpenAI behaviour
        if is_timm_model:
            # FIXME this is a bit janky, create timm based model in low-precision and
            # then cast only LayerNormFp32 instances back to float32 so they don't break.
            # Why? The convert_weights_to_lp fn only works with native models.
            model.to(device=device, dtype=dtype)
            from .transformer import LayerNormFp32

            def _convert_ln(m):
                if isinstance(m, LayerNormFp32):
                    m.weight.data = m.weight.data.to(torch.float32)
                    m.bias.data = m.bias.data.to(torch.float32)
            model.apply(_convert_ln)
        else:
            model.to(device=device)
            convert_weights_to_lp(model, dtype=dtype)
    elif precision in ("pure_fp16", "pure_bf16"):
        dtype = torch.float16 if 'fp16' in precision else torch.bfloat16
        model.to(device=device, dtype=dtype)
    else:
        model.to(device=device)

    pretrained_loaded = False
    if pretrained:
        # pretrained: a pre-trained weight file endswith .pt
        checkpoint_path = pretrained

        if checkpoint_path:
            logging.info(f'Loading pretrained {model_name} weights ({pretrained}).')
            load_checkpoint(model, checkpoint_path, force_resize=force_resize_pos_emb, n_cls=n_cls)
        else:
            error_str = (
                f'Pretrained weights ({pretrained}) not found for model {model_name}.')
            logging.warning(error_str)
            raise RuntimeError(error_str)
        pretrained_loaded = True

    if require_pretrained and not pretrained_loaded:
        # callers of create_model_from_pretrained always expect pretrained weights
        raise RuntimeError(
            f'Pretrained weights were required for (model: {model_name}, pretrained: {pretrained}) but not loaded.')

    if output_dict and hasattr(model, "output_dict"):
        model.output_dict = True

    if jit:
        model = torch.jit.script(model)

    # set image preprocessing configuration in model attributes for convenience
    if getattr(model.visual, 'image_size', None) is not None:
        # use image_size set on model creation (via config or force_image_size arg)
        force_preprocess_cfg['size'] = model.visual.image_size
    set_model_preprocess_cfg(model, merge_preprocess_dict(preprocess_cfg, force_preprocess_cfg))

    return model


def create_loss(args):
    if args.prolip:
        assert not args.horovod, "Horovod not currently supported for ProLIP"
        return ProLIPLoss(
            rank=args.rank,
            world_size=args.world_size,
            ppcl_lambda=args.ppcl_lambda,
            siglip_lambda=args.siglip_lambda,
            vib_beta=args.vib_beta,
            inclusion_alpha=args.inclusion_alpha,
            inclusion_alpha_occ=args.inclusion_alpha_occ,
            inclusion_loss_eps=args.inclusion_eps,
            inclusion_loss_scale=args.inclusion_scale,
        )
    elif args.siglip:
        assert not args.horovod, "Horovod not currently supported for SigLip"
        return SigLipLoss(
            rank=args.rank,
            world_size=args.world_size,
        )
    return ClipLoss(
        local_loss=args.local_loss,
        gather_with_grad=args.gather_with_grad,
        cache_labels=True,
        rank=args.rank,
        world_size=args.world_size,
        use_horovod=args.horovod,
    )


def create_model_and_transforms(
        model_name: str,
        pretrained: Optional[str] = None,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_custom_text: bool = False,
        force_patch_dropout: Optional[float] = None,
        force_image_size: Optional[Union[int, Tuple[int, int]]] = None,
        image_mean: Optional[Tuple[float, ...]] = None,
        image_std: Optional[Tuple[float, ...]] = None,
        image_interpolation: Optional[str] = None,
        image_resize_mode: Optional[str] = None,  # only effective for inference
        aug_cfg: Optional[Union[Dict[str, Any], AugmentationCfg]] = None,
        pretrained_image: bool = False,
        pretrained_hf: bool = True,
        cache_dir: Optional[str] = None,
        output_dict: Optional[bool] = None,
        reinit_unc: Optional[bool] = False,
        force_resize_pos_emb: Optional[bool] = False,
        **model_kwargs,
):
    force_preprocess_cfg = merge_preprocess_kwargs(
        {}, mean=image_mean, std=image_std, interpolation=image_interpolation, resize_mode=image_resize_mode)

    model = create_model(
        model_name,
        pretrained,
        precision=precision,
        device=device,
        jit=jit,
        force_quick_gelu=force_quick_gelu,
        force_custom_text=force_custom_text,
        force_patch_dropout=force_patch_dropout,
        force_image_size=force_image_size,
        force_preprocess_cfg=force_preprocess_cfg,
        pretrained_image=pretrained_image,
        pretrained_hf=pretrained_hf,
        cache_dir=cache_dir,
        output_dict=output_dict,
        force_resize_pos_emb=force_resize_pos_emb,
        **model_kwargs,
    )

    pp_cfg = PreprocessCfg(**model.visual.preprocess_cfg)

    preprocess_train = image_transform_v2(
        pp_cfg,
        is_train=True,
        aug_cfg=aug_cfg,
    )
    preprocess_val = image_transform_v2(
        pp_cfg,
        is_train=False,
    )

    if reinit_unc:
        logging.info("Reinitialize uncertainty modules")
        model.visual.init_unc_parameters()
        model.text.init_unc_parameters()

    return model, preprocess_train, preprocess_val


def create_model_from_pretrained(
        model_name: str,
        pretrained: Optional[str] = None,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_custom_text: bool = False,
        force_image_size: Optional[Union[int, Tuple[int, int]]] = None,
        image_mean: Optional[Tuple[float, ...]] = None,
        image_std: Optional[Tuple[float, ...]] = None,
        image_interpolation: Optional[str] = None,
        image_resize_mode: Optional[str] = None,  # only effective for inference
        return_transform: bool = True,
        cache_dir: Optional[str] = None,
        **model_kwargs,
):
    force_preprocess_cfg = merge_preprocess_kwargs(
        {}, mean=image_mean, std=image_std, interpolation=image_interpolation, resize_mode=image_resize_mode)

    model = create_model(
        model_name,
        pretrained,
        precision=precision,
        device=device,
        jit=jit,
        force_quick_gelu=force_quick_gelu,
        force_custom_text=force_custom_text,
        force_image_size=force_image_size,
        force_preprocess_cfg=force_preprocess_cfg,
        cache_dir=cache_dir,
        require_pretrained=True,
        **model_kwargs,
    )

    if not return_transform:
        return model

    preprocess = image_transform_v2(
        PreprocessCfg(**model.visual.preprocess_cfg),
        is_train=False,
    )

    return model, preprocess
