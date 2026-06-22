""" ProLIP
Copyright (c) 2024-present NAVER Cloud Corp.
MIT license

Reference code: https://github.com/mlfoundations/open_clip/blob/v2.24.0/src/open_clip/model.py
Adapted from https://github.com/openai/CLIP. Originally MIT License, Copyright (c) 2021 OpenAI.
"""
import copy
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import logging
import torch
import torch.nn.functional as F
from torch import nn
from functools import partial
from timm.models.layers import to_2tuple
from .clip_loss import ClipLoss

try:
    from huggingface_hub import PyTorchModelHubMixin
except ImportError:
    import warnings
    warnings.warn("Failed to import `huggingface_hub`. `ProLIPHF.from_pretrained` might not work.")

from .transformer import LayerNormFp32, LayerNorm, QuickGELU, Attention, VisionTransformer, TextTransformer


@dataclass
class ProLIPVisionCfg:
    layers: Union[Tuple[int, int, int, int], int] = 12
    width: int = 768
    head_width: int = 64
    mlp_ratio: float = 4.0
    patch_size: int = 16
    image_size: Union[Tuple[int, int], int] = 224

    ls_init_value: Optional[float] = None  # layer scale initial value
    attentional_pool: bool = False  # whether to use attentional pooler in the last embedding layer (overrides pool_type)
    attn_pooler_queries: int = 256  # n_queries for attentional pooler
    attn_pooler_heads: int = 8  # n heads for attentional_pooling
    no_ln_pre: bool = False  # disable pre transformer LayerNorm
    pos_embed_type: str = 'learnable'
    pool_type: str = 'tok'
    output_tokens: bool = False # Modifiy to true to get n tokens instead of 1 token
    act_kwargs: Optional[dict] = None
    norm_kwargs: Optional[dict] = None
    embed_unc: bool = False
    init_unc_bias: float = -10

    timm_model_name: Optional[str] = None  # a valid model name overrides layers, width, patch_size
    timm_model_pretrained: bool = False  # use (imagenet) pretrained weights for named model
    timm_pool: str = 'avg'  # feature pooling for timm model ('abs_attn', 'rot_attn', 'avg', '')
    timm_proj: str = 'linear'  # linear projection for timm model output ('linear', 'mlp', '')
    timm_proj_bias: bool = False  # enable bias final projection
    timm_drop: float = 0.  # head dropout
    timm_drop_path: Optional[float] = None  # backbone stochastic depth


@dataclass
class ProLIPTextCfg:
    context_length: int = 64
    vocab_size: int = 32100
    hf_tokenizer_name: Optional[str] = None
    tokenizer_kwargs: Optional[dict] = None

    width: int = 768
    heads: int = 12
    layers: int = 12
    mlp_ratio: float = 4.0
    ls_init_value: Optional[float] = None  # layer scale initial value
    embed_cls: bool = True
    embed_unc: bool = True
    pad_id: int = 0
    no_causal_mask: bool = True  # disable causal masking
    final_ln_after_pool: bool = False  # apply final LayerNorm after pooling
    pool_type: str = 'argmax'
    proj_bias: bool = True
    output_tokens: bool = False
    act_kwargs: dict = None
    norm_kwargs: dict = None
    init_unc_bias: float = -10

    # HuggingFace specific text tower config
    hf_model_name: Optional[str] = None
    hf_model_pretrained: bool = True
    hf_proj_type: str = 'mlp'
    hf_pooler_type: str = 'mean_pooler'  # attentional pooling for HF models


def get_cast_dtype(precision: str):
    cast_dtype = None
    if precision == 'bf16':
        cast_dtype = torch.bfloat16
    elif precision == 'fp16':
        cast_dtype = torch.float16
    return cast_dtype


def get_input_dtype(precision: str):
    input_dtype = None
    if precision in ('bf16', 'pure_bf16'):
        input_dtype = torch.bfloat16
    elif precision in ('fp16', 'pure_fp16'):
        input_dtype = torch.float16
    return input_dtype

# Modified the build_vision_tower and build_text_tower functions:
def _build_vision_tower(
        embed_dim: int,
        vision_cfg: ProLIPVisionCfg,
        quick_gelu: bool = False,
        cast_dtype: Optional[torch.dtype] = None
):
    if isinstance(vision_cfg, dict):
        vision_cfg = ProLIPVisionCfg(**vision_cfg)

    # OpenAI models are pretrained w/ QuickGELU but native nn.GELU is both faster and more
    # memory efficient in recent PyTorch releases (>= 1.10).
    # NOTE: timm models always use native GELU regardless of quick_gelu flag.
    act_layer = QuickGELU if quick_gelu else nn.GELU

    vision_heads = vision_cfg.width // vision_cfg.head_width
    norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm
    if vision_cfg.norm_kwargs:
        norm_layer = partial(norm_layer, **vision_cfg.norm_kwargs)
    if vision_cfg.act_kwargs is not None:
        act_layer = partial(act_layer, **vision_cfg.act_kwargs)

    visual = VisionTransformer(
        image_size=vision_cfg.image_size,
        patch_size=vision_cfg.patch_size,
        width=vision_cfg.width,
        layers=vision_cfg.layers,
        heads=vision_heads,
        mlp_ratio=vision_cfg.mlp_ratio,
        ls_init_value=vision_cfg.ls_init_value,
        attentional_pool=vision_cfg.attentional_pool,
        attn_pooler_queries=vision_cfg.attn_pooler_queries,
        attn_pooler_heads=vision_cfg.attn_pooler_heads,
        pos_embed_type=vision_cfg.pos_embed_type,
        no_ln_pre=vision_cfg.no_ln_pre,
        pool_type=vision_cfg.pool_type,
        output_tokens= True,
        output_dim=embed_dim,
        act_layer=act_layer,
        norm_layer=norm_layer,
        embed_unc=vision_cfg.embed_unc,
        init_unc_bias=vision_cfg.init_unc_bias,
    )

    return visual 

def _build_vision_tower_original(
        embed_dim: int,
        vision_cfg: ProLIPVisionCfg,
        quick_gelu: bool = False,
        cast_dtype: Optional[torch.dtype] = None
):
    if isinstance(vision_cfg, dict):
        vision_cfg = ProLIPVisionCfg(**vision_cfg)

    # OpenAI models are pretrained w/ QuickGELU but native nn.GELU is both faster and more
    # memory efficient in recent PyTorch releases (>= 1.10).
    # NOTE: timm models always use native GELU regardless of quick_gelu flag.
    act_layer = QuickGELU if quick_gelu else nn.GELU

    vision_heads = vision_cfg.width // vision_cfg.head_width
    norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm
    if vision_cfg.norm_kwargs:
        norm_layer = partial(norm_layer, **vision_cfg.norm_kwargs)
    if vision_cfg.act_kwargs is not None:
        act_layer = partial(act_layer, **vision_cfg.act_kwargs)

    visual = VisionTransformer(
        image_size=vision_cfg.image_size,
        patch_size=vision_cfg.patch_size,
        width=vision_cfg.width,
        layers=vision_cfg.layers,
        heads=vision_heads,
        mlp_ratio=vision_cfg.mlp_ratio,
        ls_init_value=vision_cfg.ls_init_value,
        attentional_pool=vision_cfg.attentional_pool,
        attn_pooler_queries=vision_cfg.attn_pooler_queries,
        attn_pooler_heads=vision_cfg.attn_pooler_heads,
        pos_embed_type=vision_cfg.pos_embed_type,
        no_ln_pre=vision_cfg.no_ln_pre,
        pool_type=vision_cfg.pool_type,
        output_tokens=vision_cfg.output_tokens,
        output_dim=embed_dim,
        act_layer=act_layer,
        norm_layer=norm_layer,
        embed_unc=vision_cfg.embed_unc,
        init_unc_bias=vision_cfg.init_unc_bias,
    )

    return visual 

# Modified the build_text_tower function:
def _build_text_tower(
        embed_dim: int,
        text_cfg: ProLIPTextCfg,
        quick_gelu: bool = False,
        cast_dtype: Optional[torch.dtype] = None,
):
    if isinstance(text_cfg, dict):
        text_cfg = ProLIPTextCfg(**text_cfg)

    act_layer = QuickGELU if quick_gelu else nn.GELU
    norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm
    if text_cfg.norm_kwargs:
        norm_layer = partial(norm_layer, **text_cfg.norm_kwargs)
    if text_cfg.act_kwargs is not None:
        act_layer = partial(act_layer, **text_cfg.act_kwargs)

    text = TextTransformer(def _build_vision_tower(
        embed_dim: int,
        vision_cfg: ProLIPVisionCfg,
        quick_gelu: bool = False,
        cast_dtype: Optional[torch.dtype] = None
):
    # If vision_cfg is passed as a dictionary, convert it to ProLIPVisionCfg
    if isinstance(vision_cfg, dict):
        vision_cfg = ProLIPVisionCfg(**vision_cfg)

    # Select the activation function based on quick_gelu flag
    act_layer = QuickGELU if quick_gelu else nn.GELU
    # Calculate the number of attention heads based on width and head width
    vision_heads = vision_cfg.width // vision_cfg.head_width
    # Choose the correct normalization layer based on dtype (half precision or bfloat16)
    norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm
    # Apply custom norm and activation settings from the configuration
    if vision_cfg.norm_kwargs:
        norm_layer = partial(norm_layer, **vision_cfg.norm_kwargs)
    if vision_cfg.act_kwargs is not None:
        act_layer = partial(act_layer, **vision_cfg.act_kwargs)
    # Initialize the VisionTransformer with the given configuration
    visual = VisionTransformer(
        image_size=vision_cfg.image_size,
        patch_size=vision_cfg.patch_size,
        width=vision_cfg.width,
        layers=vision_cfg.layers,
        heads=vision_heads,
        mlp_ratio=vision_cfg.mlp_ratio,
        ls_init_value=vision_cfg.ls_init_value,
        context_length=text_cfg.context_length,
        vocab_size=text_cfg.vocab_size,
        width=text_cfg.width,
        heads=text_cfg.heads,
        layers=text_cfg.layers,
        mlp_ratio=text_cfg.mlp_ratio,
        ls_init_value=text_cfg.ls_init_value,
        output_dim=embed_dim,
        embed_cls=text_cfg.embed_cls,
        embed_unc=text_cfg.embed_unc,
        no_causal_mask=text_cfg.no_causal_mask,
        pad_id=text_cfg.pad_id,
        pool_type=text_cfg.pool_type,
        proj_bias=text_cfg.proj_bias,
        output_tokens=True,  # Ensure all tokens are outputted
        act_layer=act_layer,
        norm_layer=norm_layer,
        init_unc_bias=text_cfg.init_unc_bias,
    )
    return text

def _build_text_tower_original(
        embed_dim: int,
        text_cfg: ProLIPTextCfg,
        quick_gelu: bool = False,
        cast_dtype: Optional[torch.dtype] = None,
):
    if isinstance(text_cfg, dict):
        text_cfg = ProLIPTextCfg(**text_cfg)

    act_layer = QuickGELU if quick_gelu else nn.GELU
    norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm
    if text_cfg.norm_kwargs:
        norm_layer = partial(norm_layer, **text_cfg.norm_kwargs)
    if text_cfg.act_kwargs is not None:
        act_layer = partial(act_layer, **text_cfg.act_kwargs)

    text = TextTransformer(
        context_length=text_cfg.context_length,
        vocab_size=text_cfg.vocab_size,
        width=text_cfg.width,
        heads=text_cfg.heads,
        layers=text_cfg.layers,
        mlp_ratio=text_cfg.mlp_ratio,
        ls_init_value=text_cfg.ls_init_value,
        output_dim=embed_dim,
        embed_cls=text_cfg.embed_cls,
        embed_unc=text_cfg.embed_unc,
        no_causal_mask=text_cfg.no_causal_mask,
        pad_id=text_cfg.pad_id,
        pool_type=text_cfg.pool_type,
        proj_bias=text_cfg.proj_bias,
        output_tokens=text_cfg.output_tokens,
        act_layer=act_layer,
        norm_layer=norm_layer,
        init_unc_bias=text_cfg.init_unc_bias,
    )
    return text


class ProLIP(nn.Module):
    output_dict: torch.jit.Final[bool]

    def __init__(
            self,
            embed_dim: int,
            vision_cfg: ProLIPVisionCfg,
            text_cfg: ProLIPTextCfg,
            quick_gelu: bool = False,
            init_logit_scale: float = np.log(1 / 0.07),
            init_logit_bias: Optional[float] = None,
            cast_dtype: Optional[torch.dtype] = None,
            output_dict: bool = True,
            clip_loss_weight: float = 1.0,  # You can set this as a parameter for weighting the loss
    ):
        super().__init__()
        self.output_dict = output_dict
        self.visual = _build_vision_tower(embed_dim, vision_cfg, quick_gelu, cast_dtype)
        self.text = _build_text_tower(embed_dim, text_cfg, quick_gelu, cast_dtype)
        self.context_length = self.text.context_length
        self.vocab_size = self.text.vocab_size
        self.logit_scale = None
        self.logit_bias = None
        self.clip_loss = ClipLoss()  # Initialize the ClipLoss
        if init_logit_scale:
            self.logit_scale = nn.Parameter(torch.ones([]) * init_logit_scale)
        if init_logit_bias:
            self.logit_bias = nn.Parameter(torch.ones([]) * init_logit_bias)

    def lock_image_tower(self, unlocked_groups=0, freeze_bn_stats=False):
        # lock image tower as per LiT - https://arxiv.org/abs/2111.07991
        self.visual.lock(unlocked_groups=unlocked_groups, freeze_bn_stats=freeze_bn_stats)

    def lock_text_tower(self, unlocked_layers: int = 0, freeze_layer_norm: bool = True):
        self.text.lock(unlocked_layers, freeze_layer_norm)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.visual.set_grad_checkpointing(enable)
        self.text.set_grad_checkpointing(enable)
    
    def get_best_similarity_patch(image_tokens: torch.Tensor, text_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Find the image and text patches corresponding to the highest similarity pair.
       
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                - The image patch corresponding to the highest similarity pair, shape (batch_size, embed_dim).
                - The text patch corresponding to the highest similarity pair, shape (batch_size, embed_dim).
        """
        # Compute similarity matrix: (batch_size, n_image_tokens, n_text_tokens)
        similarity_matrix = torch.matmul(image_tokens, text_tokens.transpose(1, 2))
        # Find the indices of the highest similarity pair for each image in the batch
        max_similarities, max_indices_text = similarity_matrix.max(dim=-1)  # Max over text tokens (dim=-1)
        best_image_patch_indices = max_similarities.argmax(dim=-1)  # Max over image tokens (dim=-1)
        # Extract the best image patch and best text patch
        best_image_patches = image_tokens[torch.arange(image_tokens.size(0)), best_image_patch_indices]
        best_text_patches = text_tokens[torch.arange(text_tokens.size(0)), max_indices_text[torch.arange(text_tokens.size(0)), best_image_patch_indices]]

        return best_image_patches, best_text_patches

    def encode_image_text(self, image, text, normalize: bool = False, image_mask_ratio: float = None):
        """
        Encode the image and return the mean of the patch corresponding to the highest similarity pair.
        Returns:
            dict: A dictionary containing the mean of the best image patch and the best text patch.
        """
        # Get image features (tokens)
        features = self.visual(image, image_mask_ratio=image_mask_ratio)
        image_tokens = features["tokens"]  # Shape: (batch_size, n_image_tokens, embed_dim)
        # Get text features (tokens)
        text_features = self.text(text)
        text_tokens = text_features["tokens"]  # Shape: (batch_size, n_text_tokens, embed_dim)
        # Find the best image patch and text patch corresponding to the highest similarity pair
        best_image_patches, best_text_patches = get_best_similarity_patch(image_tokens, text_tokens)

        # Normalize if required
        best_image_patches_mean = F.normalize(best_image_patches, dim=-1) if normalize else best_image_patches
        best_text_patches_mean = F.normalize(best_text_patches, dim=-1) if normalize else best_text_patches

        return {
            "mean_best_image": best_image_patches_mean,  # Mean of the best image patch
            "mean_best_image": best_text_patches_mean,    # Mean of the best text patch
            "std_best_image": features.get("std"),                 # Standard deviation (if available)
            "std_best_text": text_features.get("std")                # Standard deviation (if available)    
        }

# Modifcation to the encode_image function: to return all tokens instead of just the mean
    def encode_image_new(self, image, normalize: bool = False, image_mask_ratio: float = None):
        # return all token not just the mean
        features = self.visual(image, image_mask_ratio=image_mask_ratio)
        print("features keys of image:", features.keys())
        return {
            "tokens": F.normalize(features["tokens"], dim=-1) if normalize else features["tokens"],  # Return all tokens
            #"mean": F.normalize(features["mean"], dim=-1) if normalize else features["mean"],
            "std": features.get("std")
        }
    def encode_text_new(self, text, normalize: bool = False):
        features = self.text(text)
        # return the feature key names to verify if we have mean, std, and tokens
        print("features keys of text:", features.keys())
        return {
            "tokens": F.normalize(features["tokens"], dim=-1) if normalize else features["tokens"],  # Return all tokens
            #"mean": F.normalize(features["mean"], dim=-1) if normalize else features["mean"],
            "std": features.get("std")
        }
    def encode_image_og(self, image, normalize: bool = False, image_mask_ratio: float = None):
        features = self.visual(image, image_mask_ratio=image_mask_ratio)
        return {
            "mean": F.normalize(features["mean"], dim=-1) if normalize else features["mean"],
            "std": features.get("std")
        }

    def encode_text_og(self, text, normalize: bool = False):
        features = self.text(text)
        return {
            "mean": F.normalize(features["mean"], dim=-1) if normalize else features["mean"],
            "std": features.get("std")
        }
    
    def get_logits_new(self, image, text):
        # Encode the image and text
        image_features = self.encode_image(image, normalize=True)
        text_features = self.encode_text(text, normalize=True)

        # Extract tokens for image and text
        image_tokens = image_features["tokens"]  # (batch_size, n_image_tokens, embed_dim)
        text_tokens = text_features["tokens"]    # (batch_size, n_text_tokens, embed_dim)

        # Ensure correct shapes for matrix multiplication
        # (batch_size, n_image_tokens, embed_dim) x (batch_size, n_text_tokens, embed_dim).T -> (batch_size, n_image_tokens, n_text_tokens)
        image_tokens_flat = image_tokens.view(image_tokens.size(0), -1, image_tokens.size(-1))  # Correct dimension
        text_tokens_flat = text_tokens.view(text_tokens.size(0), -1, text_tokens.size(-1))  # Correct dimension # Flatten the tokens for text

        # Use ClipLoss to calculate logits
        image_logits, text_logits = self.clip_loss.get_logits(image_tokens_flat, text_tokens_flat, self.logit_scale)

        # Find the most similar text token for each image token
        max_text_similarities, max_text_indices = image_logits.max(dim=-1)  # Max over text tokens (dim=-1)

        # Find the most similar image token for each text token
        max_image_similarities, max_image_indices = text_logits.max(dim=-1)  # Max over image tokens (dim=-1)

        # Get the most similar image and text tokens for the first pair in the batch
        most_similar_image_token = image_tokens[0, max_image_indices[0]]
        most_similar_text_token = text_tokens[0, max_text_indices[0]]

        # Return the logits and the most similar token pairs
        return {
            "image_logits": image_logits,
            "text_logits": text_logits,
            "max_text_similarities": max_text_similarities,
            "max_image_similarities": max_image_similarities,
            "max_image_indices": max_image_indices,
            "max_text_indices": max_text_indices,
            "most_similar_image_token": most_similar_image_token,
            "most_similar_text_token": most_similar_text_token
        }

    def get_logits(self, image, text):
        """
        Compute the logits for image-text pairs using the encode_image_text method
        """
        # Encode the image and text using the combined encode_image_text method
        encoded_features = self.encode_image_text(image, text, normalize=True)

        # Extract the best image and text patches
        best_image_patches = encoded_features["mean_best_image"]  # Shape: (batch_size, embed_dim)
        best_text_patches = encoded_features["mean_best_text"]    # Shape: (batch_size, embed_dim)

        # Compute the logits
        image_logits = self.logit_scale.exp() * best_image_patches @ best_text_patches.T  # Shape: (batch_size, batch_size)
        if self.logit_bias is not None:
            image_logits += self.logit_bias
        text_logits = image_logits.T  # Transpose for text-to-image logits
        return image_logits, text_logits

    def get_logits_og(self, image, text):
        image_features = self.encode_image(image, normalize=True)
        text_features = self.encode_text(text, normalize=True)
        image_logits = self.logit_scale.exp() * image_features @ text_features.T
        if self.logit_bias is not None:
            image_logits += self.logit_bias
        text_logits = image_logits.T
        return image_logits, text_logits
    
    def forward_new(self, image: Optional[torch.Tensor] = None, text: Optional[torch.Tensor] = None, image_mask_ratio: Optional[float] = None, output_loss=False):
        # Encode the image and text if provided
        image_features = self.encode_image(image, normalize=True, image_mask_ratio=image_mask_ratio) if image is not None else None
        text_features = self.encode_text(text, normalize=True) if text is not None else None

        # Get logits (pairwise similarity between image and text features)
        logits = self.get_logits(image, text)

        # Extract logits and most similar tokens from the output of get_logits()
        image_logits = logits["image_logits"]
        text_logits = logits["text_logits"]
        max_image_indices = logits["max_image_indices"]
        max_text_indices = logits["max_text_indices"]
        most_similar_image_token = logits["most_similar_image_token"]
        most_similar_text_token = logits["most_similar_text_token"]

        # If output_dict is True, return all relevant data in a dictionary
        if self.output_dict:
            out_dict = {
                "image_features": image_features,
                "text_features": text_features,
                "image_logits": image_logits,
                "text_logits": text_logits,
                "max_image_indices": max_image_indices,
                "max_text_indices": max_text_indices,
                "most_similar_image_token": most_similar_image_token,
                "most_similar_text_token": most_similar_text_token
            }
            if self.logit_scale is not None:
                out_dict["logit_scale"] = self.logit_scale.exp()
            if self.logit_bias is not None:
                out_dict['logit_bias'] = self.logit_bias
            return out_dict

        # If output_dict is False, return a tuple of relevant outputs
        if self.logit_bias is not None:
            return image_features, text_features, image_logits, text_logits, self.logit_scale.exp(), self.logit_bias
        return image_features, text_features, image_logits, text_logits, self.logit_scale.exp()
        
    def forward_og(
            self,
            image: Optional[torch.Tensor] = None,
            text: Optional[torch.Tensor] = None,
            image_mask_ratio: Optional[float] = None,
    ):
        image_features = self.encode_image(image, normalize=True, image_mask_ratio=image_mask_ratio) if image is not None else None
        text_features = self.encode_text(text, normalize=True) if text is not None else None

        if self.output_dict:
            out_dict = {
                "image_features": image_features,
                "text_features": text_features,
            }
            if self.logit_scale is not None:
                out_dict["logit_scale"] = self.logit_scale.exp()
            if self.logit_bias is not None:
                out_dict['logit_bias'] = self.logit_bias
            return out_dict

        if self.logit_bias is not None:
            return image_features, text_features, self.logit_scale.exp(), self.logit_bias
        return image_features, text_features, self.logit_scale.exp()
    def forward(
        self,
        image: Optional[torch.Tensor] = None,
        text: Optional[torch.Tensor] = None,
        image_mask_ratio: Optional[float] = None,
):
        """
        Forward pass using the encode_image_text method to encode both image and text.
        """
        # Encode the image and text using the combined encode_image_text method
        encoded_features = self.encode_image_text(image, text, normalize=True, image_mask_ratio=image_mask_ratio)

        # Extract the relevant outputs
        best_image_patches = encoded_features["mean_best_image"]
        best_text_patches = encoded_features["mean_best_text"]
        std_best_image = encoded_features.get("std_best_image")
        std_best_text = encoded_features.get("std_best_text")

        if self.output_dict:
            # Return outputs as a dictionary
            out_dict = {
                "best_image_patches": best_image_patches,
                "best_text_patches": best_text_patches,
                "std_best_image": std_best_image,
                "std_best_text": std_best_text,
            }
            if self.logit_scale is not None:
                out_dict["logit_scale"] = self.logit_scale.exp()
            if self.logit_bias is not None:
                out_dict["logit_bias"] = self.logit_bias
            return out_dict

        # Return outputs as a tuple
        if self.logit_bias is not None:
            return best_image_patches, best_text_patches, self.logit_scale.exp(), self.logit_bias
        return best_image_patches, best_text_patches, self.logit_scale.exp()
    
class ProLIPHF(ProLIP, PyTorchModelHubMixin):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


def convert_weights_to_lp(model: nn.Module, dtype=torch.float16):
    """Convert applicable model parameters to low-precision (bf16 or fp16)"""

    def _convert_weights(layer):
        if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            layer.weight.data = layer.weight.data.to(dtype)
            if layer.bias is not None:
                layer.bias.data = layer.bias.data.to(dtype)

        if isinstance(layer, (nn.MultiheadAttention, Attention)):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(layer, attr)
                if tensor is not None:
                    tensor.data = tensor.data.to(dtype)

        if isinstance(layer, TextTransformer):
            # convert text nn.Parameter projections
            for attr_name in ("text_projection", "text_uncertainty_projection", "cls_emb", "unc_emb"):
                attr = getattr(layer, attr_name, None)
                if attr is not None and isinstance(attr, nn.Parameter):
                    attr.data = attr.data.to(dtype)

        if isinstance(layer, VisionTransformer):
            # convert vision nn.Parameter projections
            attr = getattr(layer, "proj", None)
            if attr is not None:
                attr.data = attr.data.to(dtype)

    model.apply(_convert_weights)


convert_weights_to_fp16 = convert_weights_to_lp  # backwards compat


def get_model_preprocess_cfg(model):
    module = getattr(model, 'visual', model)
    preprocess_cfg = getattr(module, 'preprocess_cfg', {})
    if not preprocess_cfg:
        # use separate legacy attributes if preprocess_cfg dict not found
        size = getattr(module, 'image_size')
        if size is not None:
            preprocess_cfg['size'] = size
        mean = getattr(module, 'image_mean', None)
        if mean is not None:
            preprocess_cfg['mean'] = mean
        std = getattr(module, 'image_std', None)
        if std is not None:
            preprocess_cfg['std'] = std
    return preprocess_cfg


def set_model_preprocess_cfg(model, preprocess_cfg: Dict[str, Any]):
    module = getattr(model, 'visual', model)
    module.image_mean = preprocess_cfg['mean']  # legacy attribute, keeping for bwd compat
    module.image_std = preprocess_cfg['std']  # legacy attribute, keeping for bwd compat
    module.preprocess_cfg = copy.deepcopy(preprocess_cfg)  # new attr, package all pp cfg as dict


def get_model_tokenize_cfg(model):
    module = getattr(model, 'text', model)
    cfg = {}
    context_length = getattr(module, 'context_length', None)
    if context_length is not None:
        cfg['context_length'] = context_length
    vocab_size = getattr(module, 'vocab_size', None)
    if vocab_size is not None:
        cfg['vocab_size'] = vocab_size
    return cfg


# ===================================================================== #
#                      For LongProLIP                                   #
# ===================================================================== #
def resize_prolip_pos_embed_og(state_dict, model, interpolation: str = 'bicubic', antialias: bool = True):
    # Rescale the grid of position embeddings when loading from state_dict
    old_pos_embed = state_dict.get('visual.positional_embedding', None)
    if old_pos_embed is None or not hasattr(model.visual, 'grid_size'):
        return
    if len(old_pos_embed.size()) == 3:
        old_pos_embed = old_pos_embed[0]
        state_dict['visual.positional_embedding'] = old_pos_embed
    grid_size = to_2tuple(model.visual.grid_size)
    # extra_tokens = 1  # FIXME detect different token configs (ie no class token, or more)
    extra_tokens = 2  # FIXME detect different token configs (ie no class token, or more)
    logging.info(f'Using {extra_tokens=} for `create_model` method. Please manually fix this if it raises an error (See src/open_clip/model.py:L594)')
    new_seq_len = grid_size[0] * grid_size[1] + extra_tokens
    if new_seq_len == old_pos_embed.shape[0]:
        return

    pos_emb_tok, pos_emb_img = model.visual.positional_embedding[:extra_tokens].to(old_pos_embed.device), old_pos_embed
    pos_dim = pos_emb_img.size()[0]

    if len(old_pos_embed) == 197:
        # NOTE patch size 16 with CLS token
        pos_emb_tok[0] = old_pos_embed[0]
        pos_emb_img = old_pos_embed[1:]
    elif len(old_pos_embed) == 257:
        # NOTE patch size 14 with CLS token
        pos_emb_tok[0] = old_pos_embed[0]
        pos_emb_img = old_pos_embed[1:]
    else:
        # NOTE different det pre-trained backbone => change this..
        pos_emb_img = old_pos_embed[2:]
    old_grid_size = to_2tuple(int(math.sqrt(len(pos_emb_img))))

    if grid_size[0] != old_grid_size[0] or grid_size[1] != old_grid_size[1]:
        logging.info('Resizing position embedding grid-size from %s to %s', old_grid_size, grid_size)
        pos_emb_img = pos_emb_img.reshape(1, old_grid_size[0], old_grid_size[1], -1).permute(0, 3, 1, 2)
        pos_emb_img = F.interpolate(
            pos_emb_img,
            size=grid_size,
            mode=interpolation,
            antialias=antialias,
            align_corners=False,
        )
        pos_emb_img = pos_emb_img.permute(0, 2, 3, 1).reshape(1, grid_size[0] * grid_size[1], -1)[0]
    else:
        logging.info('same grid size (%s to %s) skip interpolation', old_grid_size, grid_size)
    if pos_emb_tok is not None:
        new_pos_embed = torch.cat([pos_emb_tok, pos_emb_img], dim=0)
    else:
        new_pos_embed = pos_emb_img
    state_dict['visual.positional_embedding'] = new_pos_embed
def resize_prolip_pos_embed(state_dict, model, interpolation: str = 'bicubic', antialias: bool = True):
    old_pos_embed = state_dict.get('visual.positional_embedding', None)
    if old_pos_embed is None or not hasattr(model.visual, 'grid_size'):
        return
    if len(old_pos_embed.size()) == 3:
        old_pos_embed = old_pos_embed[0]
        state_dict['visual.positional_embedding'] = old_pos_embed
    grid_size = to_2tuple(model.visual.grid_size)
    extra_tokens = 2  # Modify if needed for special tokens like CLS or others
    logging.info(f'Using {extra_tokens=} for `create_model` method.')
    new_seq_len = grid_size[0] * grid_size[1] + extra_tokens
    if new_seq_len == old_pos_embed.shape[0]:
        return
    pos_emb_tok, pos_emb_img = model.visual.positional_embedding[:extra_tokens].to(old_pos_embed.device), old_pos_embed
    pos_dim = pos_emb_img.size()[0]
    # Resizing for the new number of tokens
    old_grid_size = to_2tuple(int(math.sqrt(len(pos_emb_img))))
    if grid_size[0] != old_grid_size[0] or grid_size[1] != old_grid_size[1]:
        logging.info('Resizing position embedding grid-size from %s to %s', old_grid_size, grid_size)
        pos_emb_img = pos_emb_img.reshape(1, old_grid_size[0], old_grid_size[1], -1).permute(0, 3, 1, 2)
        pos_emb_img = F.interpolate(
            pos_emb_img,
            size=grid_size,
            mode=interpolation,
            antialias=antialias,
            align_corners=False,
        )
        pos_emb_img = pos_emb_img.permute(0, 2, 3, 1).reshape(1, grid_size[0] * grid_size[1], -1)[0]
    else:
        logging.info('Same grid size, skipping interpolation')
    if pos_emb_tok is not None:
        new_pos_embed = torch.cat([pos_emb_tok, pos_emb_img], dim=0)
    else:
        new_pos_embed = pos_emb_img
    state_dict['visual.positional_embedding'] = new_pos_embed

def resize_prolip_text_pos_embed_og(state_dict, model, interpolation: str = 'linear', antialias: bool = False, n_cls: int = 2):
    key = 'positional_embedding'
    old_pos_embed = state_dict.get(key, None)
    if old_pos_embed is None:
        key = 'text.positional_embedding'
        old_pos_embed = state_dict.get(key, None)
    if old_pos_embed is None:
        return
    # FIXME add support for text cls_token
    model_pos_embed = getattr(model, 'positional_embedding', None)
    if model_pos_embed is None:
        model_pos_embed = getattr(model.text, 'positional_embedding', None)

    old_num_pos = old_pos_embed.shape[0]
    old_width = old_pos_embed.shape[1]
    num_pos = model_pos_embed.shape[0]
    width = model_pos_embed.shape[1]
    assert old_width == width, 'text pos_embed width changed!'
    if old_num_pos == num_pos:
        return

    if num_pos > 127:
        logging.info('[LongCLIP-ish] Resizing text position embedding num_pos from %s to %s', old_num_pos, num_pos)
        n_fixed = 20
        if n_cls:
            logging.info(f'[LongCLIP-ish] Keep first {n_fixed} tokens and last {n_cls} tokens (CLS and UNC)')
            # shape: [1, 768, 66] (pos_len + # cls)
            old_pos_embed = old_pos_embed.reshape(1, old_num_pos, old_width).permute(0, 2, 1)
            keep_pos_embed = old_pos_embed[:, :, :n_fixed]  # First 20 tokens
            cls_embed = old_pos_embed[:, :, -n_cls:]  # Last 2 tokens
            old_pos_embed = old_pos_embed[:, :, n_fixed:-n_cls]  # Remaining dimensions

            old_pos_embed = F.interpolate(
                old_pos_embed,
                size=num_pos - n_fixed - n_cls,
                mode=interpolation,
                antialias=antialias,
                align_corners=False,
            )
            new_pos_embed = torch.cat([keep_pos_embed, old_pos_embed, cls_embed], dim=2)
            new_pos_embed = new_pos_embed.permute(0, 2, 1)[0]
        else:
            logging.info(f'[LongCLIP-ish] Keep first {n_fixed} tokens')
            # shape: [1, 768, 64] (pos_len)
            old_pos_embed = old_pos_embed.reshape(1, old_num_pos, old_width).permute(0, 2, 1)
            keep_pos_embed = old_pos_embed[:, :, :n_fixed]  # First 20 tokens
            old_pos_embed = old_pos_embed[:, :, n_fixed:]  # Remaining dimensions

            old_pos_embed = F.interpolate(
                old_pos_embed,
                size=num_pos - n_fixed,
                mode=interpolation,
                antialias=antialias,
                align_corners=False,
            )
            new_pos_embed = torch.cat([keep_pos_embed, old_pos_embed], dim=2)
            new_pos_embed = new_pos_embed.permute(0, 2, 1)[0]
    else:
        logging.info('Resizing text position embedding num_pos from %s to %s', old_num_pos, num_pos)
        old_pos_embed = old_pos_embed.reshape(1, old_num_pos, old_width).permute(0, 2, 1)
        old_pos_embed = F.interpolate(
            old_pos_embed,
            size=num_pos,
            mode=interpolation,
            antialias=antialias,
            align_corners=False,
        )
        old_pos_embed = old_pos_embed.permute(0, 2, 1)[0]
        new_pos_embed = old_pos_embed

    state_dict[key] = new_pos_embed
def resize_prolip_text_pos_embed(state_dict, model, interpolation: str = 'linear', antialias: bool = False, n_cls: int = 2):
    key = 'positional_embedding'
    old_pos_embed = state_dict.get(key, None)
    if old_pos_embed is None:
        key = 'text.positional_embedding'
        old_pos_embed = state_dict.get(key, None)
    if old_pos_embed is None:
        return
    model_pos_embed = getattr(model, 'positional_embedding', None)
    if model_pos_embed is None:
        model_pos_embed = getattr(model.text, 'positional_embedding', None)

    old_num_pos = old_pos_embed.shape[0]
    old_width = old_pos_embed.shape[1]
    num_pos = model_pos_embed.shape[0]
    width = model_pos_embed.shape[1]
    assert old_width == width, 'text pos_embed width changed!'

    if old_num_pos == num_pos:
        return

    logging.info(f'Resizing text position embedding num_pos from {old_num_pos} to {num_pos}')
    old_pos_embed = old_pos_embed.reshape(1, old_num_pos, old_width).permute(0, 2, 1)
    old_pos_embed = F.interpolate(
        old_pos_embed,
        size=num_pos,
        mode=interpolation,
        antialias=antialias,
        align_corners=False,
    )
    new_pos_embed = old_pos_embed.permute(0, 2, 1)[0]
    state_dict[key] = new_pos_embed


def resize_prolip_tok_embed_og(state_dict, model):
    logging.info("Resizing token embeddings")
    old_tok_embed = state_dict.get('text.token_embedding.weight', None)
    try:
        model_tok_embed = model.text.token_embedding.weight
    except AttributeError:
        model_tok_embed = None
    # model_tok_embed = getattr(model.text, 'token_embedding.weight', None)
    if old_tok_embed is None or model_tok_embed is None:
        return
    if old_tok_embed.shape[1] != model_tok_embed.shape[1]:
        raise NotImplementedError
    if old_tok_embed.shape[0] > model_tok_embed.shape[0]:
        raise NotImplementedError
    new_tok_embed = model_tok_embed.clone().to(old_tok_embed.device)
    new_tok_embed[:old_tok_embed.shape[0], :] = old_tok_embed
    state_dict['text.token_embedding.weight'] = new_tok_embed
def resize_prolip_tok_embed(state_dict, model):
    logging.info("Resizing token embeddings")
    old_tok_embed = state_dict.get('text.token_embedding.weight', None)
    try:
        model_tok_embed = model.text.token_embedding.weight
    except AttributeError:
        model_tok_embed = None

    if old_tok_embed is None or model_tok_embed is None:
        return
    # Assuming the number of tokens has changed, let's calculate the new token count.
    # For example, image has n tokens, text has m tokens. You should adapt this depending on how you manage your tokens.
    new_num_tokens = model_tok_embed.shape[0]  # New number of tokens (image + text)  
    if old_tok_embed.shape[1] != model_tok_embed.shape[1]:
        raise NotImplementedError("Mismatch in embedding dimension.")
    # If the old number of tokens is greater than the new number, raise an error.
    if old_tok_embed.shape[0] > new_num_tokens:
        raise NotImplementedError("The new token embeddings are not large enough.")
    # Resize the token embeddings matrix by extending it to accommodate the new tokens.
    new_tok_embed = model_tok_embed.clone().to(old_tok_embed.device)
    # Ensure that the original embeddings are retained.
    new_tok_embed[:old_tok_embed.shape[0], :] = old_tok_embed
    # Update the token embeddings in the state dictionary.
    state_dict['text.token_embedding.weight'] = new_tok_embed
