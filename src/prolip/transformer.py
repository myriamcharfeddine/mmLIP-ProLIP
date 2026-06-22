""" ProLIP
Copyright (c) 2024-present NAVER Cloud Corp.
MIT license

Reference code: https://github.com/mlfoundations/open_clip/blob/v2.24.0/src/open_clip/transformer.py
"""
from collections import OrderedDict
import math
from typing import Callable, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .utils import to_2tuple
from .pos_embed import get_2d_sincos_pos_embed
from typing import Any, Dict



class LayerNormFp32(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16 (by casting to float32 and back)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x.to(torch.float32), self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm (with cast back to input dtype)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)


class QuickGELU(nn.Module):
    # NOTE This is slower than nn.GELU or nn.SiLU and uses more GPU memory
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Attention(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=True,
            scaled_cosine=False,
            scale_heads=False,
            logit_scale_max=math.log(1. / 0.01),
            attn_drop=0.,
            proj_drop=0.
    ):
        super().__init__()
        self.scaled_cosine = scaled_cosine
        self.scale_heads = scale_heads
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.logit_scale_max = logit_scale_max

        # keeping in_proj in this form (instead of nn.Linear) to match weight scheme of original
        self.in_proj_weight = nn.Parameter(torch.randn((dim * 3, dim)) * self.scale)
        if qkv_bias:
            self.in_proj_bias = nn.Parameter(torch.zeros(dim * 3))
        else:
            self.in_proj_bias = None

        if self.scaled_cosine:
            self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))))
        else:
            self.logit_scale = None
        self.attn_drop = nn.Dropout(attn_drop)
        if self.scale_heads:
            self.head_scale = nn.Parameter(torch.ones((num_heads, 1, 1)))
        else:
            self.head_scale = None
        self.out_proj = nn.Linear(dim, dim)
        self.out_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_mask: Optional[torch.Tensor] = None):
        L, N, C = x.shape
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q = q.contiguous().view(L, N * self.num_heads, -1).transpose(0, 1)
        k = k.contiguous().view(L, N * self.num_heads, -1).transpose(0, 1)
        v = v.contiguous().view(L, N * self.num_heads, -1).transpose(0, 1)

        if self.logit_scale is not None:
            attn = torch.bmm(F.normalize(q, dim=-1), F.normalize(k, dim=-1).transpose(-1, -2))
            logit_scale = torch.clamp(self.logit_scale, max=self.logit_scale_max).exp()
            attn = attn.view(N, self.num_heads, L, L) * logit_scale
            attn = attn.view(-1, L, L)
        else:
            q = q * self.scale
            attn = torch.bmm(q, k.transpose(-1, -2))

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                new_attn_mask = torch.zeros_like(attn_mask, dtype=q.dtype)
                new_attn_mask.masked_fill_(attn_mask, float("-inf"))
                attn_mask = new_attn_mask
            attn += attn_mask

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = torch.bmm(attn, v)
        if self.head_scale is not None:
            x = x.view(N, self.num_heads, L, C) * self.head_scale
            x = x.view(-1, L, C)
        x = x.transpose(0, 1).reshape(L, N, C)
        x = self.out_proj(x)
        x = self.out_drop(x)
        return x


class ResidualAttentionBlock(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_head: int,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            is_cross_attention: bool = False,
    ):
        super().__init__()

        self.ln_1 = norm_layer(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ls_1 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()
        if is_cross_attention:
            self.ln_1_kv = norm_layer(d_model)

        self.ln_2 = norm_layer(d_model)
        mlp_width = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, mlp_width)),
            ("gelu", act_layer()),
            ("c_proj", nn.Linear(mlp_width, d_model))
        ]))
        self.ls_2 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()

    def attention(
            self,
            q_x: torch.Tensor,
            k_x: Optional[torch.Tensor] = None,
            v_x: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
    ):
        k_x = k_x if k_x is not None else q_x
        v_x = v_x if v_x is not None else q_x

        attn_mask = attn_mask.to(q_x.dtype) if attn_mask is not None else None
        return self.attn(
            q_x, k_x, v_x, need_weights=False, attn_mask=attn_mask
        )[0]

    def forward(
            self,
            q_x: torch.Tensor,
            k_x: Optional[torch.Tensor] = None,
            v_x: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
    ):
        k_x = self.ln_1_kv(k_x) if hasattr(self, "ln_1_kv") and k_x is not None else None
        v_x = self.ln_1_kv(v_x) if hasattr(self, "ln_1_kv") and v_x is not None else None

        x = q_x + self.ls_1(self.attention(q_x=self.ln_1(q_x), k_x=k_x, v_x=v_x, attn_mask=attn_mask))
        x = x + self.ls_2(self.mlp(self.ln_2(x)))
        return x


def _expand_token(token, batch_size: int):
    return token.view(1, 1, -1).expand(batch_size, -1, -1)


class Transformer(nn.Module):
    def __init__(
            self,
            width: int,
            layers: int,
            heads: int,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.grad_checkpointing = False

        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(
                width, heads, mlp_ratio, ls_init_value=ls_init_value, act_layer=act_layer, norm_layer=norm_layer)
            for _ in range(layers)
        ])

    def get_cast_dtype(self) -> torch.dtype:
        if hasattr(self.resblocks[0].mlp.c_fc, 'int8_original_dtype'):
            return self.resblocks[0].mlp.c_fc.int8_original_dtype
        return self.resblocks[0].mlp.c_fc.weight.dtype

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        for r in self.resblocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                # TODO: handle kwargs https://github.com/pytorch/pytorch/issues/79887#issuecomment-1161758372
                x = checkpoint(r, x, None, None, attn_mask)
            else:
                x = r(x, attn_mask=attn_mask)
        return x


class VisionTransformer(nn.Module):
    output_tokens: torch.jit.Final[bool]

    def __init__(
            self,
            image_size: int,
            patch_size: int,
            width: int,
            layers: int,
            heads: int,
            mlp_ratio: float,
            ls_init_value: float = None,
            attentional_pool: bool = False,
            attn_pooler_queries: int = 256,
            attn_pooler_heads: int = 8,
            output_dim: int = 768,
            no_ln_pre: bool = False,
            pos_embed_type: str = 'learnable',
            pool_type: str = 'tok',
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            output_tokens: bool = True,
            embed_unc: bool = True,
            init_unc_bias: float = -10,
    ):
        super().__init__()
        assert pool_type in ('tok', 'avg', 'none')
        self.output_tokens = output_tokens
        #if self.output_tokens:
            #raise ValueError("`output_tokens` is not supported for ProLIP")
        if attentional_pool:
            raise ValueError("`attentional_pool` is not supported for ProLIP")
        image_height, image_width = self.image_size = to_2tuple(image_size)
        patch_height, patch_width = self.patch_size = to_2tuple(patch_size)
        self.grid_size = (image_height // patch_height, image_width // patch_width)
        self.output_dim = output_dim

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        # class embeddings and positional embeddings
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))

        # uncertainty embeddings
        self.init_unc_bias = init_unc_bias
        self.embed_unc = embed_unc
        num_pos = 1
        if embed_unc:
            self.unc_embedding = nn.Parameter(scale * torch.randn(width))
            num_pos = 2

        if pos_embed_type == 'learnable':
            self.positional_embedding = nn.Parameter(
                scale * torch.randn(self.grid_size[0] * self.grid_size[1] + num_pos, width))
        elif pos_embed_type == 'sin_cos_2d':
            # fixed sin-cos embedding
            assert self.grid_size[0] == self.grid_size[1],\
                'currently sin cos 2d pos embedding only supports square input'
            self.positional_embedding = nn.Parameter(
                torch.zeros(self.grid_size[0] * self.grid_size[1] + num_pos, width), requires_grad=False)
            pos_embed_type = get_2d_sincos_pos_embed(width, self.grid_size[0], cls_token=True)
            self.positional_embedding.data.copy_(torch.from_numpy(pos_embed_type).float())
        else:
            raise ValueError

        self.ln_pre = nn.Identity() if no_ln_pre else norm_layer(width)
        self.transformer = Transformer(
            width,
            layers,
            heads,
            mlp_ratio,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )

        pool_dim = width
        self.pool_type = pool_type

        self.ln_post = norm_layer(pool_dim)
        self.proj = nn.Parameter(scale * torch.randn(pool_dim, output_dim))

        if self.embed_unc:
            self.uncertainty_proj = nn.Linear(pool_dim, output_dim, bias=True)
            nn.init.normal_(self.uncertainty_proj.weight, std=scale)
            self.uncertainty_proj.bias.data.fill_(init_unc_bias)

        self.init_parameters()

    def lock(self, unlocked_groups=0, freeze_bn_stats=False):
        for param in self.parameters():
            param.requires_grad = False

        if unlocked_groups != 0:
            groups = [
                [
                    self.conv1,
                    self.class_embedding,
                    self.positional_embedding,
                    self.ln_pre,
                ],
                *self.transformer.resblocks[:-1],
                [
                    self.transformer.resblocks[-1],
                    self.ln_post,
                ],
                self.proj,
            ]

            def _unlock(x):
                if isinstance(x, Sequence):
                    for g in x:
                        _unlock(g)
                else:
                    if isinstance(x, torch.nn.Parameter):
                        x.requires_grad = True
                    else:
                        for p in x.parameters():
                            p.requires_grad = True

            _unlock(groups[-unlocked_groups:])

    def init_parameters(self):
        # FIXME OpenAI CLIP did not define an init for the VisualTransformer
        # TODO experiment if default PyTorch init, below, or alternate init is best.

        # nn.init.normal_(self.class_embedding, std=self.scale)
        # nn.init.normal_(self.positional_embedding, std=self.scale)
        #
        # proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        # attn_std = self.transformer.width ** -0.5
        # fc_std = (2 * self.transformer.width) ** -0.5
        # for block in self.transformer.resblocks:
        #     nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
        #     nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
        #     nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
        #     nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
        #
        # if self.text_projection is not None:
        #     nn.init.normal_(self.text_projection, std=self.scale)
        pass

    def init_unc_parameters(self):
        # reinit uncertainty embedding
        nn.init.normal_(self.unc_embedding, std=0.01)

        # reinit weight and bias of the uncertainty projection
        nn.init.normal_(self.uncertainty_proj.weight, std=self.transformer.width ** -0.5)
        self.uncertainty_proj.bias.data.fill_(self.init_unc_bias)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.transformer.grad_checkpointing = enable

    def _global_pool(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pool_type == 'avg':
            pooled, tokens = x[:, 1:].mean(dim=1), x[:, 1:]
        elif self.pool_type == 'tok':
            pooled, tokens = x[:, 0], x[:, 1:]
        else:
            pooled = tokens = x

        return pooled, tokens
    
    def forward_new(self, x: torch.Tensor, image_mask_ratio: float = None):
        # Apply patch embedding (conv layer)
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]

        if image_mask_ratio:
            # Masked forward operation (for inclusion loss)
            cur_token_size = x.size(1)
            remain_size = int(cur_token_size * image_mask_ratio)
            indices_to_keep = torch.randperm(cur_token_size)[:remain_size].to(x.device)
            indices_to_keep, _ = torch.sort(indices_to_keep)
            x = x.index_select(1, indices_to_keep)

        if self.embed_unc:
            # class embeddings, uncertainty embeddings, and positional embeddings
            x = torch.cat([
                _expand_token(self.class_embedding, x.shape[0]).to(x.dtype),
                _expand_token(self.unc_embedding, x.shape[0]).to(x.dtype),
                x,
            ], dim=1)
            # shape = [*, grid ** 2 + 2, width]
        else:
            # class embeddings and positional embeddings
            x = torch.cat([_expand_token(self.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
            # shape = [*, grid ** 2 + 1, width]

        if image_mask_ratio:
            # Masked forward operation (for inclusion loss)
            indices_to_keep = torch.cat((torch.tensor([0, 1]).to(x.device), indices_to_keep + 2))
            positional_embedding = self.positional_embedding.index_select(0, indices_to_keep)
            x = x + positional_embedding.to(x.dtype)
        else:
            x = x + self.positional_embedding.to(x.dtype)

        x = self.ln_pre(x)

        # Pass through the transformer
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        if self.embed_unc:
            # If uncertainty embeddings are used, handle them here
            x = self.ln_post(x)

            # Instead of pooling, return all token embeddings
            return {"tokens": x}  # Return all token embeddings (no pooling)

        else:
            # For no uncertainty embeddings, just return the tokens
            x = self.ln_post(x)

            # If pooling is needed, remove the pooling line, else just return tokens
            return {"tokens": x}  # Return all token embeddings




    def forward(self, x: torch.Tensor, image_mask_ratio: float = None):
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]

        if image_mask_ratio:
            # Masked forward operation (for inclusion loss)
            cur_token_size = x.size(1)
            remain_size = int(cur_token_size * image_mask_ratio)
            indices_to_keep = torch.randperm(cur_token_size)[:remain_size].to(x.device)
            indices_to_keep, _ = torch.sort(indices_to_keep)
            x = x.index_select(1, indices_to_keep)

        if self.embed_unc:
            # class embeddings, uncertainty embeddings and positional embeddings
            x = torch.cat([
                _expand_token(self.class_embedding, x.shape[0]).to(x.dtype),
                _expand_token(self.unc_embedding, x.shape[0]).to(x.dtype),
                x,
            ], dim=1)
            # shape = [*, grid ** 2 + 2, width]
        else:
            # class embeddings and positional embeddings
            x = torch.cat([_expand_token(self.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
            # shape = [*, grid ** 2 + 1, width]

        if image_mask_ratio:
            # Masked forward operation (for inclusion loss)
            indices_to_keep = torch.cat((torch.tensor([0, 1]).to(x.device), indices_to_keep + 2))
            positional_embedding = self.positional_embedding.index_select(0, indices_to_keep)
            x = x + positional_embedding.to(x.dtype)
        else:
            x = x + self.positional_embedding.to(x.dtype)

        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        if self.embed_unc:
            x = self.ln_post(x)
            if self.pool_type == 'tok':
                pooled = x[:, 0]
                pooled_std = x[:, 1]
                tokens = x[:, 2:]
                pooled = self.ln_post(pooled)
            else:
                raise NotImplementedError(f"{self.pool_type=} is not supported for ProLIP")
            if self.proj is not None:
                pooled = pooled @ self.proj
            if isinstance(self.uncertainty_proj, nn.Linear):
                pooled_std = self.uncertainty_proj(pooled_std)
            else:
                pooled_std = pooled_std @ self.uncertainty_proj
            return {"mean": pooled, "std": pooled_std, "tokens": tokens}
        else:
            x = self.ln_post(x)
            pooled, tokens = self._global_pool(x)

            if self.proj is not None:
                pooled = pooled @ self.proj

            return {"mean": pooled, "tokens": tokens}
#
def text_global_pool_og(x, text: Optional[torch.Tensor] = None, pool_type: str = 'argmax'):
    if pool_type == 'first':
        pooled, tokens = x[:, 0], x[:, 1:]
    elif pool_type == 'last':
        pooled, tokens = x[:, -1], x[:, :-1] # eot token give the last token
        # ind the sammleest end of token 
        # function 
    elif pool_type == 'argmax':
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        assert text is not None
        pooled, tokens = x[torch.arange(x.shape[0]), text.argmax(dim=-1)], x 
    else:
        pooled = tokens = x

    return pooled, tokens

def text_global_pool(
        x: torch.Tensor,                                    # [B, seq_len, D]
        text: Optional[torch.Tensor] = None,                # [B, seq_len] - token IDs
        pool_type: str = 'argmax',
        mmlip_args: Optional[Dict[str, Any]] = None
) -> torch.Tensor:
    """
    Global pooling for text features.
    
    Args:
        x: Text features [B, seq_len, D]
        text: Token IDs [B, seq_len] 
        pool_type: Pooling strategy
        mmlip_args: mmLIP configuration
    
    Returns:
        Pooled features: [B, D] for standard pooling or [B, K, D] for mmLIP
    """
    
    if pool_type == 'first':
        pooled = x[:, 0]
    elif pool_type == 'last':
        pooled = x[:, -1]
    elif pool_type == 'argmax':
        assert text is not None, "text tensor required for argmax pooling"
        
        # mmLIP pooling - return multiple tokens
        if mmlip_args is not None:
            assert mmlip_args.get('mmlip', False), 'if mmlip_args passed, then mmlip must be True'
            
            # Find EOT token positions (highest token ID in each sequence)
            eot_positions = text.argmax(dim=-1)  # [B]
            B, seq_len, D = x.shape
            
            # Determine K (number of tokens to collect)
            if mmlip_args.get('num_heads_text', 0) >= 1:
                K = mmlip_args['num_heads_text']
            else:
                # Adaptive K: match shortest sequence
                # K = min_i(eot_position_i + 1) to ensure we don't go out of bounds
                K = (eot_positions.min() + 1).item()
            
            # Ensure K doesn't exceed sequence length or EOT positions
            K = min(K, seq_len, (eot_positions.min() + 1).item())
            
            #print(f"[text_global_pool] EOT positions: {eot_positions.tolist()}")
            #print(f"[text_global_pool] K (num tokens to collect): {K}")
            
            # Collect K tokens ending at EOT for each sample
            # We want tokens at positions: [eot_pos - (K-1), eot_pos - (K-2), ..., eot_pos]
            tokens_list = []
            
            for k in range(K):
                # Calculate position: eot_pos - (K-1) + k = eot_pos - K + 1 + k
                positions = eot_positions - (K - 1) + k  # [B]
                
                # Ensure positions are non-negative
                positions = torch.clamp(positions, min=0)
                
                # Extract tokens at these positions
                batch_indices = torch.arange(B, device=x.device)
                selected_tokens = x[batch_indices, positions]  # [B, D]
                tokens_list.append(selected_tokens)
            
            # Stack into [B, K, D]
            tokens = torch.stack(tokens_list, dim=1)
            
            #print(f"[text_global_pool] Collected tokens shape: {tokens.shape}")
            #print(f"[text_global_pool] Sample token positions for first batch:")
            for k in range(min(K, 5)):  # Show first 5 positions
                pos = eot_positions[0] - (K - 1) + k
                pos_clamped = max(0, pos.item())
                print(f"  Token {k}: position {pos_clamped}")
            
            return tokens
        
        # Standard CLIP pooling - return single token
        else:
            eot_positions = text.argmax(dim=-1)  # [B]
            pooled = x[torch.arange(x.shape[0]), eot_positions]  # [B, D]
    else:
        pooled = x
    
    return pooled

def text_global_pool_old(
        x: torch.Tensor,
        text: Optional[torch.Tensor] = None,
        pool_type: str = 'argmax',
        mmlip_args: Optional[Dict[str, Any]] = None
) -> torch.Tensor:
    if pool_type == 'first':
        pooled = x[:, 0]
    elif pool_type == 'last':
        pooled = x[:, -1]
    elif pool_type == 'argmax':
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        assert text is not None

        # mmLIP
        if mmlip_args is not None:
            assert mmlip_args['mmlip'], 'if mmlip_args, passed then mmlip must be True'
            #assert mmlip_args.get('mmlip', False), 'if mmlip_args passed, then mmlip must be True'
            eot_token = text.argmax(dim=-1)
            
            if mmlip_args['num_heads_text'] >= 1:
                tokens = torch.stack(
                    [x[torch.arange(x.shape[0]), eot_token - i]
                     for i in range(mmlip_args['num_heads_text'])
                    ], dim=1)
            else:
                smallest_eot = eot_token.min()

                tokens = torch.stack(
                    [x[torch.arange(x.shape[0]), eot_token - i]
                     for i in range(smallest_eot.item() + 1)
                    ], dim=1)
            
            return tokens

        # CLIP
        else:
            pooled = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]
    else:
        pooled = x

    return pooled

class TextTransformer(nn.Module):
    output_tokens: torch.jit.Final[bool]

    def __init__(
            self,
            context_length: int = 64,
            vocab_size: int = 32100,
            width: int = 768,
            heads: int = 12,
            layers: int = 12,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            output_dim: int = 768,
            embed_cls: bool = True,
            embed_unc: bool = True,
            no_causal_mask: bool = True,
            pad_id: int = 0,
            pool_type: str = 'argmax',
            proj_bias: bool = True,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            output_tokens: bool = False,
            init_unc_bias: float = -10,
    ):
        super().__init__()
        assert pool_type in ('first', 'last', 'argmax', 'none')
        self.output_tokens = output_tokens
        self.num_pos = self.context_length = context_length
        self.vocab_size = vocab_size
        self.width = width
        self.output_dim = output_dim
        self.heads = heads
        self.pad_id = pad_id
        self.pool_type = pool_type

        self.token_embedding = nn.Embedding(vocab_size, width)
        if embed_cls and not embed_unc:
            # use [CLS] token for the text embedding
            # no uncertainty embedding [UNC]
            self.cls_emb = nn.Parameter(torch.empty(width))
            self.unc_emb = None
            self.num_pos += 1
        elif embed_cls and embed_unc:
            # use [CLS] token for the text embedding
            # use [UNC] token for the uncertainty embedding
            self.cls_emb = nn.Parameter(torch.empty(width))
            self.unc_emb = nn.Parameter(torch.empty(width))
            self.num_pos += 2
        elif not embed_cls and embed_unc:
            raise ValueError(f"embed_unc requires embed_cls, but {embed_cls=} {embed_unc=}")
        else:
            # use [EOS] token for the text embedding
            # no uncertainty embedding [UNC]
            self.cls_emb = None
            self.unc_emb = None
        self.positional_embedding = nn.Parameter(torch.empty(self.num_pos, width))
        self.transformer = Transformer(
            width=width,
            layers=layers,
            heads=heads,
            mlp_ratio=mlp_ratio,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )
        self.ln_final = norm_layer(width)

        if no_causal_mask:
            self.attn_mask = None
        else:
            raise ValueError("`attn_mask` is not implement for ProLIP. Set `no_causal_mask`")
            self.register_buffer('attn_mask', self.build_causal_mask(), persistent=False)

        if proj_bias:
            self.text_projection = nn.Linear(width, output_dim)
            if embed_unc:
                self.text_uncertainty_projection = nn.Linear(width, output_dim)
        else:
            self.text_projection = nn.Parameter(torch.empty(width, output_dim))
            if embed_unc:
                self.text_uncertainty_projection = nn.Linear(width, output_dim, bias=True)
        self.embed_unc = embed_unc

        self.init_unc_bias = init_unc_bias
        self.init_parameters()

    def init_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        if self.cls_emb is not None:
            nn.init.normal_(self.cls_emb, std=0.01)
        if self.unc_emb is not None:
            nn.init.normal_(self.unc_emb, std=0.01)

        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                nn.init.normal_(self.text_projection.weight, std=self.transformer.width ** -0.5)
                if self.text_projection.bias is not None:
                    nn.init.zeros_(self.text_projection.bias)
            else:
                nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

        if self.embed_unc:
            if isinstance(self.text_uncertainty_projection, nn.Linear):
                nn.init.normal_(self.text_uncertainty_projection.weight, std=self.transformer.width ** -0.5)
                if self.text_uncertainty_projection.bias is not None:
                    self.text_uncertainty_projection.bias.data.fill_(self.init_unc_bias)
            else:
                nn.init.normal_(self.text_uncertainty_projection, std=self.transformer.width ** -0.5)

    def init_unc_parameters(self):
        # reinit uncertainty embedding
        nn.init.normal_(self.unc_emb, std=0.01)

        # reinit weight and bias of the uncertainty projection
        nn.init.normal_(self.text_uncertainty_projection.weight, std=self.transformer.width ** -0.5)
        self.text_uncertainty_projection.bias.data.fill_(self.init_unc_bias)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.transformer.grad_checkpointing = enable

    def build_causal_mask(self):
        # lazily create causal attention mask, with full attention between the tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.num_pos, self.num_pos)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    def build_cls_mask(self, text, cast_dtype: torch.dtype):
        cls_mask = (text != self.pad_id).unsqueeze(1)
        cls_mask = F.pad(cls_mask, (1, 0, cls_mask.shape[2], 0), value=True)
        additive_mask = torch.empty(cls_mask.shape, dtype=cast_dtype, device=cls_mask.device)
        additive_mask.fill_(0)
        additive_mask.masked_fill_(~cls_mask, float("-inf"))
        additive_mask = torch.repeat_interleave(additive_mask, self.heads, 0)
        return additive_mask

    def forward(self, text):
        cast_dtype = self.transformer.get_cast_dtype()
        seq_len = text.shape[1]

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]
        if self.embed_unc:
            seq_len += 2
            x = torch.cat([
                x,
                _expand_token(self.unc_emb, x.shape[0]),
                _expand_token(self.cls_emb, x.shape[0]),
            ], dim=1)
        elif self.cls_emb is not None:
            seq_len += 1
            x = torch.cat([x, _expand_token(self.cls_emb, x.shape[0])], dim=1)
        else:
            raise ValueError("{self.embed_unc=} {self.cls_emb=} is not supported.")

        x = x + self.positional_embedding[:seq_len].to(cast_dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x, attn_mask=None)
        x = x.permute(1, 0, 2)  # LND -> NLD

        # x.shape = [batch_size, n_ctx, transformer.width]
        if self.embed_unc:
           # presence of appended cls embed overrides pool_type, always take last token
            pooled = x[:, -1]
            # presence of appended unc embed overrides pool_type, always take the second last token
            std_pooled, tokens = x[:, -2], x[:, :-2]
            pooled = self.ln_final(pooled)  # final LN applied after pooling in this case
            #print(f"[TextTransformer] embed_unc=True: returning mean+std+tokens, x.shape={x.shape}")
        elif self.cls_emb is not None:
            
            # presence of appended cls embed (CoCa) overrides pool_type, always take last token
            # changed the pool_type into
            pooled, tokens = text_global_pool(x, pool_type='last')
            pooled = self.ln_final(pooled)  # final LN applied after pooling in this case
            #print(f"[TextTransformer] using CLS pooling, x.shape={x.shape}")
        else:
            x = self.ln_final(x)
            pooled, tokens = text_global_pool(x, text, pool_type=self.pool_type)
            #print(f"[TextTransformer] using generic pool_type={self.pool_type}, x.shape={x.shape}")

        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                pooled = self.text_projection(pooled)
            else:
                pooled = pooled @ self.text_projection

        if self.embed_unc:
            if isinstance(self.text_uncertainty_projection, nn.Linear):
                std_pooled = self.text_uncertainty_projection(pooled)
            else:
                std_pooled = pooled @ self.text_uncertainty_projection

        if self.embed_unc:
            return {"mean": pooled, "std": std_pooled, "tokens": tokens}

        if self.output_tokens:
            return pooled, tokens

        return {"mean": pooled, "tokens": tokens}
