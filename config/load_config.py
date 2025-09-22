# --------------------------------------------------------------------------------
# -- Copyright (c) 2025
# -- License : See license.txt for copying permission.
# -- --
# -- Project :
# -- Purpose :
# -- Author  : hoanglh
# --------------------------------------------------------------------------------

import json
import torch
from types import SimpleNamespace

def set(path: str):
    """Load JSON config and convert to SimpleNamespace for dot-access."""
    with open(path, "r") as f:
        cfg_dict = json.load(f)
    cfg_dict = json_to_namespace(cfg_dict)

    model_args = SimpleNamespace()
    model_args.base_snr = cfg_dict.training.base_snr
    model_args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_args.inv_cdim = 32 # default value
    model_args.var_cdim = 32 # default value
    model_args.bs = cfg_dict.training.batch_size
    model_args.ds = cfg_dict.training.dataset
    model_args.snr_list = cfg_dict.training.snr_list

    model_args.ratio = 1/6 # default value
    
    model_args.channel_number = 32
    model_args.channel_type = cfg_dict.channel.type
    model_args.image_dims = (3, 32, 32)
    model_args.downsample = cfg_dict.channel.downsample
    model_args.pass_channel = cfg_dict.channel.active
    
    model_args.encoder_kwargs = {
        k: getattr(cfg_dict.encoder, k) for k in (
            'img_size', 'patch_size', 'in_chans', 'embed_dims', 'depths',
            'num_heads', 'C', 'window_size', 'mlp_ratio', 'qkv_bias',
            'qk_scale', 'patch_norm'
        )
    }

    model_args.decoder_kwargs = {
        k: getattr(cfg_dict.decoder, k) for k in (
            'img_size', 'embed_dims', 'depths', 'num_heads', 'C',
            'num_heads', 'C', 'window_size', 'qkv_bias', 'qk_scale',
            'patch_norm'
        )
    }

    model_args.encoder_kwargs['norm_layer'] = torch.nn.LayerNorm
    model_args.decoder_kwargs['norm_layer'] = torch.nn.LayerNorm

    return model_args

def json_to_namespace(d):
    """Recursively convert dict -> SimpleNamespace"""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: json_to_namespace(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [json_to_namespace(x) for x in d]
    else:
        return d

    
