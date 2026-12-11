"""Strict original-network loader matching the existing FP32 RTC ONNX export.

This module does not control hardware, modify checkpoints, or optimize parameters.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE.parent / 'gello_teleop'))
from smolvla_edge_deploy.edge.rtc_compat import build_prefix_mask


def correct_feature_config(data):
    result = copy.deepcopy(data)
    result['input_features'] = {
        'observation.state': {'type': 'STATE', 'shape': [7]},
        'observation.images.camera1': {'type': 'VISUAL', 'shape': [3, 480, 640]},
        'observation.images.camera2': {'type': 'VISUAL', 'shape': [3, 480, 640]},
        'observation.images.empty_camera_0': {'type': 'VISUAL', 'shape': [3, 480, 640]},
    }
    result['empty_cameras'] = 1
    return result


def frame_array(image):
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[-1] == 3:
        array = array.transpose(2, 0, 1)[None]
    elif array.ndim != 4 or array.shape[:2] != (1, 3):
        raise ValueError('RGB HWC or [1,3,H,W] image required')
    if array.dtype == np.uint8:
        array = array.astype(np.float32) / 255.
    elif array.dtype != np.float32:
        raise ValueError('uint8 or float32 camera input required')
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError('Finite camera pixels in [0,1] required')
    return np.ascontiguousarray(array)


def rtc_arrays(previous, inference_delay=0, execution_horizon=10):
    padded = np.zeros((1, 50, 32), np.float32)
    prefix_len = 0
    if previous is not None:
        prefix = np.asarray(previous, np.float32)
        if prefix.ndim != 2 or prefix.shape[1] != 32 or not np.isfinite(prefix).all():
            raise ValueError('Finite normalized leftover [N,32] required')
        prefix_len = min(len(prefix), 50)
        padded[0, :prefix_len] = prefix[:prefix_len]
    return padded, build_prefix_mask(prefix_len, inference_delay, execution_horizon, 50)[None]


def rtc_velocity(x, velocity, timestep, previous, mask, max_guidance_weight=10.):
    """Pure tensor identity correction used by the deployed G2 export."""
    x1 = x - timestep * velocity
    error = (previous - x1) * mask.view(1, 50, 1)
    tau = 1. - timestep
    s1 = (1. - tau) ** 2
    inverse_r2 = (s1 + tau ** 2) / s1
    maximum = torch.as_tensor(max_guidance_weight, dtype=x.dtype, device=x.device)
    c = torch.where(tau > 0, (1. - tau) / tau, maximum)
    weight = torch.minimum(torch.where(torch.isfinite(c * inverse_r2), c * inverse_r2, maximum), maximum)
    return velocity - weight * error


def patch_export_sinusoidal():
    """Match the original exporter FP32 position embedding, including op order."""
    import lerobot.policies.smolvla.modeling_smolvla as module

    def fp32(time, dimension, min_period, max_period, device='cpu'):
        if dimension % 2 or time.ndim != 1:
            raise ValueError('Even sinusoidal dimension and rank-one time required')
        fraction = torch.linspace(0., 1., dimension // 2, dtype=torch.float32, device=device)
        period = min_period * (max_period / min_period) ** fraction
        scaling = 1. / period * 2 * math.pi
        value = scaling[None, :] * time[:, None]
        return torch.cat([torch.sin(value), torch.cos(value)], dim=1)

    module.create_sinusoidal_pos_embedding = fp32


class OriginalSmolVLAPolicy:
    CHUNK = 50
    MAX_ACTION_DIM = 32
    ACTION_DIM = 7
    NUM_STEPS = 10
    DT = -.1

    def __init__(self, checkpoint, vlm_assets, *, device='cuda', corrected_features=True):
        import draccus
        from safetensors.torch import load_file, load_model
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        data = json.loads((self.checkpoint / 'config.json').read_text())
        if corrected_features:
            data = correct_feature_config(data)
        data.pop('type', None)
        data['vlm_model_name'] = str(Path(vlm_assets).resolve())
        # Construct architecture locally, then strictly load ALL original weights.
        # No VLM weight is left at its random initialization.
        data['load_vlm_weights'] = False
        data['device'] = 'cpu'
        config = draccus.decode(SmolVLAConfig, data)
        patch_export_sinusoidal()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        self.policy = SmolVLAPolicy(config).to(torch.float32)
        missing, unexpected = load_model(self.policy, str(self.checkpoint / 'model.safetensors'),
                                        strict=True, device='cpu')
        if missing or unexpected:
            raise RuntimeError(f'Incomplete checkpoint: missing={missing}, unexpected={unexpected}')
        self.load_report = {'strict': True, 'missing_keys': sorted(missing),
                            'unexpected_keys': sorted(unexpected),
                            'parameters': sum(p.numel() for p in self.policy.parameters()),
                            'trainable_parameters': sum(p.numel() for p in self.policy.parameters() if p.requires_grad)}
        self.policy = self.policy.to(self.device).eval()
        self.model = self.policy.model
        pre = load_file(str(self.checkpoint / 'policy_preprocessor_step_5_normalizer_processor.safetensors'))
        post = load_file(str(self.checkpoint / 'policy_postprocessor_step_0_unnormalizer_processor.safetensors'))
        self.state_mean = self.tensor(pre['observation.state.mean'])
        self.state_std = self.tensor(pre['observation.state.std'])
        self.action_mean = self.tensor(post['action.mean'])
        self.action_std = self.tensor(post['action.std'])
        for tensor in [self.state_mean, self.state_std, self.action_mean, self.action_std]:
            if tensor.shape != (7,) or not torch.isfinite(tensor).all():
                raise RuntimeError('Original seven-dimensional normalization is required')
        if not ((self.state_std > 0).all() and (self.action_std > 0).all()):
            raise RuntimeError('Positive standard deviations required')
        processor = self.model.vlm_with_expert.processor
        encoded = processor.tokenizer('pick the banana and place it on the white paper',
                                      max_length=48, padding='max_length', truncation=True,
                                      return_tensors='pt')
        self.lang_tokens = encoded['input_ids'].to(self.device)
        self.lang_masks = encoded['attention_mask'].bool().to(self.device)

    def tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def prepare_inputs(self, wrist, external, state):
        batch = {'observation.images.camera1': self.tensor(frame_array(wrist)),
                 'observation.images.camera2': self.tensor(frame_array(external))}
        images, image_masks = self.policy.prepare_images(batch)
        state = self.tensor(np.asarray(state, np.float32).reshape(1, -1))
        if state.shape != (1, 7) or not torch.isfinite(state).all():
            raise ValueError('Finite original state [7] required')
        normalized = (state - self.state_mean[None]) / (self.state_std[None] + 1e-8)
        padded = self.policy.prepare_state({'observation.state': normalized})
        return images, image_masks, padded

    def encode_prefix(self, wrist, external, state):
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        images, image_masks, padded = self.prepare_inputs(wrist, external, state)
        embeddings, masks, attention_masks = self.model.embed_prefix(
            images, image_masks, self.lang_tokens, self.lang_masks, padded)
        _, cache = self.model.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(masks, attention_masks),
            position_ids=torch.cumsum(masks.to(torch.int64), dim=1) - 1,
            past_key_values=None, inputs_embeds=[embeddings, None],
            use_cache=True, fill_kv_cache=True)
        n = len(cache)
        flat = [cache[i]['key_states'] for i in range(n)] + [cache[i]['value_states'] for i in range(n)]
        return flat, masks.float()

    def denoise_step(self, x, timestep, flat, masks, previous, prefix_mask):
        layers = len(flat) // 2
        cache = {i: {'key_states': flat[i], 'value_states': flat[layers + i]} for i in range(layers)}
        velocity = self.model.denoise_step(x_t=x, prefix_pad_masks=masks.bool(),
                                           past_key_values=cache, timestep=timestep)
        return rtc_velocity(x, velocity, timestep, previous, prefix_mask)

    @torch.no_grad()
    def compute_action_chunk_full(self, wrist, external, state, noise=None,
                                  inference_delay=0, prev_chunk_left_over=None):
        flat, masks = self.encode_prefix(wrist, external, state)
        if noise is None:
            raise ValueError('Explicit sampling noise required for reproducible verification')
        x = self.tensor(noise)
        if x.shape != (1, 50, 32) or not torch.isfinite(x).all():
            raise ValueError('Finite explicit noise [1,50,32] required')
        prev, mask = rtc_arrays(prev_chunk_left_over, inference_delay)
        prev, mask = self.tensor(prev), self.tensor(mask)
        for i in range(10):
            timestep = self.tensor([1. + i * self.DT])
            x = x + self.DT * self.denoise_step(x, timestep, flat, masks, prev, mask)
        normalized = x[0]
        raw = normalized[:, :7] * self.action_std + self.action_mean
        if not torch.isfinite(raw).all() or not torch.isfinite(normalized).all():
            raise RuntimeError('Nonfinite original network output')
        return normalized.cpu().numpy().copy(), raw.cpu().numpy().copy()
