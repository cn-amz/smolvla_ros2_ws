"""Original-normalization training boundary and strict trainable overlays."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import torch
from banana_direct.pytorch_policy import rtc_arrays
from .objectives import cfm_mean

LANGUAGE_PROTOCOLS=('deployment-v1','training-newline-v1')

def configure_language(network,protocol):
    """Make original training/deployment language conditions explicit in new trials."""
    if protocol not in LANGUAGE_PROTOCOLS:raise ValueError('Unknown language protocol')
    task='pick the banana and place it on the white paper'
    if protocol=='training-newline-v1':
        saved=json.loads((network.checkpoint/'policy_preprocessor.json').read_text())
        if not any(s['registry_name']=='smolvla_new_line_processor' for s in saved['steps']):
            raise ValueError('Original checkpoint has no newline processor')
        task+='\n'
    encoded=network.model.vlm_with_expert.processor.tokenizer(task,max_length=48,padding='max_length',
                                                              truncation=True,return_tensors='pt')
    tokens=encoded['input_ids'].to(network.device);masks=encoded['attention_mask'].bool().to(network.device)
    network.lang_tokens=tokens;network.lang_masks=masks;network.language_protocol=protocol
    return {'protocol':protocol,'task':task,'active_count':int(masks.sum().item()),
            'active_tokens':tokens[masks].tolist(),
            'tokens_sha256':hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
            'masks_sha256':hashlib.sha256(masks.cpu().numpy().tobytes()).hexdigest()}

def prepare_actions(raw,mean,std,is_pad):
    if raw.shape!=(50,7) or mean.shape!=(7,) or std.shape!=(7,) or is_pad.shape!=(50,):
        raise ValueError('Original 50x7 action chunk and original 7D normalization required')
    if is_pad.dtype!=torch.bool or not all(torch.isfinite(v).all() for v in (raw,mean,std)) or not (std>0).all():
        raise ValueError('Finite actions, positive original std, boolean episode padding required')
    padded=torch.zeros(1,50,32,dtype=torch.float32,device=raw.device)
    padded[0,:,:7]=(raw-mean)/(std+1e-8)
    return padded,(~is_pad)[None]

def overlay_trainable(model,tensors):
    expected={k:p for k,p in model.named_parameters() if p.requires_grad}
    if set(tensors)!=set(expected):raise ValueError('Trainable overlay keys must match exactly; frozen keys forbidden')
    for k,p in expected.items():
        v=tensors[k]
        if v.shape!=p.shape or v.dtype!=p.dtype or not torch.isfinite(v).all():
            raise ValueError('Overlay shape/dtype/finite mismatch: '+k)
    with torch.no_grad():
        for k,p in expected.items():p.copy_(tensors[k].to(p.device))

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load_overlay(network,directory):
    from safetensors.torch import load_file
    directory=Path(directory)
    metadata=json.loads((directory/'weights.json').read_text())
    if metadata['base_checkpoint_sha256']!=sha(network.checkpoint/'model.safetensors'):
        raise ValueError('Overlay bound to different base checkpoint')
    if metadata['trainable_sha256']!=sha(directory/'trainable.safetensors'):
        raise ValueError('Overlay hash mismatch')
    if metadata.get('language_protocol','deployment-v1')!=getattr(network,'language_protocol','deployment-v1'):
        raise ValueError('Overlay language protocol mismatch')
    overlay_trainable(network.policy,load_file(str(directory/'trainable.safetensors'),device='cpu'))
    return metadata

def online_cfm(network,record,noise,time):
    action=network.tensor(record['normalized'][None])
    x=time[:,None,None]*noise+(1-time[:,None,None])*action
    flat,masks=network.encode_prefix(record['wrist'],record['external'],record['state'])
    previous,mask=rtc_arrays(record['leftover'] if len(record['leftover']) else None)
    velocity=network.denoise_step(x,time,flat,masks,network.tensor(previous),network.tensor(mask))
    errors=(velocity-(noise-action)).square()
    valid=torch.ones(1,50,dtype=torch.bool,device=network.device)
    return cfm_mean(errors,valid,32)

def demo_cfm(network,sample,noise=None,time=None):
    def hwc(key):return sample[key].numpy().transpose(1,2,0)
    images,masks,state=network.prepare_inputs(hwc('observation.images.wrist_rgb'),
                                            hwc('observation.images.external_rgb'),sample['observation.state'].numpy())
    action,valid=prepare_actions(sample['action'].to(network.device),network.action_mean,network.action_std,
                                 sample['action_is_pad'].to(network.device))
    errors=network.model(images,masks,network.lang_tokens,network.lang_masks,state,action,noise=noise,time=time)
    return cfm_mean(errors,valid,7)
