"""Catch missing newline, changed historical tokens and mixed-language overlays."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'rl'))

class FineTuneLanguage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use the checkpoint's real tokenizer without importing generation dependencies.
        from transformers import GPT2TokenizerFast
        cls.tokenizer=GPT2TokenizerFast.from_pretrained(str(ROOT/'models/pick_banana_gripper_015000/vlm-assets'),local_files_only=True)

    def network(self):
        return SimpleNamespace(device=torch.device('cpu'),checkpoint=ROOT/'models/pick_banana_gripper_015000/pretrained_model',
                               model=SimpleNamespace(vlm_with_expert=SimpleNamespace(processor=SimpleNamespace(tokenizer=self.tokenizer))))

    def test_training_newline_reaches_network_tokens_and_mask(self):
        from banana_finetune import training
        self.assertTrue(hasattr(training,'configure_language'),'explicit language protocol missing')
        network=self.network();info=training.configure_language(network,'training-newline-v1')
        self.assertEqual(network.lang_tokens[network.lang_masks].tolist(),[18188,260,21285,284,1379,357,335,260,2537,1941,198])
        self.assertEqual(tuple(network.lang_tokens.shape),(1,48))
        self.assertEqual(info['active_count'],11)

    def test_deployment_protocol_preserves_original_baked_tokens(self):
        from banana_finetune import training
        self.assertTrue(hasattr(training,'configure_language'),'explicit language protocol missing')
        network=self.network();training.configure_language(network,'deployment-v1')
        self.assertEqual(network.lang_tokens[network.lang_masks].tolist(),[18188,260,21285,284,1379,357,335,260,2537,1941])
        self.assertFalse(network.lang_masks[0,10])

    def test_overlay_rejects_language_mismatch_before_weight_mutation(self):
        from banana_finetune.training import load_overlay,sha
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);base=root/'base';base.mkdir();(base/'model.safetensors').write_bytes(b'base-identity')
            model=torch.nn.Linear(1,1);old=model.weight.detach().clone()
            save_file({'weight':torch.ones_like(model.weight),'bias':torch.ones_like(model.bias)},str(root/'trainable.safetensors'))
            (root/'weights.json').write_text(json.dumps({'base_checkpoint_sha256':sha(base/'model.safetensors'),
               'trainable_sha256':sha(root/'trainable.safetensors'),'language_protocol':'training-newline-v1'}))
            network=SimpleNamespace(checkpoint=base,policy=model,language_protocol='deployment-v1')
            with self.assertRaisesRegex(ValueError,'language'):load_overlay(network,root)
            torch.testing.assert_close(model.weight,old)

if __name__=='__main__':unittest.main()
