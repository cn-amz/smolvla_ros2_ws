#!/usr/bin/env python3
"""Seed-only adapter around the frozen continuous training/evaluation launcher."""
import json
from pathlib import Path
import run_residual_learning_curve as launcher
from monitor_residual_training import CONFIG,validate_variant
_original_validate=launcher.validate

def validate_replication(path):
 base,frozen,free=_original_validate(CONFIG)
 candidate=json.loads(Path(path).read_text());validate_variant(candidate,base)
 return candidate,frozen,free

def main():
 # The original launcher remains byte-for-byte unchanged for the active seed42.
 launcher.validate=validate_replication
 try:
  launcher.main()
 finally:
  launcher.validate=_original_validate

if __name__=='__main__':main()
