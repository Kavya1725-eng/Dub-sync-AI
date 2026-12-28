"""
Verification script specifically testing Wav2Lip TorchScript checkpoint loading from .env configuration.
Verifies:
1. Checkpoint path is read from .env (via config / BaseConfig).
2. File exists and is non-empty (>1KB).
3. Checkpoint loads successfully into LipSyncService via load_model().
4. Loaded model is placed on the configured CPU/CUDA device.
5. No fallback is triggered during model load.
"""

import os
import unittest
import torch
from pathlib import Path
from dotenv import load_dotenv

# Ensure .env is loaded
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

from config import BaseConfig
from services.lipsync_service import LipSyncService, CheckpointNotFoundError, InvalidCheckpointError


class Wav2LipCheckpointLoadingTestCase(unittest.TestCase):
    """Test case verifying Wav2Lip-SD-GAN checkpoint loading."""

    def test_checkpoint_path_from_env(self):
        env_path = os.getenv("WAV2LIP_CHECKPOINT_PATH")
        self.assertIsNotNone(env_path, "WAV2LIP_CHECKPOINT_PATH must be set in .env")
        self.assertEqual(BaseConfig.WAV2LIP_CHECKPOINT_PATH, env_path)

    def test_checkpoint_file_exists_and_non_empty(self):
        chk_path = Path(BaseConfig.WAV2LIP_CHECKPOINT_PATH)
        if not chk_path.is_absolute():
            chk_path = BaseConfig.BASE_DIR / chk_path
        
        self.assertTrue(chk_path.exists(), f"Checkpoint file not found at {chk_path}")
        self.assertTrue(chk_path.is_file(), f"Checkpoint path is not a file: {chk_path}")
        self.assertGreater(chk_path.stat().st_size, 1024, "Checkpoint file is too small / empty")

    def test_torchscript_checkpoint_loads_successfully(self):
        # allow_fallback=False ensures no fallback is masked
        service = LipSyncService(
            checkpoint_path=BaseConfig.WAV2LIP_CHECKPOINT_PATH,
            allow_fallback=False
        )
        
        # Verify validation passes
        is_ok, err_msg = service.validate_checkpoint()
        self.assertTrue(is_ok, f"validate_checkpoint failed: {err_msg}")
        self.assertIsNone(err_msg)

        # Load model
        model = service.load_model()
        self.assertIsNotNone(model)
        
        # Verify device placement
        # For TorchScript / nn.Module, check parameters or buffer devices
        params = list(model.parameters())
        if params:
            param_device = params[0].device
            self.assertEqual(param_device.type, service.device.type)

        # Verify model evaluation mode
        self.assertFalse(model.training)

    def test_environment_status_reports_ready(self):
        service = LipSyncService()
        status = service.check_environment_compatibility()
        self.assertTrue(status.checkpoint_exists)
        self.assertTrue(status.checkpoint_valid)
        self.assertIsNone(status.checkpoint_error)
        self.assertTrue(status.can_run_wav2lip)


if __name__ == "__main__":
    unittest.main()
