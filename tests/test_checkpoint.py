"""Tests for checkpoint saving and loading functionality."""

import pytest
import torch
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from training.trainer import Trainer
from config import Config, DataConfig, ModelConfig, TrainingConfig


def _find_run_dir(task_dir):
    """Helper to find run directory in simplified structure.

    New structure: task_dir/run_name/
    """
    # Find any run directory directly under task
    run_dirs = [d for d in task_dir.iterdir() if d.is_dir()]
    if not run_dirs:
        return None
    return run_dirs[0]


class TestCheckpointSaving:
    """Test checkpoint saving functionality."""

    @pytest.fixture
    def mock_trainer(self):
        """Create a mock trainer for testing."""
        config = Config(
            data=DataConfig(task="ES"),
            model=ModelConfig(model_type="convtasnet"),  # Required for new structure
            training=TrainingConfig(),
        )

        # Use simple real model instead of mock
        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(10, 5)

        model = SimpleModel()
        mock_logger = Mock()
        mock_train_loader = Mock()
        mock_train_loader.batch_size = 4
        mock_val_loader = Mock()

        # Correct Trainer signature
        trainer = Trainer(
            model=model,
            train_loader=mock_train_loader,
            val_loader=mock_val_loader,
            config=config,
            device="cpu",
            logger=mock_logger,
            wandb_logger=None,
        )

        return trainer

    def test_save_checkpoint_creates_hierarchical_structure(self, mock_trainer):
        """Test that _save_checkpoint creates hierarchical directory structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Save checkpoint
            mock_trainer._save_checkpoint(epoch=5, val_sisdr=10.5, save_dir=save_dir)

            # Check hierarchical structure exists: checkpoints/convtasnet/ES/run_*/model.pt
            model_dir = save_dir / "convtasnet"
            task_dir = model_dir / "ES"

            assert model_dir.exists(), "Model directory should exist"
            assert task_dir.exists(), "Task directory should exist"

            # Find run directory (directly under task now)
            run_dirs = [d for d in task_dir.iterdir() if d.is_dir()]
            assert len(run_dirs) >= 1, "At least one run directory should exist"
            run_dir = run_dirs[0]

            # Check checkpoint file exists
            checkpoint_files = list(run_dir.glob("*_best.pt"))
            assert len(checkpoint_files) > 0, "Should have checkpoint files"
            checkpoint_file = checkpoint_files[0]
            assert checkpoint_file.exists(), "Checkpoint file should exist"

            # Load and verify checkpoint contents
            checkpoint = torch.load(checkpoint_file)
            assert "epoch" in checkpoint
            assert checkpoint["epoch"] == 5
            assert "val_sisdr" in checkpoint
            assert checkpoint["val_sisdr"] == 10.5
            assert "model_state_dict" in checkpoint
            assert "optimizer_state_dict" in checkpoint
            assert "config" in checkpoint

    def test_save_checkpoint_creates_config_yaml(self, mock_trainer):
        """Test that _save_checkpoint saves config.yaml alongside checkpoint."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            mock_trainer._save_checkpoint(epoch=1, val_sisdr=8.0, save_dir=save_dir)

            # Find run directory
            task_dir = save_dir / "convtasnet" / "ES"
            run_dir = _find_run_dir(task_dir)
            assert run_dir is not None, "Run directory should exist"

            # Check config.yaml exists
            config_file = run_dir / "config.yaml"
            assert config_file.exists(), "config.yaml should exist"

            # Verify it's valid YAML
            import yaml
            with open(config_file, 'r') as f:
                config_data = yaml.safe_load(f)

            assert "model" in config_data
            assert "data" in config_data
            assert "training" in config_data

    def test_save_checkpoint_creates_directory_if_missing(self, mock_trainer):
        """Test that _save_checkpoint creates save directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / "nonexistent" / "nested" / "dir"

            # Directory should not exist initially
            assert not save_dir.exists()

            # Save checkpoint
            mock_trainer._save_checkpoint(epoch=1, val_sisdr=5.0, save_dir=save_dir)

            # Directory structure should now exist
            task_dir = save_dir / "convtasnet" / "ES"
            assert task_dir.exists()

            run_dir = _find_run_dir(task_dir)
            assert run_dir is not None, "Run directory should exist"

    def test_save_checkpoint_includes_config(self, mock_trainer):
        """Test that checkpoint includes serialized config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            mock_trainer._save_checkpoint(epoch=1, val_sisdr=8.0, save_dir=save_dir)

            # Find checkpoint file
            task_dir = save_dir / "convtasnet" / "ES"
            run_dir = _find_run_dir(task_dir)
            checkpoint_files = list(run_dir.glob("*_best.pt"))
            assert len(checkpoint_files) > 0, "Should have checkpoint files"
            checkpoint_file = checkpoint_files[0]

            checkpoint = torch.load(checkpoint_file)

            # Verify config was saved correctly
            assert "config" in checkpoint
            assert "model" in checkpoint["config"]
            assert "data" in checkpoint["config"]
            assert "training" in checkpoint["config"]

            # Verify config values
            assert checkpoint["config"]["data"]["task"] == "ES"

    def test_save_checkpoint_logs_message(self, mock_trainer):
        """Test that _save_checkpoint logs a message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            mock_trainer._save_checkpoint(epoch=1, val_sisdr=12.3, save_dir=save_dir)

            # Verify logger was called with checkpoint info
            assert mock_trainer.logger.info.called
            # Check for checkpoint path in one of the log messages
            log_messages = [call[0][0] for call in mock_trainer.logger.info.call_args_list]
            assert any("Saved best model" in msg for msg in log_messages)

    def test_save_checkpoint_with_wandb_logger(self, mock_trainer):
        """Test that checkpoint is logged to W&B if logger exists."""
        mock_wandb = Mock()
        mock_wandb.enabled = False  # Disable to avoid run.name check
        mock_trainer.wandb_logger = mock_wandb
        mock_trainer.current_epoch = 10

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            mock_trainer._save_checkpoint(epoch=10, val_sisdr=15.0, save_dir=save_dir)

            # The model is uploaded here; best_val_sisdr rides on the epoch's
            # metrics commit in _validate_and_record (a second log at the same
            # step would be dropped by W&B).
            mock_wandb.log_metrics.assert_not_called()
            mock_wandb.log_model.assert_called_once()


class TestCheckpointLoading:
    """Test checkpoint loading functionality."""

    @pytest.fixture
    def mock_trainer(self):
        """Create a mock trainer for testing."""
        config = Config(
            data=DataConfig(task="ES"),
            model=ModelConfig(model_type="convtasnet"),
            training=TrainingConfig(),
        )

        # Use simple real model instead of mock
        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(10, 5)

        model = SimpleModel()
        mock_logger = Mock()
        mock_train_loader = Mock()
        mock_train_loader.batch_size = 4
        mock_val_loader = Mock()

        # Correct Trainer signature
        trainer = Trainer(
            model=model,
            train_loader=mock_train_loader,
            val_loader=mock_val_loader,
            config=config,
            device="cpu",
            logger=mock_logger,
            wandb_logger=None,
        )

        return trainer

    def test_load_checkpoint_restores_state(self, mock_trainer):
        """Test that load_checkpoint restores model and optimizer state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Save a real checkpoint first
            mock_trainer._save_checkpoint(epoch=5, val_sisdr=12.5, save_dir=save_dir)

            # Save original state
            original_state = {k: v.clone() for k, v in mock_trainer.model.state_dict().items()}

            # Modify model state
            with torch.no_grad():
                for param in mock_trainer.model.parameters():
                    param.add_(1.0)

            # Find checkpoint file
            task_dir = save_dir / "convtasnet" / "ES"
            run_dir = _find_run_dir(task_dir)
            checkpoint_files = list(run_dir.glob("*_best.pt"))
            assert len(checkpoint_files) > 0, "Should have checkpoint files"
            checkpoint_file = checkpoint_files[0]

            # Load checkpoint
            mock_trainer.load_checkpoint(str(checkpoint_file))

            # Verify state was restored to original
            for key in original_state:
                assert torch.allclose(
                    mock_trainer.model.state_dict()[key], original_state[key]
                )

            # Verify epoch and best_val_sisdr were updated
            assert mock_trainer.current_epoch == 6  # epoch + 1
            assert mock_trainer.best_val_sisdr == 12.5

    def test_load_checkpoint_handles_legacy_format(self, mock_trainer):
        """Test that load_checkpoint handles checkpoints without best_val_sisdr."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Save a checkpoint then modify it to legacy format
            mock_trainer._save_checkpoint(epoch=3, val_sisdr=10.0, save_dir=save_dir)

            # Find checkpoint file
            task_dir = save_dir / "convtasnet" / "ES"
            run_dir = _find_run_dir(task_dir)
            checkpoint_files = list(run_dir.glob("*_best.pt"))
            assert len(checkpoint_files) > 0, "Should have checkpoint files"
            checkpoint_file = checkpoint_files[0]

            # Load and modify to legacy format
            checkpoint = torch.load(checkpoint_file)
            # Simulate legacy format (no best_val_sisdr key, only val_sisdr)
            if "best_val_sisdr" in checkpoint:
                del checkpoint["best_val_sisdr"]
            torch.save(checkpoint, checkpoint_file)

            # Load checkpoint
            mock_trainer.load_checkpoint(str(checkpoint_file))

            # Should fall back to val_sisdr
            assert mock_trainer.best_val_sisdr == 10.0

    def test_load_checkpoint_logs_message(self, mock_trainer):
        """Test that load_checkpoint logs resume information."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Save a real checkpoint first
            mock_trainer._save_checkpoint(epoch=7, val_sisdr=9.5, save_dir=save_dir)

            # Reset logger mock to clear the save checkpoint call
            mock_trainer.logger.reset_mock()

            # Find checkpoint file
            task_dir = save_dir / "convtasnet" / "ES"
            run_dir = _find_run_dir(task_dir)
            checkpoint_files = list(run_dir.glob("*_best.pt"))
            assert len(checkpoint_files) > 0, "Should have checkpoint files"
            checkpoint_file = checkpoint_files[0]

            # Load checkpoint
            mock_trainer.load_checkpoint(str(checkpoint_file))

            # Verify log message (1-based epochs, as in every other log line)
            mock_trainer.logger.info.assert_called_with(
                "Loaded the checkpoint of epoch 8 (best SI-SDR: 9.50 dB), continuing with epoch 9"
            )


class TestResumeOptimizerStepDevice:
    """Regression test: Adam `step` counters must stay on CPU after resume.

    load_checkpoint used to torch.load with map_location="cuda", which parked
    the per-param `step` tensors on the GPU; optimizer.load_state_dict leaves
    `step` wherever it arrives (it only re-homes it for capturable/fused
    optimizers), and CUDA step tensors cost a GPU->CPU sync per parameter on
    every optimizer.step() — measured as a 7-25% permanent slowdown of a
    resumed run vs. the same run fresh.
    """

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_resume_keeps_step_counters_on_cpu(self):
        config = Config(
            data=DataConfig(task="ES"),
            model=ModelConfig(model_type="convtasnet"),
            training=TrainingConfig(),
        )

        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(10, 5)

            def forward(self, x):
                return self.layer(x)

        def make_trainer():
            mock_train_loader = Mock()
            mock_train_loader.batch_size = 4
            return Trainer(
                model=SimpleModel(),
                train_loader=mock_train_loader,
                val_loader=Mock(),
                config=config,
                device="cuda",
                logger=Mock(),
                wandb_logger=None,
            )

        # Train one step so the optimizer state (incl. `step`) exists, then save.
        trainer = make_trainer()
        loss = trainer.model(torch.randn(4, 10, device="cuda")).sum()
        loss.backward()
        trainer.optimizer.step()

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)
            trainer._save_checkpoint(epoch=1, val_sisdr=5.0, save_dir=save_dir)
            run_dir = _find_run_dir(save_dir / "convtasnet" / "ES")
            checkpoint_file = next(run_dir.glob("*_best.pt"))

            resumed = make_trainer()
            resumed.load_checkpoint(str(checkpoint_file))

        states = list(resumed.optimizer.state.values())
        assert states, "optimizer state should be populated after resume"
        for state in states:
            step = state.get("step")
            if torch.is_tensor(step):
                assert step.device.type == "cpu", (
                    f"Adam `step` counter on {step.device} — CUDA step tensors "
                    "make every optimizer.step() sync per-param (slow resume bug)"
                )
            # The moment tensors must still land on the param device.
            for key in ("exp_avg", "exp_avg_sq"):
                assert state[key].device.type == "cuda", (
                    f"{key} should be moved to the param device on resume"
                )


class TestCheckpointIntegration:
    """Integration tests for save/load cycle."""

    def test_save_load_cycle_preserves_state(self):
        """Test that saving and loading preserves all state correctly."""
        from config import ConvTasNetParams

        config = Config(
            data=DataConfig(task="ES"),
            model=ModelConfig(
                model_type="convtasnet",
                convtasnet=ConvTasNetParams(N=128, B=128, H=256),
            ),
            training=TrainingConfig(lr=0.001, num_epochs=10),
        )

        # Create simple model
        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(10, 5)

            def forward(self, x):
                return self.layer(x)

        model = SimpleModel()

        mock_logger = Mock()
        mock_train_loader = Mock()
        mock_train_loader.batch_size = 4
        mock_val_loader = Mock()

        trainer = Trainer(
            model=model,
            train_loader=mock_train_loader,
            val_loader=mock_val_loader,
            config=config,
            device="cpu",
            logger=mock_logger,
            wandb_logger=None,
        )

        # Save original state
        original_model_state = {k: v.clone() for k, v in model.state_dict().items()}

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Save checkpoint
            trainer._save_checkpoint(epoch=3, val_sisdr=11.0, save_dir=save_dir)

            # Modify model state
            with torch.no_grad():
                for param in model.parameters():
                    param.add_(1.0)

            # Find checkpoint file
            task_dir = save_dir / "convtasnet" / "ES"
            run_dir = _find_run_dir(task_dir)
            checkpoint_files = list(run_dir.glob("*_best.pt"))
            assert len(checkpoint_files) > 0, "Should have checkpoint files"
            checkpoint_file = checkpoint_files[0]

            # Load checkpoint
            trainer.load_checkpoint(str(checkpoint_file))

            # Verify state was restored
            for key in original_model_state:
                assert torch.allclose(
                    model.state_dict()[key], original_model_state[key]
                ), f"State mismatch for {key}"

            # Verify training state
            assert trainer.current_epoch == 4  # epoch + 1
            assert trainer.best_val_sisdr == 11.0


class TestConfigurableCheckpointing:
    """Test configurable checkpoint naming (overwrite best vs keep history)."""

    @pytest.fixture
    def mock_trainer(self):
        """Create a mock trainer for testing."""
        config = Config(
            data=DataConfig(task="ES"),
            model=ModelConfig(model_type="convtasnet"),
            training=TrainingConfig(),
        )

        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(10, 5)

        model = SimpleModel()
        mock_logger = Mock()
        mock_train_loader = Mock()
        mock_train_loader.batch_size = 4
        mock_val_loader = Mock()

        trainer = Trainer(
            model=model,
            train_loader=mock_train_loader,
            val_loader=mock_val_loader,
            config=config,
            device="cpu",
            logger=mock_logger,
            wandb_logger=None,
        )
        return trainer

    def test_default_overwrites_best_checkpoint(self, mock_trainer):
        """Test default behavior: overwrites 'best' file."""
        mock_trainer.config.training.save_all_checkpoints = False
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Save first best
            mock_trainer._save_checkpoint(epoch=1, val_sisdr=5.0, save_dir=save_dir)
            
            task_dir = save_dir / "convtasnet" / "ES"
            run_dir = _find_run_dir(task_dir)
            
            # Should have _best.pt
            best_file = run_dir / "convtasnet_ES_best.pt"
            assert best_file.exists()
            assert not (run_dir / "convtasnet_ES_epoch2.pt").exists()
            
            # Save better one
            mock_trainer._save_checkpoint(epoch=2, val_sisdr=6.0, save_dir=save_dir)
            
            # Should still only be one best file, overwritten
            assert best_file.exists()
            checkpoint = torch.load(best_file)
            assert checkpoint["epoch"] == 2
            assert len(list(run_dir.glob("*.pt"))) == 1

    def test_flag_saves_all_checkpoints(self, mock_trainer):
        """Test flag behavior: saves epoch-specific files."""
        mock_trainer.config.training.save_all_checkpoints = True
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Save first best
            mock_trainer._save_checkpoint(epoch=1, val_sisdr=5.0, save_dir=save_dir)
            
            task_dir = save_dir / "convtasnet" / "ES"
            run_dir = _find_run_dir(task_dir)
            
            # Should have epoch2.pt (1-based index in filename)
            assert (run_dir / "convtasnet_ES_epoch2.pt").exists()
            
            # Save better one
            mock_trainer._save_checkpoint(epoch=2, val_sisdr=6.0, save_dir=save_dir)
            
            # Should have both files
            assert (run_dir / "convtasnet_ES_epoch2.pt").exists()
            assert (run_dir / "convtasnet_ES_epoch3.pt").exists()
            assert len(list(run_dir.glob("*.pt"))) == 2
