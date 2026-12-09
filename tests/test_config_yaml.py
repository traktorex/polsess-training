"""Tests for YAML configuration loading and priority system."""

import pytest
import tempfile
import yaml
from pathlib import Path
from unittest.mock import patch
from config import (
    Config,
    DataConfig,
    ModelConfig,
    TrainingConfig,
    load_config_from_yaml,
    save_config_to_yaml,
    get_config_from_args
)


@pytest.fixture(autouse=True)
def _data_root_exists(tmp_path_factory, monkeypatch):
    """Point the default data_root at an existing folder.

    The entry points check that data_root exists, and its default is a corpus
    folder under the home directory that a fresh machine does not have. Tests
    about POLSESS_DATA_ROOT itself set or delete it again.
    """
    monkeypatch.setenv("POLSESS_DATA_ROOT", str(tmp_path_factory.mktemp("corpus")))


class TestYAMLLoading:
    """Test YAML configuration file loading."""

    def test_load_config_from_yaml_basic(self):
        """Test loading a simple YAML config."""
        yaml_content = """
data:
  batch_size: 8
  task: EB

model:
  convtasnet:
    N: 512
    B: 512

training:
  lr: 0.0001
  num_epochs: 50
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "test_config.yaml"
            yaml_path.write_text(yaml_content)

            config = load_config_from_yaml(str(yaml_path))

            assert config.data.batch_size == 8
            assert config.data.task == 'EB'
            assert config.model.convtasnet.N == 512
            assert config.model.convtasnet.B == 512
            assert config.training.lr == 0.0001
            assert config.training.num_epochs == 50

    def test_load_config_partial_yaml(self):
        """Test that partial YAML uses defaults for missing values."""
        yaml_content = """
data:
  batch_size: 16

training:
  lr: 0.001
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "test_config.yaml"
            yaml_path.write_text(yaml_content)

            config = load_config_from_yaml(str(yaml_path))

            # Specified values
            assert config.data.batch_size == 16
            assert config.training.lr == 0.001

            # Default values should be used
            assert config.data.task == 'ES'  # default
            assert config.model.convtasnet.N == 256  # default

    def test_load_config_empty_sections(self):
        """Test loading YAML with empty sections."""
        yaml_content = """
data:
  batch_size: 4

model:

training:
  lr: 0.002
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "test_config.yaml"
            yaml_path.write_text(yaml_content)

            config = load_config_from_yaml(str(yaml_path))

            assert config.data.batch_size == 4
            assert config.training.lr == 0.002
            # Model section should use all defaults
            assert config.model.convtasnet.N == 256

    def test_load_config_invalid_yaml(self):
        """Test that invalid YAML raises appropriate error."""
        # Invalid YAML with improper indentation
        yaml_content = """
data:
batch_size: 8
  task: ES
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "test_config.yaml"
            yaml_path.write_text(yaml_content)

            with pytest.raises(yaml.YAMLError):
                load_config_from_yaml(str(yaml_path))


class TestYAMLSaving:
    """Test YAML configuration file saving."""

    def test_save_config_to_yaml_creates_file(self):
        """Test that save_config_to_yaml creates a valid YAML file."""
        from config import ConvTasNetParams
        config = Config(
            data=DataConfig(batch_size=8, task='EB'),
            model=ModelConfig(convtasnet=ConvTasNetParams(N=512, B=512)),
            training=TrainingConfig(lr=0.0001, num_epochs=50)
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = Path(tmpdir) / "test_config.yaml"

            save_config_to_yaml(config, str(temp_path))

            # Verify file was created
            assert temp_path.exists()

            # Load and verify contents
            loaded_yaml = yaml.safe_load(temp_path.read_text())

            assert loaded_yaml['data']['batch_size'] == 8
            assert loaded_yaml['data']['task'] == 'EB'
            assert loaded_yaml['model']['convtasnet']['N'] == 512
            assert loaded_yaml['training']['lr'] == 0.0001

    def test_save_load_roundtrip(self):
        """Test that saving and loading config preserves all values."""
        from config import ConvTasNetParams
        original_config = Config(
            data=DataConfig(
                batch_size=12,
                task='SB',
                num_workers=8
            ),
            model=ModelConfig(
                convtasnet=ConvTasNetParams(
                    N=128,
                    B=128,
                    H=256,
                    P=3,
                    X=8,
                    R=4,
                    C=2
                )
            ),
            training=TrainingConfig(
                lr=0.0005,
                num_epochs=100,
                weight_decay=0.0002,
                grad_clip_norm=10.0
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = Path(tmpdir) / "test_config.yaml"

            # Save
            save_config_to_yaml(original_config, str(temp_path))

            # Load
            loaded_config = load_config_from_yaml(str(temp_path))

            # Verify all values match
            assert loaded_config.data.batch_size == original_config.data.batch_size
            assert loaded_config.data.task == original_config.data.task
            assert loaded_config.data.num_workers == original_config.data.num_workers

            assert loaded_config.model.convtasnet.N == original_config.model.convtasnet.N
            assert loaded_config.model.convtasnet.B == original_config.model.convtasnet.B
            assert loaded_config.model.convtasnet.H == original_config.model.convtasnet.H
            assert loaded_config.model.convtasnet.C == original_config.model.convtasnet.C

            assert loaded_config.training.lr == original_config.training.lr
            assert loaded_config.training.num_epochs == original_config.training.num_epochs
            assert loaded_config.training.weight_decay == original_config.training.weight_decay


class TestConfigPrioritySystem:
    """Test configuration priority system (YAML < CLI args)."""

    def test_cli_args_override_yaml(self):
        """Test that CLI arguments override YAML config values."""
        yaml_content = """
data:
  dataset_type: polsess
  batch_size: 4
  task: ES

training:
  lr: 0.001
  num_epochs: 10
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "test_config.yaml"
            yaml_path.write_text(yaml_content)

            # Simulate CLI args that override YAML (only supported quick-switch args)
            test_args = [
                '--config', str(yaml_path),
                '--task', 'EB',           # Override YAML value of ES
                '--dataset-type', 'libri2mix'  # Override YAML value of polsess
            ]

            with patch('sys.argv', ['train.py'] + test_args):
                config = get_config_from_args()

            # CLI values should take priority
            assert config.data.task == 'EB'       # From CLI, not ES from YAML
            assert config.data.dataset_type == 'libri2mix'  # From CLI, not polsess

            # Non-overridden values should come from YAML
            assert config.data.batch_size == 4  # From YAML
            assert config.training.num_epochs == 10  # From YAML

    def test_yaml_overrides_defaults(self):
        """Test that YAML values override hardcoded defaults."""
        yaml_content = """
data:
  batch_size: 32

model:
  convtasnet:
    N: 128

training:
  lr: 0.0002
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "test_config.yaml"
            yaml_path.write_text(yaml_content)

            test_args = ['--config', str(yaml_path)]

            with patch('sys.argv', ['train.py'] + test_args):
                config = get_config_from_args()

            # YAML values should override defaults
            assert config.data.batch_size == 32  # YAML overrides default 4
            assert config.model.convtasnet.N == 128         # YAML overrides default 256
            assert config.training.lr == 0.0002  # YAML overrides default 0.001

    def test_defaults_used_when_no_yaml_or_cli(self):
        """Test that defaults are used when neither YAML nor CLI args are provided."""
        test_args = []  # No config file, no overrides

        with patch('sys.argv', ['train.py'] + test_args):
            config = get_config_from_args()

        # Should use hardcoded defaults
        assert config.data.batch_size == 4  # default
        assert config.data.task == 'ES'     # default
        assert config.model.convtasnet.N == 256        # default
        assert config.training.lr == 0.001  # default

    def test_init_from_cli_sets_field_and_requires_config(self, tmp_path):
        yaml_path = tmp_path / "c.yaml"
        yaml_path.write_text("data:\n  task: SB\n")

        with patch('sys.argv', ['train.py', '--config', str(yaml_path), '--init-from', 'parent.pt']):
            config = get_config_from_args()
        assert config.training.init_from == 'parent.pt'
        assert config.training.resume_from is None

        # Without --config the checkpoint's config would be used: refused.
        with patch('sys.argv', ['train.py', '--init-from', 'parent.pt']):
            with pytest.raises(SystemExit):
                get_config_from_args()

    def test_resume_clears_init_from_of_yaml(self, tmp_path):
        """Resuming a fine-tune whose YAML names init_from must not trip the
        init_from/resume_from exclusivity check."""
        yaml_path = tmp_path / "c.yaml"
        yaml_path.write_text("data:\n  task: SB\ntraining:\n  init_from: parent.pt\n")

        with patch('sys.argv', ['train.py', '--config', str(yaml_path), '--resume', 'run.pt']):
            config = get_config_from_args()
        assert config.training.resume_from == 'run.pt'
        assert config.training.init_from is None


class TestConfigValidation:
    """Test configuration validation."""

    def test_invalid_task_raises_error(self):
        """Test that invalid task value raises validation error."""
        with pytest.raises(ValueError, match="Invalid task"):
            Config(
                data=DataConfig(task='INVALID'),
                model=ModelConfig(),
                training=TrainingConfig()
            )

    def test_valid_tasks_accepted(self):
        """Test that all valid task values are accepted."""
        for task in ['ES', 'EB', 'SB']:
            config = Config(
                data=DataConfig(task=task),
                model=ModelConfig(),
                training=TrainingConfig()
            )
            assert config.data.task == task

    def test_model_c_validation_for_task(self):
        """Test that model C value is automatically adjusted based on task."""
        from config import ConvTasNetParams
        # ES and EB tasks should have C=1
        config_es = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(convtasnet=ConvTasNetParams(C=1)),
            training=TrainingConfig()
        )
        assert config_es.model.convtasnet.C == 1

        # SB task should have C=2
        config_sb = Config(
            data=DataConfig(task='SB'),
            model=ModelConfig(convtasnet=ConvTasNetParams(C=2)),
            training=TrainingConfig()
        )
        assert config_sb.model.convtasnet.C == 2

    def test_model_c_auto_correction(self):
        """Test that Config automatically corrects model.C based on task."""
        from config import ConvTasNetParams
        # SB task with C=1 should be auto-corrected to C=2
        config_sb = Config(
            data=DataConfig(task='SB'),
            model=ModelConfig(convtasnet=ConvTasNetParams(C=1)),
            training=TrainingConfig()
        )
        assert config_sb.model.convtasnet.C == 2  # Auto-corrected

        # ES task with C=2 should be auto-corrected to C=1
        config_es = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(convtasnet=ConvTasNetParams(C=2)),
            training=TrainingConfig()
        )
        assert config_es.model.convtasnet.C == 1  # Auto-corrected

    def test_c_forcing_prints_when_it_changes_value(self, capsys):
        """C5: Config.__post_init__ must announce a silent C/n_srcs override."""
        from config import ConvTasNetParams
        Config(
            data=DataConfig(task='SB'),
            model=ModelConfig(convtasnet=ConvTasNetParams(C=1)),
            training=TrainingConfig()
        )
        captured = capsys.readouterr()
        assert "task=SB forces convtasnet.C 1->2" in captured.out

    def test_c_forcing_silent_when_value_already_matches(self, capsys):
        """No announcement when the YAML/default value already matches the task."""
        from config import ConvTasNetParams
        Config(
            data=DataConfig(task='SB'),
            model=ModelConfig(convtasnet=ConvTasNetParams(C=2)),
            training=TrainingConfig()
        )
        captured = capsys.readouterr()
        assert "forces convtasnet" not in captured.out

    def test_c_forcing_for_tf_mossformer(self, capsys):
        """TF-MossFormer's output-count field is C, and the task overrides it."""
        from config import TFMossFormerParams
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(model_type='tf_mossformer',
                              tf_mossformer=TFMossFormerParams(C=2)),
            training=TrainingConfig()
        )
        assert config.model.tf_mossformer.C == 1
        captured = capsys.readouterr()
        assert "task=ES forces tf_mossformer.C 2->1" in captured.out


class TestLoadConfigForRun:
    """Test load_config_for_run with sweep config overrides."""

    @pytest.fixture
    def base_yaml(self, tmp_path):
        """Create a base YAML config file for testing."""
        yaml_content = """
data:
  batch_size: 4
  task: ES

model:
  model_type: convtasnet
  convtasnet:
    N: 256
    B: 256
    H: 512
  dprnn:
    N: 64
    hidden_size: 128

training:
  lr: 0.001
  weight_decay: 0.0001
  grad_clip_norm: 5.0
  lr_factor: 0.95
  lr_patience: 2
  num_epochs: 10
  seed: 42
  use_amp: true
"""
        yaml_path = tmp_path / "base.yaml"
        yaml_path.write_text(yaml_content)
        return str(yaml_path)

    def _make_sweep_config(self, base_yaml, **overrides):
        """Create a mock matching wandb.config behavior (supports 'in', attr
        access, and 'keys()' — the last one only matters for the unconsumed-key
        warning check, which real wandb.config also supports)."""
        class MockSweepConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
            def __contains__(self, key):
                return key in self.__dict__
            def get(self, key, default=None):
                return self.__dict__.get(key, default)
            def keys(self):
                return self.__dict__.keys()
        return MockSweepConfig(config=base_yaml, **overrides)

    def test_training_hp_overrides(self, base_yaml):
        """Test that training hyperparameters are correctly overridden."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(
            base_yaml,
            lr=0.0005,
            weight_decay=1e-5,
            grad_clip_norm=10.0,
            lr_factor=0.5,
            lr_patience=5,
        )
        config = load_config_for_run(sweep)

        assert config.training.lr == 0.0005
        assert config.training.weight_decay == 1e-5
        assert config.training.grad_clip_norm == 10.0
        assert config.training.lr_factor == 0.5
        assert config.training.lr_patience == 5

    def test_data_overrides(self, base_yaml):
        """Test that data config overrides work."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, task="SB", batch_size=8)
        config = load_config_for_run(sweep)

        assert config.data.task == "SB"
        assert config.data.batch_size == 8

    def test_model_type_override(self, base_yaml):
        """Test that model_type override works."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, model_type="dprnn")
        config = load_config_for_run(sweep)

        assert config.model.model_type == "dprnn"

    def test_epochs_alias(self, base_yaml):
        """Test that 'epochs' works as alias for 'num_epochs'."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, epochs=50)
        config = load_config_for_run(sweep)

        assert config.training.num_epochs == 50

    def test_num_epochs_override(self, base_yaml):
        """Test that 'num_epochs' direct override works."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, num_epochs=30)
        config = load_config_for_run(sweep)

        assert config.training.num_epochs == 30

    def test_convtasnet_architecture_overrides(self, base_yaml):
        """Test special-case ConvTasNet model_B and model_H overrides."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, model_B=128, model_H=256)
        config = load_config_for_run(sweep)

        assert config.model.convtasnet.B == 128
        assert config.model.convtasnet.H == 256

    def test_partial_override_preserves_defaults(self, base_yaml):
        """Test that unspecified keys remain at YAML defaults."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, lr=0.01)
        config = load_config_for_run(sweep)

        assert config.training.lr == 0.01
        # These should stay at YAML values, not dataclass defaults
        assert config.training.weight_decay == 0.0001
        assert config.training.grad_clip_norm == 5.0
        assert config.training.lr_factor == 0.95
        assert config.data.batch_size == 4

    def test_seed_and_amp_overrides(self, base_yaml):
        """Test hardware/reproducibility overrides."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, seed=123, use_amp=False)
        config = load_config_for_run(sweep)

        assert config.training.seed == 123
        assert config.training.use_amp is False

    def test_early_stopping_override(self, base_yaml):
        """Test early stopping patience override."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, early_stopping_patience=10)
        config = load_config_for_run(sweep)

        assert config.training.early_stopping_patience == 10

    def test_model_type_without_a_yaml_block_gets_default_params(self, base_yaml):
        """A sweep's model_type whose block the base YAML lacks gets that
        model's defaults, and the nested overrides reach it."""
        from config import load_config_for_run, SepFormerParams
        sweep = self._make_sweep_config(base_yaml, model_type="sepformer", chunk_size=100)
        config = load_config_for_run(sweep)
        assert isinstance(config.model.sepformer, SepFormerParams)
        assert config.model.sepformer.chunk_size == 100
        assert config.model.sepformer.C == 1  # task ES

    def test_sweep_without_a_base_config_is_an_error(self, base_yaml):
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, lr=0.01)
        del sweep.__dict__["config"]
        with pytest.raises(ValueError, match="'config'"):
            load_config_for_run(sweep)

    def test_convtasnet_keys_on_another_model_are_an_error(self, base_yaml):
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, model_type="dprnn", model_B=128)
        with pytest.raises(ValueError, match="model_B"):
            load_config_for_run(sweep)

    def test_activity_pattern_and_monitoring_keys_are_applied(self, base_yaml, recwarn):
        from config import load_config_for_run
        overrides = dict(
            task="SB", loss="sa_tsdr", sa_tsdr_threshold_db=25.0, sa_tsdr_equal_weight=True,
            activity_patterns={"both_full": 0.5, "single": 0.5}, level_imbalance_db=6.0,
            activity_patterns_start_epoch=3, per_variant_validation=True, monitor_variants=["C"],
            save_every_epoch=True, init_from="parent.pt", device="cpu", torch_compile=False,
        )
        config = load_config_for_run(self._make_sweep_config(base_yaml, **overrides))
        sections = {"activity_patterns": config.data, "level_imbalance_db": config.data, "task": config.data}
        for key, value in overrides.items():
            assert getattr(sections.get(key, config.training), key) == value, key
        assert not any("load_config_for_run" in str(w.message) for w in recwarn.list)

    def test_unrecognized_sweep_key_warns(self, base_yaml):
        """An unmapped sweep key (e.g. an architecture knob without
        an override mapping) must warn instead of silently vanishing."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, lstm_hidden_units=128)

        with pytest.warns(UserWarning, match="lstm_hidden_units"):
            load_config_for_run(sweep)

    def test_recognized_sweep_keys_do_not_warn(self, base_yaml, recwarn):
        """Known override keys (including special-cased ones) must not warn."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(
            base_yaml, lr=0.01, model_B=128, chunk_size=100, epochs=5,
        )
        load_config_for_run(sweep)

        assert not any("load_config_for_run" in str(w.message) for w in recwarn.list)

    def test_wandb_internal_key_does_not_warn(self, base_yaml, recwarn):
        """Keys wandb itself injects (e.g. '_wandb') must not be flagged."""
        from config import load_config_for_run
        sweep = self._make_sweep_config(base_yaml, _wandb={"runtime": 0})
        load_config_for_run(sweep)

        assert not any("load_config_for_run" in str(w.message) for w in recwarn.list)


class TestConfigSummary:
    """Test config.summary() output contains expected data."""

    def test_convtasnet_summary(self):
        """Test summary includes ConvTasNet-specific params."""
        from config import ConvTasNetParams
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(
                model_type='convtasnet',
                convtasnet=ConvTasNetParams(N=512, B=128, H=256, P=3, X=8, R=4, C=1)
            ),
            training=TrainingConfig()
        )
        s = config.summary()

        assert "Architecture: convtasnet" in s
        assert "Encoder: N=512" in s
        assert "MaskNet: B=128, H=256, P=3, X=8, R=4" in s
        assert "Output: C=1, norm=gLN, mask=relu" in s

    def test_dprnn_summary(self):
        """Test summary includes DPRNN-specific params."""
        from config import DPRNNParams
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(model_type='dprnn', dprnn=DPRNNParams(N=64, hidden_size=128)),
            training=TrainingConfig()
        )
        s = config.summary()

        assert "Architecture: dprnn" in s
        assert "RNN: LSTM, hidden=128, layers=6" in s
        assert "Chunking: chunk_size=100, bidirectional=True" in s
        assert "Output: C=1, norm=ln" in s

    def test_sepformer_summary(self):
        """Test summary includes SepFormer-specific params."""
        from config import SepFormerParams
        config = Config(
            data=DataConfig(task='SB'),
            model=ModelConfig(model_type='sepformer', sepformer=SepFormerParams()),
            training=TrainingConfig()
        )
        s = config.summary()

        assert "Architecture: sepformer" in s
        assert "Transformer: blocks=2, layers=8, d_model=256" in s
        assert "Attention: heads=8, d_ffn=1024" in s
        assert "Chunking: chunk=250, hop=125" in s

    def test_tf_mossformer_summary(self):
        """Test summary includes TF-MossFormer-specific params."""
        from config import TFMossFormerParams
        config = Config(
            data=DataConfig(task='SB'),
            model=ModelConfig(model_type='tf_mossformer', tf_mossformer=TFMossFormerParams()),
            training=TrainingConfig(use_amp=True)
        )
        s = config.summary()

        assert "Architecture: tf_mossformer" in s
        assert "STFT: n_fft=128, hop_length=64, window=hann" in s
        assert "Backbone: TF-Locoformer blocks=4, D=96, ffn_hidden=256" in s
        assert "windows w_T=31/w_F=7" in s
        assert "Output: C=2" in s
        # The AMP line mirrors Trainer._setup_amp; if the two drift the summary
        # silently lies about how the run is trained.
        assert "AMP: True (bf16, no GradScaler)" in s

    def test_optimizer_and_warmup_in_summary(self):
        """The optimizer and warm-up knobs surface in the summary."""
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(),
            training=TrainingConfig(optimizer='adamw', warmup_steps=4000),
        )
        s = config.summary()
        assert "Optimizer: adamw (linear warmup over 4000 steps)" in s

        default = Config(
            data=DataConfig(task='ES'), model=ModelConfig(), training=TrainingConfig()
        ).summary()
        assert "Optimizer: adam" in default
        assert "warmup" not in default

    def test_runtime_info_in_summary(self):
        """Test that runtime_info values appear in summary when provided."""
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(),
            training=TrainingConfig()
        )
        runtime = {
            'train_samples': 8000,
            'val_samples': 2000,
            'model_params_millions': 1.16,
        }
        s = config.summary(runtime_info=runtime)

        assert "Train samples: 8000" in s
        assert "Val samples: 2000" in s
        assert "Parameters: 1.16M" in s

    def test_runtime_info_absent_when_not_provided(self):
        """Test that runtime fields are absent when runtime_info is None."""
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(),
            training=TrainingConfig()
        )
        s = config.summary()

        assert "Train samples" not in s
        assert "Val samples" not in s
        # "Parameters:" for model param count should not appear (the label)
        # But "Parameters" might match other text, so check specifically
        assert "Parameters:" not in s

    def test_formatted_floats(self):
        """Test that LR and weight_decay are in scientific notation."""
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(),
            training=TrainingConfig(lr=0.0004608327, weight_decay=2.7014e-06)
        )
        s = config.summary()

        assert "LR: 4.61e-04" in s
        assert "Weight decay: 2.70e-06" in s

    def test_conditional_sections(self):
        """Test conditional sections appear only when set."""
        config = Config(
            data=DataConfig(task='ES', batch_size=4),
            model=ModelConfig(),
            training=TrainingConfig(
                early_stopping_patience=10,
                resume_from="/path/to/checkpoint.pt",
                curriculum_learning=[{"epoch": 1, "variants": ["C"]}],
                grad_accumulation_steps=4,
            )
        )
        s = config.summary()

        assert "Early stopping: patience=10" in s
        assert "Resume from: /path/to/checkpoint.pt" in s
        assert "Curriculum stages: 1" in s
        assert "Grad accumulation: 4 steps (effective batch=16)" in s

    def test_conditional_sections_absent_by_default(self):
        """Test conditional sections are absent when not configured."""
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(),
            training=TrainingConfig()
        )
        s = config.summary()

        assert "Early stopping" not in s
        assert "Resume from" not in s
        assert "Curriculum" not in s
        assert "Grad accumulation" not in s
        assert "Logging (W&B)" in s  # enabled by default in TrainingConfig
        assert "Project: polsess-separation" in s

    def test_wandb_summary(self):
        """Test W&B info appears in summary."""
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(),
            training=TrainingConfig(
                use_wandb=True,
                wandb_project="my-project",
                wandb_run_name="test-run"
            )
        )
        s = config.summary()

        assert "Logging (W&B):" in s
        assert "Project: my-project" in s
        assert "Run name: test-run" in s

    def test_wandb_disabled_summary(self):
        """Test W&B info absent when disabled."""
        config = Config(
            data=DataConfig(task='ES'),
            model=ModelConfig(),
            training=TrainingConfig(use_wandb=False)
        )
        s = config.summary()

        assert "Logging (W&B)" not in s


class TestActivityPatternConfig:
    """data.activity_patterns / level_imbalance_db and training.loss validation."""

    PATTERN_YAML = """
data:
  task: SB
  activity_patterns:
    both_full: 0.4
    turn: 0.3
    lone_core: 0.1
    single: 0.1
    none: 0.1
  level_imbalance_db: 10.0

model:
  model_type: convtasnet

training:
  loss: sa_tsdr
  sa_tsdr_threshold_db: 25.0
  activity_patterns_start_epoch: 3
"""

    @staticmethod
    def _dict(data=None, training=None):
        from config import load_config_from_dict
        return load_config_from_dict({"data": {"task": "SB", **(data or {})}, "training": training or {}})

    def test_yaml_with_patterns_and_sa_tsdr_loads(self, tmp_path):
        yaml_path = tmp_path / "patterns.yaml"
        yaml_path.write_text(self.PATTERN_YAML)
        config = load_config_from_yaml(str(yaml_path))
        assert config.data.activity_patterns == {
            "both_full": 0.4, "turn": 0.3, "lone_core": 0.1, "single": 0.1, "none": 0.1,
        }
        assert config.data.level_imbalance_db == 10.0
        assert config.training.loss == "sa_tsdr"
        assert config.training.sa_tsdr_threshold_db == 25.0
        assert config.training.activity_patterns_start_epoch == 3

    def test_defaults_are_off(self):
        config = Config()
        assert config.data.activity_patterns is None
        assert config.data.level_imbalance_db == 0.0
        assert config.training.loss == "pit_sisdr"
        assert config.training.activity_patterns_start_epoch == 1
        # sa_tsdr alone (no patterns) is a valid choice.
        assert self._dict(training={"loss": "sa_tsdr"}).training.loss == "sa_tsdr"

    def test_patterns_without_sa_tsdr_raise(self):
        with pytest.raises(ValueError, match="sa_tsdr"):
            self._dict(data={"activity_patterns": {"both_full": 1.0}})

    def test_patterns_need_sb_task(self):
        with pytest.raises(ValueError, match="task='SB'"):
            self._dict(data={"task": "ES", "activity_patterns": {"both_full": 1.0}}, training={"loss": "sa_tsdr"})

    def test_unknown_loss_raises(self):
        with pytest.raises(ValueError, match="training.loss"):
            self._dict(training={"loss": "mse"})

    def test_level_imbalance_without_patterns_raises(self):
        with pytest.raises(ValueError, match="level_imbalance_db"):
            self._dict(data={"level_imbalance_db": 6.0}, training={"loss": "sa_tsdr"})

    def test_negative_level_imbalance_raises(self):
        with pytest.raises(ValueError, match="level_imbalance_db"):
            self._dict(data={"activity_patterns": {"both_full": 1.0}, "level_imbalance_db": -1.0},
                       training={"loss": "sa_tsdr"})

    def test_start_epoch_zero_raises(self):
        with pytest.raises(ValueError, match="activity_patterns_start_epoch"):
            self._dict(training={"activity_patterns_start_epoch": 0})


# training.monitor_variants: validated in Config.__post_init__.
@pytest.mark.parametrize("training, ok", [
    ({"per_variant_validation": True, "monitor_variants": ["C"]}, True),
    ({"per_variant_validation": True, "validation_variants": ["C", "S"], "monitor_variants": ["C"]}, True),
    ({"per_variant_validation": False, "monitor_variants": ["C"]}, False),
    ({"per_variant_validation": True, "monitor_variants": ["X"]}, False),
    ({"per_variant_validation": True, "validation_variants": ["S"], "monitor_variants": ["C"]}, False),
    ({"per_variant_validation": True, "monitor_variants": []}, False),
])
def test_monitor_variants_validation(training, ok):
    from config import load_config_from_dict

    if ok:
        cfg = load_config_from_dict({"training": training})
        assert cfg.training.monitor_variants == training["monitor_variants"]
    else:
        with pytest.raises(ValueError, match="monitor_variants"):
            load_config_from_dict({"training": training})


def test_cli_model_type_without_a_yaml_block(tmp_path):
    """--model-type X with a YAML that has no X block: X's default params
    (it used to crash with AttributeError: 'NoneType' object has no attribute 'C')."""
    from config import DPRNNParams, create_config_parser, get_config_from_args

    yaml_path = tmp_path / "base.yaml"
    yaml_path.write_text("data:\n  task: SB\nmodel:\n  model_type: convtasnet\n")
    args = create_config_parser().parse_args(
        ["--config", str(yaml_path), "--model-type", "dprnn", "--data-root", str(tmp_path)]
    )
    config = get_config_from_args(args)
    assert isinstance(config.model.dprnn, DPRNNParams)
    assert config.model.dprnn.C == 2


def _checkpoint_with_data_root(tmp_path, data_root):
    import torch
    from config import Config, save_config_to_yaml

    config = Config()
    config.data.polsess.data_root = data_root
    save_config_to_yaml(config, tmp_path / "c.yaml")
    config_dict = __import__("yaml").safe_load((tmp_path / "c.yaml").read_text())
    path = tmp_path / "run.pt"
    torch.save({"config": config_dict}, path)
    return path


def test_resume_elsewhere_falls_back_to_the_env_data_root(tmp_path, monkeypatch, capsys):
    """--resume without --config on another machine: the checkpoint's data_root
    does not exist here, so POLSESS_DATA_ROOT is used (it used to be ignored
    while the error message recommended it)."""
    from config import create_config_parser, get_config_from_args

    ckpt = _checkpoint_with_data_root(tmp_path, "/nonexistent/other_machine/PolSESS")
    monkeypatch.setenv("POLSESS_DATA_ROOT", str(tmp_path))
    config = get_config_from_args(create_config_parser().parse_args(["--resume", str(ckpt)]))
    assert config.data.polsess.data_root == str(tmp_path)
    assert "POLSESS_DATA_ROOT" in capsys.readouterr().out


def test_resume_keeps_an_existing_checkpoint_data_root(tmp_path, monkeypatch):
    from config import create_config_parser, get_config_from_args

    recorded = tmp_path / "recorded"
    recorded.mkdir()
    ckpt = _checkpoint_with_data_root(tmp_path, str(recorded))
    monkeypatch.setenv("POLSESS_DATA_ROOT", str(tmp_path))
    config = get_config_from_args(create_config_parser().parse_args(["--resume", str(ckpt)]))
    assert config.data.polsess.data_root == str(recorded)


def test_missing_data_root_message_names_data_root_flag(tmp_path, monkeypatch):
    from config import create_config_parser, get_config_from_args

    ckpt = _checkpoint_with_data_root(tmp_path, "/nonexistent/other_machine/PolSESS")
    monkeypatch.delenv("POLSESS_DATA_ROOT", raising=False)
    with pytest.raises(FileNotFoundError, match="--data-root") as exc:
        get_config_from_args(create_config_parser().parse_args(["--resume", str(ckpt)]))
    assert "resumed checkpoint" in str(exc.value)
