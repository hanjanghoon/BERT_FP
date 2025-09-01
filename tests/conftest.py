"""Shared pytest fixtures for the project."""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock
import pytest

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_data_file(temp_dir):
    """Create a sample data file for testing."""
    data_file = temp_dir / "sample_data.txt"
    data_file.write_text("sample line 1\nsample line 2\nsample line 3\n")
    return data_file


@pytest.fixture
def mock_torch_device():
    """Mock torch device for testing."""
    with pytest.mock.patch('torch.cuda.is_available', return_value=False):
        with pytest.mock.patch('torch.device', return_value='cpu'):
            yield 'cpu'


@pytest.fixture
def mock_transformers_model():
    """Mock transformers model for testing."""
    mock_model = MagicMock()
    mock_model.config = MagicMock()
    mock_model.config.vocab_size = 30522
    mock_model.config.hidden_size = 768
    return mock_model


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing."""
    mock_tokenizer = MagicMock()
    mock_tokenizer.encode.return_value = [101, 2023, 2003, 1037, 3231, 102]
    mock_tokenizer.decode.return_value = "this is a test"
    mock_tokenizer.vocab_size = 30522
    return mock_tokenizer


@pytest.fixture
def sample_config():
    """Sample configuration dictionary for testing."""
    return {
        'batch_size': 32,
        'learning_rate': 2e-5,
        'num_epochs': 3,
        'max_seq_length': 128,
        'model_name': 'bert-base-uncased',
        'data_dir': '/tmp/test_data',
        'output_dir': '/tmp/test_output'
    }


@pytest.fixture
def mock_dataset():
    """Mock dataset for testing."""
    mock_data = MagicMock()
    mock_data.__len__.return_value = 100
    if TORCH_AVAILABLE:
        mock_data.__getitem__.return_value = {
            'input_ids': torch.tensor([101, 2023, 102]),
            'attention_mask': torch.tensor([1, 1, 1]),
            'labels': torch.tensor([1])
        }
    else:
        mock_data.__getitem__.return_value = {
            'input_ids': [101, 2023, 102],
            'attention_mask': [1, 1, 1],
            'labels': [1]
        }
    return mock_data


@pytest.fixture
def checkpoint_dir(temp_dir):
    """Create a temporary checkpoint directory."""
    checkpoint_path = temp_dir / "checkpoints"
    checkpoint_path.mkdir()
    return checkpoint_path


@pytest.fixture(autouse=True)
def cleanup_logs():
    """Clean up any log files created during tests."""
    yield
    # Clean up any test log files
    for log_file in Path('.').glob('test_*.log'):
        log_file.unlink(missing_ok=True)


@pytest.fixture
def mock_torch_save():
    """Mock torch.save to prevent actual file saving during tests."""
    if TORCH_AVAILABLE:
        with pytest.mock.patch('torch.save') as mock_save:
            yield mock_save
    else:
        yield MagicMock()


@pytest.fixture
def mock_torch_load():
    """Mock torch.load for testing model loading."""
    mock_state = {
        'model_state_dict': {},
        'optimizer_state_dict': {},
        'epoch': 1,
        'loss': 0.5
    }
    if TORCH_AVAILABLE:
        with pytest.mock.patch('torch.load', return_value=mock_state) as mock_load:
            yield mock_load
    else:
        yield MagicMock(return_value=mock_state)