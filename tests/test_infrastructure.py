"""Infrastructure validation tests to ensure testing setup works correctly."""

import pytest
import sys
from pathlib import Path


def test_python_version():
    """Test that Python version is compatible."""
    assert sys.version_info >= (3, 8), "Python 3.8 or higher required"


def test_project_structure():
    """Test that project directories exist."""
    project_root = Path(__file__).parent.parent
    
    expected_dirs = ['DA', 'FPT', 'Fine-Tuning', 'tests']
    for dir_name in expected_dirs:
        assert (project_root / dir_name).exists(), f"Directory {dir_name} should exist"


def test_test_directories_exist():
    """Test that test directories are properly created."""
    test_root = Path(__file__).parent
    
    assert test_root.exists(), "tests directory should exist"
    assert (test_root / 'unit').exists(), "tests/unit directory should exist"
    assert (test_root / 'integration').exists(), "tests/integration directory should exist"


def test_fixtures_available(temp_dir, sample_config, mock_tokenizer):
    """Test that shared fixtures from conftest.py are available."""
    assert temp_dir.exists(), "temp_dir fixture should work"
    assert isinstance(sample_config, dict), "sample_config fixture should return dict"
    assert mock_tokenizer is not None, "mock_tokenizer fixture should be available"


@pytest.mark.unit
def test_unit_marker():
    """Test that unit marker works."""
    assert True, "Unit test marker should work"


@pytest.mark.integration
def test_integration_marker():
    """Test that integration marker works."""
    assert True, "Integration test marker should work"


@pytest.mark.slow
def test_slow_marker():
    """Test that slow marker works."""
    assert True, "Slow test marker should work"


def test_imports_work():
    """Test that available dependencies can be imported."""
    try:
        import numpy as np
        assert True, "Numpy imported successfully"
    except ImportError as e:
        pytest.fail(f"Failed to import numpy: {e}")
    
    # Test optional imports (torch/transformers may not be available in test environment)
    torch_available = False
    try:
        import torch
        torch_available = True
    except ImportError:
        pass
    
    transformers_available = False
    try:
        import transformers
        transformers_available = True
    except ImportError:
        pass
    
    # At least numpy should be available for the infrastructure to work
    assert True, f"Dependencies status - numpy: available, torch: {torch_available}, transformers: {transformers_available}"


class TestInfrastructureClass:
    """Test class to verify pytest class discovery works."""
    
    def test_class_method(self):
        """Test that class-based tests work."""
        assert True, "Class-based test should work"