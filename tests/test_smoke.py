"""Smoke tests for IntertextMigra."""
import numpy as np
import pytest

def test_version():
    import intertextmigra
    assert intertextmigra.__version__ == "1.0.0"

def test_config_defaults():
    from intertextmigra.config import Config
    cfg = Config()
    assert cfg.seed == 42
    assert cfg.hybrid_cv_folds == 5

def test_correlate():
    from intertextmigra.utils import correlate
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([1.1, 2.2, 2.9, 4.1, 5.0])
    r = correlate(x, y)
    assert r["pearson_r"] > 0.99

def test_significance_stars():
    from intertextmigra.utils import significance_stars
    assert significance_stars(0.0001) == "***"
    assert significance_stars(0.005) == "**"
    assert significance_stars(0.1) == "ns"
