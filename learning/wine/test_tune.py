import unittest
import numpy as np
import optuna
from sklearn.datasets import load_wine
from tune import partition, select


class TestStudy(unittest.TestCase):
    def test_partition(self):
        _, y = load_wine(return_X_y=True)
        dev, test = partition(y)
        self.assertEqual((len(dev), len(test)), (142, 36))
        np.testing.assert_array_equal(np.sort(np.r_[dev, test]), np.arange(len(y)))

    def test_search_is_reproducible(self):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        X, y = load_wine(return_X_y=True)
        dev, _ = partition(y)
        a, b = [select(X[dev], y[dev]) for _ in range(2)]
        self.assertEqual(len(a.trials), 10)
        self.assertEqual([t.params for t in a.trials], [t.params for t in b.trials])
        np.testing.assert_allclose([t.value for t in a.trials],
                                   [t.value for t in b.trials])
        self.assertEqual(a.best_value, max(t.value for t in a.trials))
