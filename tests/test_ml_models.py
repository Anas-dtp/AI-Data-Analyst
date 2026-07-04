import inspect
import unittest
from unittest.mock import patch

from utils import ml_models


class MLModelsTests(unittest.TestCase):
    def test_get_onehot_encoder_kwargs_uses_sparse_output_when_supported(self):
        sig = inspect.Signature(parameters=[inspect.Parameter("sparse_output", inspect.Parameter.POSITIONAL_OR_KEYWORD)])
        with patch("utils.ml_models.inspect.signature", return_value=sig):
            self.assertEqual(
                ml_models._get_onehot_encoder_kwargs(),
                {"handle_unknown": "ignore", "sparse_output": False},
            )

    def test_get_onehot_encoder_kwargs_uses_sparse_for_older_versions(self):
        sig = inspect.Signature(parameters=[inspect.Parameter("sparse", inspect.Parameter.POSITIONAL_OR_KEYWORD)])
        with patch("utils.ml_models.inspect.signature", return_value=sig):
            self.assertEqual(
                ml_models._get_onehot_encoder_kwargs(),
                {"handle_unknown": "ignore", "sparse": False},
            )


if __name__ == "__main__":
    unittest.main()
