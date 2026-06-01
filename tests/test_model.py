"""
Test Suite for Stock Valuation & LSTM Price Prediction Pipeline.

Validates model architecture, metrics computation, and prediction quality.
Run with: pytest tests/test_model.py -v
"""

import numpy as np
import torch
import pytest

from lstm_short_term_forecast import (
    StockLSTM,
    create_sequences,
    compute_model_metrics,
    fetch_and_prepare_data,
    train_and_predict_lstm,
)


# Sequence Generation
class TestCreateSequences:
    """Validates the sliding-window sequence generator used for LSTM input."""

    def test_output_shapes(self):
        """Sequences and targets must have correct dimensions."""
        data = np.random.rand(100, 5)
        seq_len = 10
        X, y = create_sequences(data, seq_len)

        assert X.shape == (90, 10, 5), f"Expected (90, 10, 5), got {X.shape}"
        assert y.shape == (90,), f"Expected (90,), got {y.shape}"

    def test_target_is_close_column(self):
        """Target (y) should be the Close price (column index 3) at T+1."""
        data = np.arange(50).reshape(10, 5).astype(float)
        seq_len = 3
        X, y = create_sequences(data, seq_len)

        # For i=0, target should be data[3, 3] = row3 * 5 + 3 = 18
        assert y[0] == data[seq_len, 3]

    def test_empty_with_short_data(self):
        """If data length <= seq_length, no sequences should be produced."""
        data = np.random.rand(5, 3)
        X, y = create_sequences(data, seq_length=5)
        assert len(X) == 0
        assert len(y) == 0


# LSTM Architecture
class TestStockLSTM:
    """Validates the PyTorch LSTM model structure and forward pass."""

    def test_forward_pass_shape(self):
        """Model output must match (batch_size, output_dim)."""
        model = StockLSTM(input_dim=14, hidden_dim=32, num_layers=2, output_dim=1)
        dummy_input = torch.randn(8, 60, 14)  # batch=8, seq=60, features=14
        output = model(dummy_input)

        assert output.shape == (8, 1), f"Expected (8, 1), got {output.shape}"

    def test_single_sample(self):
        """Model should handle a single sample (batch_size=1)."""
        model = StockLSTM(input_dim=5, hidden_dim=16, num_layers=1, output_dim=1, dropout_prob=0.0)
        dummy_input = torch.randn(1, 10, 5)
        output = model(dummy_input)

        assert output.shape == (1, 1)
        assert not torch.isnan(output).any(), "Model output contains NaN"

    def test_gradient_flow(self):
        """Gradients must flow through the model during backprop."""
        model = StockLSTM(input_dim=5, hidden_dim=16, num_layers=2, output_dim=1)
        dummy_input = torch.randn(4, 10, 5)
        target = torch.randn(4, 1)

        output = model(dummy_input)
        loss = torch.nn.MSELoss()(output, target)
        loss.backward()

        # Check that LSTM weights received gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"


# Metrics Computation
class TestComputeModelMetrics:
    """Validates the compute_model_metrics function with known inputs."""

    def test_perfect_predictions(self):
        """Perfect predictions should yield MAE=0, RMSE=0, R²=1."""
        actuals = np.array([100.0, 102.0, 98.0, 105.0, 110.0])
        predictions = actuals.copy()

        metrics = compute_model_metrics(actuals, predictions)

        assert metrics['regression']['MAE'] == 0.0
        assert metrics['regression']['RMSE'] == 0.0
        assert metrics['regression']['R2'] == 1.0
        assert metrics['regression']['MAPE_pct'] == 0.0
        assert metrics['directional_classification']['Accuracy'] == 1.0
        assert metrics['directional_classification']['F1_Score'] == 1.0

    def test_known_error_values(self):
        """Verify MAE and RMSE against hand-calculated values."""
        actuals = np.array([100.0, 200.0, 300.0])
        predictions = np.array([110.0, 190.0, 310.0])

        metrics = compute_model_metrics(actuals, predictions)

        expected_mae = 10.0  # mean(|10|, |10|, |10|) = 10
        expected_rmse = 10.0  # sqrt(mean(100, 100, 100)) = 10

        assert abs(metrics['regression']['MAE'] - expected_mae) < 0.01
        assert abs(metrics['regression']['RMSE'] - expected_rmse) < 0.01

    def test_directional_accuracy_all_correct(self):
        """When predicted direction always matches, accuracy should be 1.0."""
        actuals = np.array([100.0, 105.0, 103.0, 108.0, 106.0])
        # Same directions: up, down, up, down
        predictions = np.array([99.0, 104.0, 102.0, 107.0, 105.0])

        metrics = compute_model_metrics(actuals, predictions)
        assert metrics['directional_classification']['Accuracy'] == 1.0

    def test_directional_accuracy_all_wrong(self):
        """When predicted direction always opposes actual, accuracy should be 0.0."""
        actuals = np.array([100.0, 105.0, 103.0, 108.0])
        # Opposite directions: down, up, down vs up, down, up
        predictions = np.array([100.0, 95.0, 97.0, 93.0])

        metrics = compute_model_metrics(actuals, predictions)
        assert metrics['directional_classification']['Accuracy'] == 0.0

    def test_metrics_keys_present(self):
        """All expected metric keys must exist in the output."""
        actuals = np.random.rand(50) * 100 + 50
        predictions = actuals + np.random.randn(50) * 5

        metrics = compute_model_metrics(actuals, predictions)

        assert 'regression' in metrics
        assert 'directional_classification' in metrics
        for key in ['MAE', 'RMSE', 'R2', 'MAPE_pct']:
            assert key in metrics['regression'], f"Missing regression key: {key}"
        for key in ['Accuracy', 'Precision', 'Recall', 'F1_Score']:
            assert key in metrics['directional_classification'], f"Missing classification key: {key}"

    def test_r2_negative_for_bad_model(self):
        """A terrible model can have R² < 0 (worse than predicting the mean)."""
        actuals = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
        predictions = np.array([500.0, 100.0, 400.0, 200.0, 300.0])

        metrics = compute_model_metrics(actuals, predictions)
        assert metrics['regression']['R2'] < 0


# Full Pipeline
class TestIntegrationPipeline:
    """
    End-to-end integration tests. These fetch real data and train a model.
    Marked as slow — skip with: pytest -m 'not slow'
    """

    @pytest.fixture(scope='class')
    def pipeline_results(self):
        """Run the full pipeline once and cache results for all tests in this class."""
        df, stock = fetch_and_prepare_data('AAPL', '2023-01-01', '2024-01-01')
        lstm_results = train_and_predict_lstm(df, sequence_length=30, epochs=10)
        metrics = compute_model_metrics(lstm_results['test_actuals'], lstm_results['test_predictions'])
        return {
            'df': df,
            'stock': stock,
            'lstm_results': lstm_results,
            'metrics': metrics,
        }

    @pytest.mark.slow
    def test_data_has_required_columns(self, pipeline_results):
        """Technical dataframe must contain all engineered feature columns."""
        df = pipeline_results['df']
        required = ['Close', 'SMA_20', 'SMA_50', 'RSI', 'BB_Upper', 'BB_Lower', 'MACD', 'MACD_Signal']
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    @pytest.mark.slow
    def test_no_nans_in_features(self, pipeline_results):
        """After preparation, no NaN values should remain in the dataframe."""
        df = pipeline_results['df']
        assert not df.isnull().any().any(), "NaN values found in prepared data"

    @pytest.mark.slow
    def test_predictions_are_positive(self, pipeline_results):
        """Stock prices can't be negative — all predictions must be > 0."""
        preds = pipeline_results['lstm_results']['test_predictions']
        assert (preds > 0).all(), "Found negative price predictions"

    @pytest.mark.slow
    def test_next_day_forecast_positive(self, pipeline_results):
        """The T+1 forecast must be a positive number."""
        forecast = pipeline_results['lstm_results']['next_day_price']
        assert forecast > 0, f"T+1 forecast is non-positive: {forecast}"

    @pytest.mark.slow
    def test_mae_within_reasonable_range(self, pipeline_results):
        """MAE should be less than 50% of the mean actual price (sanity check)."""
        metrics = pipeline_results['metrics']
        mean_price = np.mean(pipeline_results['lstm_results']['test_actuals'])
        assert metrics['regression']['MAE'] < mean_price * 0.5, \
            f"MAE {metrics['regression']['MAE']} exceeds 50% of mean price {mean_price}"

    @pytest.mark.slow
    def test_r2_above_minimum_threshold(self, pipeline_results):
        """R² should be above -1.0 at minimum (model is not completely broken)."""
        r2 = pipeline_results['metrics']['regression']['R2']
        assert r2 > -1.0, f"R² is catastrophically low: {r2}"

    @pytest.mark.slow
    def test_directional_accuracy_above_random(self, pipeline_results):
        """Directional accuracy should ideally beat random guessing (>40% as lenient threshold)."""
        acc = pipeline_results['metrics']['directional_classification']['Accuracy']
        assert acc > 0.40, f"Directional accuracy {acc:.2%} is below 40% threshold"

    @pytest.mark.slow
    def test_predictions_and_actuals_same_length(self, pipeline_results):
        """Predictions and actuals arrays must have matching lengths."""
        preds = pipeline_results['lstm_results']['test_predictions']
        actuals = pipeline_results['lstm_results']['test_actuals']
        assert len(preds) == len(actuals), \
            f"Length mismatch: predictions={len(preds)}, actuals={len(actuals)}"

    @pytest.mark.slow
    def test_f1_score_is_valid(self, pipeline_results):
        """F1 score must be between 0 and 1."""
        f1 = pipeline_results['metrics']['directional_classification']['F1_Score']
        assert 0.0 <= f1 <= 1.0, f"F1 score out of bounds: {f1}"

    @pytest.mark.slow
    def test_mape_is_finite(self, pipeline_results):
        """MAPE must be a finite positive number."""
        mape = pipeline_results['metrics']['regression']['MAPE_pct']
        assert np.isfinite(mape), f"MAPE is not finite: {mape}"
        assert mape >= 0, f"MAPE is negative: {mape}"
