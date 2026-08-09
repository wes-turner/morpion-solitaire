"""Tests for nrpa.display."""

from nrpa.display import levels_list_to_display


class TestLevelsListToDisplay:

    def test_two_level_defaults(self):
        levels = [
            {"n": 300, "p": 1, "adapt": "best",
             "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
            {"n": 100, "p": 1, "adapt": "best",
             "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
        ]
        assert levels_list_to_display(levels) == (
            "300×1b 100×1b | [1.00,1.00] [1.00,1.00]"
        )

    def test_two_level_advantage(self):
        levels = [
            {"n": 30, "p": 10, "adapt": "advantage",
             "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
            {"n": 300, "p": 1, "adapt": "best",
             "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
        ]
        assert levels_list_to_display(levels) == (
            "30×10a 300×1b | [1.00,1.00] [1.00,1.00]"
        )

    def test_five_level_with_varied_params(self):
        levels = [
            {"n": 45, "p": 6, "adapt": "advantage",
             "alpha": 1.34, "gamma": 1.0},
            {"n": 49, "p": 1, "adapt": "best",
             "alpha": 1.02, "gamma": 1.0},
            {"n": 1, "p": 1, "adapt": "best",
             "alpha": 1.29, "gamma": 1.0},
            {"n": 1, "p": 1, "adapt": "best",
             "alpha": 0.47, "gamma": 1.0},
            {"n": 1000, "p": 1000, "adapt": "best",
             "alpha": 4.65, "gamma": 0.0},
        ]
        result = levels_list_to_display(levels)
        assert result == (
            "45×6a 49×1b 1×1b 1×1b 1000×1000b"
            " | [1.34,1.00] [1.02,1.00] [1.29,1.00] [0.47,1.00] [4.65,0.00]"
        )

    def test_alpha_gamma_truncated_to_2_decimals(self):
        levels = [
            {"n": 10, "p": 5, "adapt": "best",
             "alpha": 1.23456, "gamma": 0.78901},
        ]
        result = levels_list_to_display(levels)
        assert result == "10×5b | [1.23,0.79]"

    def test_softmax_shows_as_s(self):
        """Softmax is still supported in the display (for historical data)."""
        levels = [
            {"n": 30, "p": 10, "adapt": "softmax",
             "alpha": 1.0, "gamma": 1.0},
        ]
        result = levels_list_to_display(levels)
        assert result == "30×10s | [1.00,1.00]"
