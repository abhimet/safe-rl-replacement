"""Regression checks for the classroom demonstration and its archived results."""
from navigation_study import demo


def test_classroom_demo_renders():
    page = demo.demo_html()
    for label in ("Shield OFF (Baselines)", "Shield ON", "Margin Feedback",
                  "Results", "New unseen map"):
        assert label in page
    for placeholder in ("__TITLE__", "__STYLE__", "__COMPARE__", "__DEFAULT_PRESET__"):
        assert placeholder not in page
    assert "const defaultPreset=\"baselines\";" in page


def test_results_match_archived_studies():
    core, core_info = demo.core_results()
    navigation, navigation_info = demo.navigation_results()
    assert len(core) == 11 and len(navigation) == 9
    assert "100,000 training steps/run" in core_info
    assert "63,910 total evaluation episodes" in core_info
    assert "14,265 episodes/method" in navigation_info
    c = {r["name"]: r for r in core}
    n = {r["name"]: r for r in navigation}
    assert round(c["Highest-Q"]["collision_rate"], 2) == 74.97
    assert round(c["Highest-Q + Margin"]["collision_rate"], 2) == 3.45
    assert round(n["Adaptive Replacement + Margin"]["success"], 2) == 83.56
    assert round(n["Random Safe + Margin"]["success"], 2) == 85.16
    page = demo.results_html()
    assert "Experiment 1: Safety Learning" in page
    assert "Experiment 2: Navigation" in page
    assert "ADVICE (adaptation)" not in page
