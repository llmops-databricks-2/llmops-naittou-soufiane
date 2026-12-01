"""Your first test: project_config.yml loads with the course's ProjectConfig for dev.

`ci.yml` runs every test under tests/ on each pull request and each push to main; add yours here.
"""

from pathlib import Path

from docs_curator.config import ProjectConfig

PROJECT_CONFIG = Path(__file__).resolve().parents[1] / "project_config.yml"


def test_project_config_loads_for_dev() -> None:
    """Load the provisioned settings without requiring optional lecture resources."""
    cfg = ProjectConfig.from_yaml(str(PROJECT_CONFIG), "dev")

    assert cfg.full_volume_path == "llmops_dev.naittou_soufiane.docs_files"
    assert cfg.warehouse_id == "e4a4b5da25b0a0da"


def test_monitoring_settings_per_environment() -> None:
    """Every environment names its App; dev judges every trace, acc and prd a sample; prices are shared."""
    for env, rate in (("dev", 1.0), ("acc", 0.1), ("prd", 0.1)):
        cfg = ProjectConfig.from_yaml(str(PROJECT_CONFIG), env)
        assert cfg.app_name == f"docs-curator-naittou-{env}"
        assert cfg.judge_sample_rate == rate
        assert cfg.token_prices is not None


def test_token_cost() -> None:
    """A million prompt tokens and a million completion tokens cost the two prices."""
    from docs_curator.config import TokenPrices

    prices = TokenPrices(input_usd_per_million=0.15, output_usd_per_million=0.6)
    assert prices.cost(1_000_000, 1_000_000) == 0.75
    assert prices.cost(2000, 500) == (2000 * 0.15 + 500 * 0.6) / 1e6
