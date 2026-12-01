"""Config.feature_timeframes — base + context timeframes for feature pipeline."""

import yaml

from storage.config import Config


def _config(tmp_path, trading: dict) -> Config:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({"trading": trading}), encoding="utf-8")
    return Config(config_path=str(cfg_path), env_path=str(tmp_path / "missing.env"))


def test_context_timeframes_are_appended(tmp_path):
    cfg = _config(tmp_path, {
        "timeframes": ["5m", "15m"],
        "context_timeframes": ["1h", "4h"],
    })
    assert cfg.feature_timeframes() == ["5m", "15m", "1h", "4h"]


def test_duplicates_are_removed(tmp_path):
    cfg = _config(tmp_path, {
        "timeframes": ["5m", "15m"],
        "context_timeframes": ["15m", "1h", "1h"],
    })
    assert cfg.feature_timeframes() == ["5m", "15m", "1h"]


def test_without_context(tmp_path):
    cfg = _config(tmp_path, {"timeframes": ["5m", "15m"]})
    assert cfg.feature_timeframes() == ["5m", "15m"]


def test_real_config_has_context():
    from storage.config import get_config
    cfg = get_config()
    tfs = cfg.feature_timeframes()
    assert cfg.trading.get("timeframes", [])[0] in tfs
    for tf in cfg.trading.get("context_timeframes", []):
        assert tf in tfs
