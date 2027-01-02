"""The CLI takes whole flag names only (public #63 follow-up): before,
argparse read `--yes` as --yes-live and `--no-c` as --no-confirm, so a short
typed command could turn a new agent's checks off."""

import pytest

from freefall.cli import build_parser


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--text", "x", "--li"],
        ["run", "--text", "x", "--live", "--yes"],
        ["run", "--text", "x", "--no-c"],
        ["run", "--te", "x"],
        ["notes", "add", "Mail", "x", "--j"],
    ],
)
def test_a_flag_prefix_is_an_error(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(argv)
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_whole_flags_still_parse():
    args = build_parser().parse_args(["run", "--text", "x", "--live", "--yes-live", "--no-confirm"])
    assert args.live and args.yes_live and args.text == "x"


def test_planner_profile_cli_and_default():
    from freefall.config import Config

    assert Config().planner_profile == "high"
    parser = build_parser()
    for command in ("serve", "run"):
        assert parser.parse_args([command, "--planner-profile", "Fast"]).planner_profile == "fast"
        assert parser.parse_args([command, "--planner-profile", "high"]).planner_profile == "high"


def test_ebi_app_launch_keeps_local_planner_and_authenticated_speech(monkeypatch, tmp_path):
    from freefall.cli import _config_from_args, serve_notes
    from freefall.audio.stt import make_stt
    from freefall.providers import get_provider

    model = "openai-compatible:muse-glimmer-1.5-30b"
    for key, value in {
        "FREEFALL_DECIDER": "local",
        "FREEFALL_STT": "open-webui:whisper-large-v3-turbo",
        "FREEFALL_STT_LANGUAGE": "auto",
        "FREEFALL_OPEN_WEBUI_BASE_URL": "https://voice.invalid",
        "FREEFALL_OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:10002/v1",
        "OPEN_WEBUI_API_KEY": "test-voice",
        "OPENAI_COMPATIBLE_API_KEY": "test-planner",
        "FREEFALL_COORDINATE_SPACE": "norm1000",
        "FREEFALL_LOCAL_VOICE_ENABLED": "1",
        "FREEFALL_LOCAL_VOICE_NORMALIZE": "0",
        "FREEFALL_AX_FAST_PATH": "1",
        "FREEFALL_PLANNER_PROFILE": "high",
    }.items():
        monkeypatch.setenv(key, value)
    config = tmp_path / "empty.toml"
    config.touch()
    args = build_parser().parse_args(["serve", "--app-provider", model, "--config", str(config)])
    cfg = _config_from_args(args)
    serve_notes(cfg)
    assert cfg.provider == model and cfg.decider == "local" and not cfg.escalate_model
    assert cfg.ax_fast_path and cfg.coordinate_space == "norm1000" and cfg.planner_profile == "high"
    assert cfg.local_voice_enabled and not cfg.local_voice_normalize
    planner = get_provider(cfg.provider, cfg)
    assert planner.supports_anticipation and planner.headers()["authorization"] == "Bearer test-planner"
    speech = make_stt(cfg.stt, cfg)
    assert speech.url == "wss://voice.invalid/api/v1/audio/realtime/transcribe" and speech.key == "test-voice"
    assert speech.language == "auto"
