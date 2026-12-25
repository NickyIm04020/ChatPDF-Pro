"""Compatibility entry point; run the regression suite with python -m pytest."""

from app.main import create_app


def test_app_constructs_without_provider_credentials():
    assert create_app().title == "ChatPDF Pro"
