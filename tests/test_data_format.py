import pytest
from fastapi.testclient import TestClient

from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.cli import main
from leveler.data_format import DATA_FORMAT_VERSION, DataFormatMismatch, check_data_format
from private_repo import current_format_repo


def test_the_code_expects_the_format_with_the_closing_of_glosses():
    assert DATA_FORMAT_VERSION == 20


def test_a_matching_version_passes(tmp_path):
    check_data_format(current_format_repo(tmp_path))


def test_a_missing_file_names_the_path_and_the_expected_version(tmp_path):
    with pytest.raises(DataFormatMismatch) as error:
        check_data_format(tmp_path)
    message = str(error.value)
    assert "missing" in message and str(tmp_path / "FORMAT_VERSION") in message
    assert f"version {DATA_FORMAT_VERSION}" in message


@pytest.mark.parametrize("content", ["", "one", "1 2", "1.5"])
def test_content_that_is_not_one_integer_is_shown(tmp_path, content):
    (tmp_path / "FORMAT_VERSION").write_text(content + "\n", encoding="utf-8")
    with pytest.raises(DataFormatMismatch) as error:
        check_data_format(tmp_path)
    assert "single integer" in str(error.value) and repr(content) in str(error.value)


def test_older_data_must_be_migrated(tmp_path):
    older = DATA_FORMAT_VERSION - 1
    with pytest.raises(DataFormatMismatch) as error:
        check_data_format(current_format_repo(tmp_path, older))
    message = str(error.value)
    assert f"version {older}" in message and f"expects {DATA_FORMAT_VERSION}" in message
    assert "older than the code" in message and "migrated" in message and "README" in message


def test_data_with_bare_answers_to_shared_spellings_is_refused(tmp_path):
    """Format 16 could hold them, and the learner model raises for one (`observed_word`)."""
    with pytest.raises(DataFormatMismatch, match="older than the code"):
        check_data_format(current_format_repo(tmp_path, 16))


def test_newer_data_needs_newer_code(tmp_path):
    newer = DATA_FORMAT_VERSION + 1
    with pytest.raises(DataFormatMismatch) as error:
        check_data_format(current_format_repo(tmp_path, newer))
    message = str(error.value)
    assert f"version {newer}" in message and f"expects {DATA_FORMAT_VERSION}" in message
    assert "this code is older than the data" in message and "update the code" in message


def test_the_app_is_not_built_on_mismatching_data(tmp_path, lexicon_path):
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=current_format_repo(tmp_path / "private", DATA_FORMAT_VERSION + 1),
        observations=tmp_path / "no-observations.jsonl",
        prepare_plans_on_startup=False,
    )
    with pytest.raises(DataFormatMismatch):
        TestClient(create_app(settings))


def test_commands_refuse_a_mismatching_private_repository(tmp_path):
    repo = current_format_repo(tmp_path, DATA_FORMAT_VERSION - 1)
    with pytest.raises(SystemExit, match="must be migrated"):
        main(["learner", "reading-summary", "--private-repo", str(repo)])
    with pytest.raises(SystemExit, match="must be migrated"):
        main(["app", "--private-repo", str(repo)])
    with pytest.raises(SystemExit, match="must be migrated"):
        main(["score", "-", "--observations", str(repo / "learner" / "observations.jsonl")])


def test_commands_without_a_private_repository_are_not_checked(tmp_path, capsys):
    main(["lexicon", "match-report", "--sources", "topik", "--examples", "0", "--json"])
    assert capsys.readouterr().out
