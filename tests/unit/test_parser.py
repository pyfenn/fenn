import pytest
from fenn.parser import Parser


def test_parser_loads_valid_yaml(tmp_path):
    config = tmp_path / "fenn.yaml"
    config.write_text("model:\n  type: mlp\nepochs: 10\n", encoding="utf-8")

    Parser.reset()
    parser = Parser(config_file=config)
    args = parser.load_configuration()

    assert args["project"] == "fenn"
    assert args["model"]["type"] == "mlp"
    assert args["epochs"] == 10


def test_parser_handles_empty_yaml(tmp_path):
    config = tmp_path / "empty.yaml"
    config.write_text("", encoding="utf-8")

    Parser.reset()
    parser = Parser(config_file=config)
    args = parser.load_configuration()

    assert args == {"project": "empty"}


def test_parser_handles_comments_only_yaml(tmp_path):
    config = tmp_path / "comments.yaml"
    config.write_text("# only comments\n# nothing else\n", encoding="utf-8")

    Parser.reset()
    parser = Parser(config_file=config)
    args = parser.load_configuration()

    assert args == {"project": "comments"}


def test_parser_raises_on_non_mapping_yaml(tmp_path):
    config = tmp_path / "list.yaml"
    config.write_text("- item1\n- item2\n", encoding="utf-8")

    Parser.reset()
    parser = Parser(config_file=config)
    with pytest.raises(ValueError, match="must contain a mapping/dictionary"):
        parser.load_configuration()
