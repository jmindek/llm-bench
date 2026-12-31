from config import parse_port


def test_parse_port():
    assert parse_port("8080") == 8080
    assert parse_port("abc") == -1
    assert parse_port("") == -1
