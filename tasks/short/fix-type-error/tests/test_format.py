from display import format_total


def test_format_total_numeric():
    assert format_total(10) == "Total: 10"
    assert format_total(3.5) == "Total: 3.5"
