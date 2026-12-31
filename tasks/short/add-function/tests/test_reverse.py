from textops import reverse_words


def test_reverse_words():
    assert reverse_words("one two three") == "three two one"
    assert reverse_words("a b") == "b a"
    assert reverse_words("single") == "single"
