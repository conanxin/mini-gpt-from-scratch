from mini_gpt.tokenizer import CharTokenizer


def test_encode_decode_roundtrip():
    tokenizer = CharTokenizer.from_text("hello world")
    ids = tokenizer.encode("hello")

    assert tokenizer.decode(ids) == "hello"
    assert tokenizer.vocab_size == len(set("hello world"))

