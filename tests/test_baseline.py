import pandas as pd

from src import baseline

# Twelve hand-written reviews, repeated so every word passes the vectorizers' min_df.
REVIEWS = [
    ("makanan nya enak sekali", "positive"),
    ("tempat nya enak dan bersih", "positive"),
    ("rasa nya enak", "positive"),
    ("pelayanan bagus", "positive"),
    ("makanan nya tidak enak", "negative"),
    ("tempat nya kotor", "negative"),
    ("rasa nya tidak enak sama sekali", "negative"),
    ("pelayanan buruk", "negative"),
    ("saya makan di sana kemarin", "neutral"),
    ("toko nya buka jam sembilan", "neutral"),
    ("lokasi nya di jalan merdeka", "neutral"),
    ("harga nya rp 20 ribu", "neutral"),
]
TOY = pd.DataFrame(REVIEWS * 3, columns=["text", "label"])


def test_baseline_learns_negation():
    model = baseline.build(c=10).fit(TOY["text"], TOY["label"])
    assert model.predict(["masakan nya enak"])[0] == "positive"
    assert model.predict(["masakan nya tidak enak"])[0] == "negative"


def test_top_terms_are_words_not_character_pieces():
    model = baseline.build(c=10).fit(TOY["text"], TOY["label"])
    words = model.named_steps["features"].transformer_list[0][1].vocabulary_
    assert "tidak enak" in baseline.top_terms(model, "negative", 5)
    # Asking for more terms than there are words must still return only words.
    terms = baseline.top_terms(model, "negative", 1_000)
    assert sorted(terms) == sorted(words)
