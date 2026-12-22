from raaye.normalize import detect_script, normalize_text


def test_roman_spelling_variants_collapse():
    assert normalize_text("Khana acha tha lekin delivery bht late thi") == (
        "khana acha tha lekin delivery bohat late thi"
    )
    assert normalize_text("nhi yar") == normalize_text("nahi yaar") == "nahi yaar"


def test_repeated_characters_are_squeezed():
    assert normalize_text("bohattttt zabardasttt!!!!") == "bohat zabardastt!!"


def test_numbers_are_not_squeezed():
    assert normalize_text("2000 rupay ka order 111") == "2000 rupay ka order 111"


def test_urls_and_mentions_are_masked():
    assert normalize_text("@ali check https://x.com/a now") == "<user> check <url> now"


def test_urdu_arabic_code_points_are_unified():
    # Arabic kaf + Arabic yeh vs. Urdu keheh + Urdu yeh: same word on screen
    arabic_form = "كيا"
    urdu_form = "کیا"
    assert normalize_text(arabic_form) == urdu_form


def test_urdu_diacritics_and_repeated_stops_are_removed():
    assert normalize_text("اچھاَ۔۔۔۔") == "اچھا۔"


def test_detect_script():
    assert detect_script("کھانا بہت اچھا تھا") == "urdu"
    assert detect_script("khana bohat acha tha") == "latin"
    assert detect_script("کھانا acha tha") == "mixed"


def test_non_string_input_returns_empty():
    assert normalize_text(None) == ""  # type: ignore[arg-type]
