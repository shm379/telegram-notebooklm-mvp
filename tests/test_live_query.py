from telegram_notebook.live_query import contains, hashtag, keywords, normalize, query_variants, score


def test_normalize_folds_arabic_code_points_and_zwnj():
    assert normalize("كتاب‌هاي عربي ١٢٣ ۴۵") == "کتاب های عربی 123 45"


def test_normalize_drops_diacritics_and_tatweel():
    assert normalize("مُحَمَّـــد") == "محمد"


def test_normalize_lowercases_and_collapses_whitespace():
    assert normalize("  Al   MOUJ\n") == "al mouj"


def test_keywords_drop_stop_words_and_keep_order():
    assert keywords("قیمت خانه در مسقط چقدر است؟") == ["قیمت", "خانه", "مسقط"]
    assert keywords("what is the price of a townhouse") == ["price", "townhouse"]


def test_keywords_are_deduplicated():
    assert keywords("خانه خانه مسقط") == ["خانه", "مسقط"]


def test_keywords_keep_hashtags():
    assert keywords("#املاک مسقط") == ["#املاک", "مسقط"]


def test_variants_order_and_arabic_spelling():
    v = query_variants("قیمت خانه در مسقط", extra=["Al Mouj"])
    assert v[:3] == ["قیمت", "Al Mouj", "قيمت"]  # own keyword, caller's phrase, the keyword's other spelling
    assert len(v) <= 6 and len(v) == len(set(v))


def test_first_own_variant_is_one_keyword_then_all_of_them_together():
    # A caller that can afford one request per chat must not spend it on the
    # query least likely to match: all keywords in one message.
    v = query_variants("قیمت خانه در مسقط")
    assert v[:3] == ["قیمت", "قيمت", "قیمت خانه مسقط"]
    assert query_variants("price of a townhouse in muscat")[:2] == ["townhouse", "price townhouse muscat"]


def test_variants_single_keyword_has_no_joined_phrase():
    assert query_variants("خانه") == ["خانه"]


def test_variants_with_tag():
    assert query_variants("خانه", tag="املاک عمان")[0] == "خانه #املاک_عمان"
    assert query_variants("", tag="x") == ["#x"]


def test_variants_empty_for_stop_words_only():
    assert query_variants("در از به") == []


def test_variants_respect_max():
    assert len(query_variants("یک دو سه چهار پنج شش هفت هشت قیمت خانه مسقط عمان", max_variants=3)) == 3


def test_hashtag_replaces_non_word_characters():
    assert hashtag("املاک عمان") == "#املاک_عمان"
    assert hashtag("#ai-tools") == "#ai_tools"


def test_score_orders_full_match_above_partial():
    full = score("قیمت خانه در مسقط", terms=["قیمت", "خانه"], phrase="قیمت خانه", matched=1, age_days=1)
    part = score("خانه بزرگ", terms=["قیمت", "خانه"], phrase="قیمت خانه", matched=1, age_days=1)
    assert full > part > 0


def test_score_matches_across_spellings():
    assert score("كتاب خوبي", terms=["کتاب"], phrase="کتاب", matched=1, age_days=None) >= 1.0


def test_score_rewards_more_matching_variants_up_to_a_cap():
    one = score("خانه", terms=["خانه"], phrase="خانه", matched=1, age_days=None)
    three = score("خانه", terms=["خانه"], phrase="خانه", matched=3, age_days=None)
    many = score("خانه", terms=["خانه"], phrase="خانه", matched=30, age_days=None)
    assert three > one
    assert many == one + 0.3


def test_score_prefers_recent_messages():
    new = score("خانه", terms=["خانه"], phrase="خانه", matched=1, age_days=1)
    old = score("خانه", terms=["خانه"], phrase="خانه", matched=1, age_days=800)
    assert new > old


def test_score_is_zero_without_any_term():
    assert score("چیز دیگر", terms=["خانه"], phrase="خانه", matched=1, age_days=1) == 0.0


# ---- what is sent to Telegram is what was typed --------------------------------------

def test_keywords_are_returned_as_typed():
    # Folding is for comparing, not for sending: Telegram is asked for the word as written.
    assert keywords("آپارتمان مسئله ۵۰۰۰") == ["آپارتمان", "مسئله", "۵۰۰۰"]
    assert keywords("می‌خواهم کتاب‌ها") == ["می‌خواهم", "کتاب‌ها"]
    assert keywords("كتاب کتاب") == ["كتاب"]  # the same word in two spellings is one keyword


def test_variants_send_the_typed_spelling_first_and_the_folded_one_later():
    v = query_variants("آپارتمان")
    assert v[0] == "آپارتمان"
    assert "اپارتمان" in v[1:]


def test_arabic_spelled_keyword_gets_its_persian_twin():
    assert query_variants("كتاب")[:2] == ["كتاب", "کتاب"]


def test_zwnj_keyword_also_goes_out_joined_and_spaced():
    v = query_variants("کتاب‌ها")
    assert v[0] == "کتاب‌ها"
    assert "کتابها" in v and "کتاب ها" in v


def test_plural_written_without_zwnj_also_searches_its_stem():
    # "کتابها" cannot find "کتاب‌ها" as a word, but Telegram matches prefixes, so the stem finds both.
    assert "کتاب" in query_variants("کتابها")


def test_digits_go_out_in_the_other_script_too():
    assert "5000" in query_variants("۵۰۰۰")
    assert "۵۰۰۰" in query_variants("5000")


def test_callers_phrases_do_not_displace_the_questions_own_keyword():
    v = query_variants("خانه", extra=["ویلا", "آپارتمان", "ملک", "مسکن", "سوئیت", "پنت‌هاوس"])
    assert v[0] == "خانه" and v[1] == "ویلا" and len(v) == 6


def test_score_matches_across_zwnj_differences():
    assert score("کتاب‌ها رسید", terms=["کتابها"], phrase="کتابها", matched=1, age_days=None) >= 1.0
    assert score("کتابها رسید", terms=["کتاب‌ها"], phrase="کتاب‌ها", matched=1, age_days=None) >= 1.0


def test_ignoring_spaces_does_not_find_a_word_across_two_others():
    # "شما هم" with its space removed contains "ماه", which nobody wrote.
    assert not contains("شما هم آمدید", "ماه")
    assert contains("کتاب ها رسید", "کتابها")
    assert contains("کتابها رسید", "کتاب ها")
    assert contains("این کتاب‌ها رسید", "کتابها")
