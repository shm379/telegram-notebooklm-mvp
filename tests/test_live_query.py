from telegram_notebook.live_query import hashtag, keywords, normalize, query_variants, score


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
    assert v[0] == "Al Mouj"
    assert "قيمت" in v  # the Arabic-yeh spelling of a keyword
    assert len(v) <= 6 and len(v) == len(set(v))


def test_first_own_variant_is_one_keyword_then_all_of_them_together():
    # A caller that can afford one request per chat must not spend it on the
    # query least likely to match: all keywords in one message.
    v = query_variants("قیمت خانه در مسقط")
    assert v[0] == "قیمت"
    assert v[1] == "قیمت خانه مسقط"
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
