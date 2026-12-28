from arcana.e0_post import corruption_tag, spearman


def test_corruption_tag_list_index():
    assert corruption_tag("1) Sol em Leão", "3) Sol em Leão") == "list_index"


def test_corruption_tag_number():
    assert corruption_tag("Publicado em 1582 por ele", "Publicado em 1585 por ele") == "number"


def test_corruption_tag_sentence_start_and_name():
    assert corruption_tag("Isso é. Tabela de Enoch", "Isso é. Mesa de Enoch") == "sentence_start_word"
    assert corruption_tag("o anjo Raphael rege", "o anjo Gabriel rege") == "name"


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2], [1, 2]) is None
