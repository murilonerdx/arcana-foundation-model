from arcana.rawcorpus import is_markup, redact, redact_contacts, rep5_share


def test_rep5_share_duplicated_text_is_high():
    assert rep5_share("a b c d e " * 20) > 0.9
    assert rep5_share("um dois tres quatro cinco seis sete oito") == 0.0


def test_markup_rule():
    assert is_markup('{"a": 1} <div>')
    assert not is_markup("plain prose about the seven planets")


def test_byline_and_listed_names_redacted():
    out, n = redact("Material. Por Fulano Beltrano Silva, direitos.", ["Joao Teste"])
    assert "Fulano" not in out and n == 1
    out, n = redact("texto de joao teste aqui", ["Joao Teste"])
    assert "joao" not in out.lower() and n == 1


def test_contacts_redacted():
    out, gone = redact_contacts("mail a.b@x.com.br e https://site.org/p?q=1 e www.foo.com\nfim")
    assert out == "mail e e\nfim" and len(gone) == 3
