import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.services.chunking import Chunk, chunk_pages, count_tokens
from app.services.loader import PageText


def page(n: int, text: str) -> PageText:
    return PageText(source="doc.pdf", page_number=n, text=text)


def test_config_exposes_e5_token_settings():
    max_tokens_default = Settings.model_fields["MAX_TOKENS"].default
    overlap_tokens_default = Settings.model_fields["OVERLAP_TOKENS"].default
    assert max_tokens_default == 440
    assert overlap_tokens_default == 50
    assert overlap_tokens_default < max_tokens_default < 512


def test_chunk_has_no_unused_embedding_text_property():
    assert not hasattr(Chunk, "embedding_text")


def test_article_spanning_two_pages_stays_in_one_chunk():
    pages = [
        page(1, "Article 1 : Objet\nPremière phrase.\nDeuxième phrase."),
        page(2, "Suite de l'article un.\nArticle 2 : Champ\nTexte deux."),
    ]
    chunks = chunk_pages(pages)
    assert len(chunks) == 2
    assert "Suite de l'article un." in chunks[0].text
    assert (chunks[0].page, chunks[0].page_end) == (1, 2)
    assert chunks[1].text.startswith("Article 2")
    assert chunks[1].page == 2


def test_in_text_reference_does_not_split():
    pages = [page(1, "Article 1 : Objet\nConformément à\nArticle 12 du présent règlement,\nle texte continue.")]
    assert len(chunk_pages(pages)) == 1


def test_long_article_is_split_and_heading_repeated():
    body = "\n".join(f"Ligne numéro {i} avec du texte réglementaire relatif aux établissements de microfinance." for i in range(120))
    chunks = chunk_pages([page(1, "Article 1 : Objet\n" + body)])
    assert len(chunks) > 1
    assert all(c.text.startswith("Article 1 : Objet") for c in chunks)
    assert all(count_tokens(c.text) <= settings.MAX_TOKENS for c in chunks)
    assert all(count_tokens(c.text) < 512 for c in chunks)


def test_single_oversized_line_stays_strictly_under_512_e5_tokens():
    giant_sentence = " ".join(
        f"Disposition réglementaire numéro {i} applicable aux établissements de crédit de la CEMAC."
        for i in range(200)
    )
    chunks = chunk_pages([page(1, "Article 1 : Capital minimum\n" + giant_sentence)])
    assert len(chunks) > 1
    assert all(count_tokens(c.text) <= settings.MAX_TOKENS for c in chunks)
    assert all(count_tokens(c.text) < 512 for c in chunks)


def test_long_article_splits_at_numbered_subitem_boundaries():
    item_1 = "1. Premier alinéa :\n" + "\n".join(
        f"Exigence prudentielle de niveau {i} concernant les fonds propres nets." for i in range(18)
    )
    item_2 = "2. Deuxième alinéa :\n" + "\n".join(
        f"Exigence de liquidité de niveau {i} concernant les actifs disponibles." for i in range(18)
    )
    item_3 = "3. Troisième alinéa :\n" + "\n".join(
        f"Exigence de gouvernance de niveau {i} concernant le contrôle interne." for i in range(18)
    )
    text = f"Article 10 : Normes de gestion\n{item_1}\n{item_2}\n{item_3}"
    chunks = chunk_pages([page(1, text)])
    assert len(chunks) >= 2
    # Continuation chunk should begin right at a numbered sub-item boundary
    continuation_bodies = [c.text.split("\n", 1)[1] for c in chunks[1:]]
    assert any(
        body.startswith(("2. Deuxième alinéa", "3. Troisième alinéa"))
        for body in continuation_bodies
    )
    assert all(count_tokens(c.text) <= settings.MAX_TOKENS for c in chunks)


def test_running_headers_and_page_numbers_removed():
    pages = [
        page(n, f"Banque X - Règlement 2024\nArticle {n} : Titre\nTexte {n}.\n{n}")
        for n in range(1, 5)
    ]
    chunks = chunk_pages(pages)
    assert len(chunks) == 4
    assert all("Banque X" not in c.text for c in chunks)


def test_document_without_any_headings_is_split_by_token_budget():
    body = "\n".join(f"Paragraphe {i} sans numérotation d'article, juste du texte réglementaire." for i in range(120))
    chunks = chunk_pages([page(1, body)])
    assert len(chunks) > 1
    assert all(c.heading == "" for c in chunks)
    assert all(count_tokens(c.text) <= settings.MAX_TOKENS for c in chunks)


def test_numbered_chapter_titles_are_not_mistaken_for_footers():
    pages = [page(n, f"Chapitre {n}\nArticle {n} : Titre\nTexte {n}.") for n in range(1, 6)]
    chunks = chunk_pages(pages)
    joined = "\n".join(c.text for c in chunks)
    assert all(f"Chapitre {n}" in joined for n in range(1, 6))


def test_footer_with_changing_page_number_is_removed():
    pages = [page(n, f"Article {n} : Titre\nTexte {n}.\nBanque X - Page {n} sur 5") for n in range(1, 6)]
    assert all("Banque X" not in c.text for c in chunk_pages(pages))


def test_only_continuation_parts_are_marked_suite():
    body = "\n".join(f"Ligne numéro {i} avec du texte réglementaire relatif à la solvabilité." for i in range(120))
    chunks = chunk_pages([page(1, "Article 1 : Objet\n" + body)])
    assert len(chunks) > 1
    assert "(suite)" not in chunks[0].text
    assert all(c.text.startswith("Article 1 : Objet (suite)") for c in chunks[1:])


def test_titre_chapitre_section_hierarchy_propagated_and_reset():
    text = (
        "TITRE I : DISPOSITIONS GENERALES\n"
        "CHAPITRE 1 : CHAMP D'APPLICATION\n"
        "SECTION 1 : PRINCIPES\n"
        "Article 1 : Objet\n"
        "Le présent règlement fixe les règles applicables.\n"
        "CHAPITRE 2 : CAPITAL\n"
        "Article 2 : Capital minimum\n"
        "Le capital minimum est fixé par la COBAC.\n"
        "TITRE II : SANCTIONS\n"
        "Article 3 : Mesures disciplinaires\n"
        "La Commission Bancaire peut prononcer un avertissement."
    )
    chunks = chunk_pages([page(1, text)])
    assert len(chunks) == 3

    assert "TITRE I : DISPOSITIONS GENERALES" in chunks[0].heading
    assert "CHAPITRE 1 : CHAMP D'APPLICATION" in chunks[0].heading
    assert "SECTION 1 : PRINCIPES" in chunks[0].heading
    assert "Article 1 : Objet" in chunks[0].heading
    assert "TITRE I : DISPOSITIONS GENERALES" in chunks[0].text

    # CHAPITRE 2 resets SECTION 1 but keeps TITRE I
    assert "TITRE I : DISPOSITIONS GENERALES" in chunks[1].heading
    assert "CHAPITRE 2 : CAPITAL" in chunks[1].heading
    assert "SECTION 1" not in chunks[1].heading
    assert "Article 2 : Capital minimum" in chunks[1].heading

    # TITRE II resets CHAPITRE 2
    assert "TITRE II : SANCTIONS" in chunks[2].heading
    assert "CHAPITRE 2" not in chunks[2].heading
    assert "Article 3 : Mesures disciplinaires" in chunks[2].heading


def test_non_article_circular_splits_on_hierarchy_and_roman_sections():
    circular = (
        "Lettre circulaire COBAC LC-2024-01\n"
        "I. Objet de la circulaire\n"
        "La présente circulaire précise les modalités de déclaration.\n"
        "II. Modalités de transmission\n"
        "Les établissements transmettent leurs états mensuels sous quinze jours.\n"
        "III. Entrée en vigueur\n"
        "Les présentes dispositions prennent effet immédiatement."
    )
    chunks = chunk_pages([page(1, circular)])
    headings = [c.heading for c in chunks]
    assert "I. Objet de la circulaire" in headings
    assert "II. Modalités de transmission" in headings
    assert "III. Entrée en vigueur" in headings
    assert all(count_tokens(c.text) <= settings.MAX_TOKENS for c in chunks)


def test_non_article_decision_with_chapitre_headings():
    body_1 = "\n".join(f"Point {i} sur la gouvernance des établissements." for i in range(5))
    body_2 = "\n".join(f"Point {i} sur le contrôle permanent." for i in range(5))
    text = f"CHAPITRE I : GOUVERNANCE\n{body_1}\nCHAPITRE II : CONTROLE\n{body_2}"
    chunks = chunk_pages([page(1, text)])
    assert len(chunks) == 2
    assert chunks[0].heading == "CHAPITRE I : GOUVERNANCE"
    assert chunks[1].heading == "CHAPITRE II : CONTROLE"


def test_closing_signature_block_isolated_from_last_article():
    text = (
        "Article 14 : Abrogation\n"
        "Toutes dispositions antérieures contraires sont abrogées.\n"
        "Article 15 : Entrée en vigueur\n"
        "Le présent règlement entre en vigueur dès sa publication.\n"
        "Fait à Libreville, le 15 décembre 2020\n"
        "Pour la Commission Bancaire,\n"
        "Le Président,\n"
        "Abbas Mahamat Tolli"
    )
    chunks = chunk_pages([page(1, text)])
    assert len(chunks) == 3

    art15 = chunks[1]
    assert "Article 15" in art15.heading
    assert "Fait à Libreville" not in art15.text
    assert "Abbas Mahamat Tolli" not in art15.text

    sig = chunks[2]
    assert sig.heading == "Signature et adoption"
    assert "Fait à Libreville" in sig.text
    assert "Abbas Mahamat Tolli" in sig.text


def test_mid_document_signature_like_phrases_do_not_swallow_following_articles():
    text = (
        "Article 1 : Gouvernance\n"
        "Pour le Conseil d'administration, le rapport annuel est approuvé.\n"
        "Fait à Yaoundé en référence au traité antérieur.\n"
        "Article 2 : Contrôle interne\n"
        "Les établissements mettent en place un dispositif permanent.\n"
        "Fait à Libreville, le 15 décembre 2020\n"
        "Pour la Commission Bancaire,\n"
        "Le Président"
    )
    chunks = chunk_pages([page(1, text)])
    assert len(chunks) == 3
    assert "Article 1" in chunks[0].heading
    assert "Pour le Conseil d'administration" in chunks[0].text
    assert "Article 2" in chunks[1].heading
    assert "dispositif permanent" in chunks[1].text
    assert chunks[2].heading == "Signature et adoption"
    assert "Fait à Libreville" in chunks[2].text


def test_two_line_hierarchy_heading_and_french_variants():
    text = (
        "TITRE Ier\n"
        "DISPOSITIONS GENERALES\n"
        "SECTION PREMIÈRE\n"
        "CHAMP D'APPLICATION\n"
        "Article unique : Objet\n"
        "Le présent règlement s'applique aux établissements assujettis."
    )
    chunks = chunk_pages([page(1, text)])
    assert len(chunks) == 1
    assert "TITRE Ier : DISPOSITIONS GENERALES" in chunks[0].heading
    assert "SECTION PREMIÈRE : CHAMP D'APPLICATION" in chunks[0].heading
    assert "Article unique : Objet" in chunks[0].heading


def test_oversized_single_word_and_long_breadcrumb_stay_under_512_tokens():
    long_title = "TITRE I : " + " ".join(f"DISPOSITION{i}" for i in range(120))
    giant_word = "https://cobac.cemac.int/" + ("reglementation2024" * 200)
    text = f"{long_title}\nArticle 1 : Référence\n{giant_word}"
    chunks = chunk_pages([page(1, text)], max_tokens=120, overlap_tokens=10)
    assert len(chunks) > 1
    assert all(count_tokens(c.text) <= 120 for c in chunks)
    assert all(count_tokens(c.text) < 512 for c in chunks)


def test_overlap_preserved_on_prose_splits_and_empty_pages_handled():
    assert chunk_pages([]) == []
    assert chunk_pages([page(1, "   \n\n  ")]) == []

    lines = [f"Disposition détaillée numéro {i} sur la solvabilité bancaire." for i in range(40)]
    chunks = chunk_pages([page(1, "Article 5 : Solvabilité\n" + "\n".join(lines))], max_tokens=120, overlap_tokens=30)
    assert len(chunks) >= 2
    first_lines = set(chunks[0].text.splitlines()[1:])
    second_lines = set(chunks[1].text.splitlines()[1:])
    assert first_lines & second_lines  # overlap carried into continuation chunk


def test_invalid_max_tokens_raises_value_error():
    with pytest.raises(ValueError, match="max_tokens"):
        chunk_pages([page(1, "Article 1 : Objet\nTexte.")], max_tokens=0)
    with pytest.raises(ValueError, match="max_tokens"):
        chunk_pages([page(1, "Article 1 : Objet\nTexte.")], max_tokens=31)


def test_min_token_limit_32_strictly_honored_with_long_breadcrumb_and_giant_word():
    long_title = "TITRE I : " + " ".join(f"DISPOSITION{i}" for i in range(40))
    giant_word = "https://cobac.cemac.int/" + ("reglementation2024" * 40)
    text = f"{long_title}\nArticle 1 : Référence\n{giant_word}"
    chunks = chunk_pages([page(1, text)], max_tokens=32, overlap_tokens=4)
    assert len(chunks) > 1
    assert all(count_tokens(c.text) <= 32 for c in chunks)


def test_config_rejects_invalid_token_chunk_settings():
    base_kwargs = {
        "EMBEDDING_DIM": 384,
        "EMBEDDING_MODEL": "intfloat/multilingual-e5-small",
        "NVIDIA_API_KEY": "test-key",
        "NVIDIA_BASE_URL": "https://example.com/v1",
        "NVIDIA_MODEL": "test-model",
        "SECRET_KEY": "a" * 32,
        "AUDIT_HMAC_KEY": "b" * 32,
    }
    with pytest.raises(ValidationError, match="OVERLAP_TOKENS"):
        Settings(**base_kwargs, MAX_TOKENS=100, OVERLAP_TOKENS=100)
    with pytest.raises(ValidationError, match="OVERLAP_TOKENS"):
        Settings(**base_kwargs, MAX_TOKENS=100, OVERLAP_TOKENS=150)
    with pytest.raises(ValidationError):
        Settings(**base_kwargs, MAX_TOKENS=501, OVERLAP_TOKENS=50)


def test_all_caps_french_ordinal_headings_match():
    text = (
        "TITRE 1ER : DISPOSITIONS GENERALES\n"
        "SECTION 1ÈRE : OBJET\n"
        "ARTICLE 1ER : CHAMP\n"
        "Texte premier.\n"
        "TITRE IER : REGIME PRUDENTIEL\n"
        "SOUS-SECTION 1ÈRE : FONDS PROPRES\n"
        "ARTICLE IER - CAPITAL\n"
        "Texte second."
    )
    chunks = chunk_pages([page(1, text)])
    assert len(chunks) == 2
    assert "TITRE 1ER : DISPOSITIONS GENERALES" in chunks[0].heading
    assert "SECTION 1ÈRE : OBJET" in chunks[0].heading
    assert "ARTICLE 1ER : CHAMP" in chunks[0].heading
    assert "TITRE IER : REGIME PRUDENTIEL" in chunks[1].heading
    assert "SOUS-SECTION 1ÈRE : FONDS PROPRES" in chunks[1].heading
    assert "ARTICLE IER - CAPITAL" in chunks[1].heading


def test_cobac_ainsi_decide_and_adopte_closing_blocks_isolated():
    text = (
        "Article 13 : Publication\n"
        "Le présent règlement est publié au Bulletin Officiel de la CEMAC.\n"
        "Ainsi décidé et fait à Libreville, le 16 janvier 2018, en présence de :\n"
        "Monsieur Abbas Mahamat Tolli, Président ;\n"
        "Madame X, Commissaire ;\n"
        "Pour la Commission Bancaire,\n"
        "Le Président"
    )
    chunks = chunk_pages([page(1, text)])
    assert len(chunks) == 2
    assert "Article 13" in chunks[0].heading
    assert "Ainsi décidé" not in chunks[0].text
    assert "Commissaire" not in chunks[0].text
    assert chunks[1].heading == "Signature et adoption"
    assert "Ainsi décidé et fait à Libreville" in chunks[1].text
    assert "Pour la Commission Bancaire" in chunks[1].text

    adopte_text = (
        "Article 5 : Entrée en vigueur\n"
        "Entre en vigueur immédiatement.\n"
        "Adopté à Yaoundé, le 10 mars 2022\n"
        "Le Président"
    )
    adopte_chunks = chunk_pages([page(1, adopte_text)])
    assert len(adopte_chunks) == 2
    assert "Adopté à Yaoundé" not in adopte_chunks[0].text
    assert adopte_chunks[1].heading == "Signature et adoption"


def test_inline_prose_article_uses_concise_heading_and_preserves_suite_and_brackets():
    long_title = "TITRE I : " + " ".join(f"DISPOSITION{i}" for i in range(60))
    long_inline_body = " ".join(
        f"Les établissements de microfinance doivent respecter la norme prudentielle numéro {i}."
        for i in range(50)
    )
    text = f"{long_title}\nArticle 1er - {long_inline_body}"
    chunks = chunk_pages([page(1, text)], max_tokens=120, overlap_tokens=10)
    assert len(chunks) > 1
    # Heading should store concise "Article 1er", not the entire inline prose paragraph
    assert chunks[0].heading.endswith("> Article 1er")
    assert "norme prudentielle" not in chunks[0].heading
    # Continuation header must preserve both closing ']' on truncated breadcrumb and '(suite)'
    cont_lines = chunks[1].text.splitlines()
    assert cont_lines[0].startswith("[") and cont_lines[0].endswith("]")
    assert cont_lines[1] == "Article 1er (suite)"
    assert all(count_tokens(c.text) <= 120 for c in chunks)


