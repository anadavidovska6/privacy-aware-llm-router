import uuid

import chromadb
import pytest

from src import rag
from src.router import CLOUD_MODEL, LOCAL_MODEL, route_question


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def test_tokenize_cyrillic_lowercase_without_punctuation():
    assert rag.tokenize("Член 5: БЕЗБЕДНОСЕН инцидент!") == ["член", "5", "безбед", "инциде"]


def test_tokenize_stems_inflected_forms_to_the_same_token():
    assert rag.tokenize("инцидент") == rag.tokenize("инцидентот")
    assert rag.tokenize("expense") == rag.tokenize("Expenses,")


def test_tokenize_drops_stopwords_and_keeps_amounts_whole():
    assert rag.tokenize("Кому се пријавува?") == ["пријав"]
    assert rag.tokenize("Over 5,000 EUR or 1.500 MKD") == ["over", "5000", "eur", "1500", "mkd"]


# --------------------------------------------------
# ARTICLE NUMBERS
# --------------------------------------------------

def test_chunk_articles_headings_and_continuation():
    assert rag.chunk_articles("3.Дефиниции Член 3 Одделни поими") == (["3"], "", "3")
    # Ends article 3, then starts 4 and 5.
    assert rag.chunk_articles("крај. Член 4 текст Член 5 (1) текст", "3") == (["4", "5"], "3", "5")
    # No heading: the chunk continues the open article.
    assert rag.chunk_articles("(2) продолжение на членот", "5") == ([], "5", "5")
    assert rag.chunk_articles("Article 12 Scope", "") == (["12"], "", "12")


def test_load_documents_stores_article_numbers(tmp_path, monkeypatch):
    law = " ".join(
        f"Член {n} " + "Оваа одредба опишува обврски на субјектот. " * 40
        for n in range(1, 4)
    )
    (tmp_path / "law.txt").write_text(law, encoding="utf-8")
    monkeypatch.setattr(rag, "DOCUMENTS_DIR", tmp_path)

    chunks = rag.load_documents()

    assert len(chunks) > 3
    assert chunks[0]["articles"] == "1"
    # Every chunk is tied to the article it contains or continues.
    for chunk in chunks:
        assert chunk["articles"] or chunk["continues_article"]
    # Articles are longer than a chunk, so some chunks only continue one.
    assert [c for c in chunks if c["continues_article"] and not c["articles"]]


@pytest.mark.parametrize("question, article", [
    ("Што пишува во Член 5?", "5"),
    ("Што вели членот 12 од законот?", "12"),
    ("What does Article 3 say?", "3"),
    ("Што пишува во чл. 7?", "7"),
    ("Over which amount do expenses need manager approval?", ""),
])
def test_question_article(question, article):
    assert rag.question_article(question) == article


# --------------------------------------------------
# RECIPROCAL RANK FUSION
# --------------------------------------------------

def test_fuse_rankings_prefers_chunks_found_by_both_methods():
    fused = rag.fuse_rankings(["a", "b", "c"], ["c", "d"])
    # b and d tie (rank 2 in one list); the vector ranking decides.
    assert fused == [("c", "both"), ("a", "vector"), ("b", "vector"), ("d", "keyword")]


def test_article_matches_prefers_chunks_starting_with_the_article():
    index = {"ids": ["a", "b", "c", "d"], "articles": ["5", "4,5", "", "6"],
             "continues_article": ["4", "3", "5", "5"]}
    assert rag.article_matches(index, "5") == {
        "a": rag.ARTICLE_START_MATCH,
        "b": rag.ARTICLE_HEADING_MATCH,
        "c": rag.ARTICLE_CONTINUED_MATCH,
        "d": rag.ARTICLE_CONTINUED_MATCH,
    }
    assert rag.article_matches(index, "") == {}


def test_fuse_rankings_weighs_vector_above_keyword():
    # A keyword-only rank-1 chunk falls behind vector rank 2 with weights 1.0 / 0.5 ...
    fused = rag.fuse_rankings(["a", "b"], ["k"], vector_weight=1.0, keyword_weight=0.5)
    assert [i for i, _ in fused] == ["a", "b", "k"]
    # ... while equal weights would put it ahead.
    fused = rag.fuse_rankings(["a", "b"], ["k"], vector_weight=1.0, keyword_weight=1.0)
    assert [i for i, _ in fused] == ["a", "k", "b"]


def test_fuse_rankings_puts_article_matches_first():
    fused = rag.fuse_rankings(
        ["a", "b"], ["b"],
        {"cont": rag.ARTICLE_CONTINUED_MATCH, "head": rag.ARTICLE_HEADING_MATCH, "a": 2},
    )
    assert fused == [("a", "vector"), ("head", "article"), ("cont", "article"), ("b", "both")]


# --------------------------------------------------
# RELEVANCE FILTER
# --------------------------------------------------

def hybrid_result(distances, keyword_scores, article_match, sensitivities=None):
    n = len(distances)
    sensitivities = sensitivities or ["internal"] * n
    return {
        "documents": [[f"text {i}" for i in range(n)]],
        "metadatas": [[{"source": f"doc{i}.txt", "page": 0, "sensitivity": s}
                       for i, s in enumerate(sensitivities)]],
        "distances": [distances],
        "ids": [[f"id{i}" for i in range(n)]],
        "methods": [["both"] * n],
        "keyword_scores": [keyword_scores],
        "article_match": [article_match],
    }


def test_filter_keeps_strong_keyword_and_article_matches():
    results = hybrid_result(
        distances=[0.70, 0.40, 0.65, 0.68],
        keyword_scores=[20.0, 3.0, 2.0, 1.0],
        article_match=[False, False, True, False],
    )

    filtered = rag.filter_results(results, threshold=0.55, margin=0.12, strong_keyword=12.0)

    # Ranking order is kept; only the weak chunk id3 is dropped.
    assert filtered["ids"][0] == ["id0", "id1", "id2"]
    assert filtered["methods"][0] == ["both"] * 3
    assert filtered["article_match"][0] == [False, False, True]


def test_filter_is_idempotent():
    results = hybrid_result([0.30, 0.50, 0.70], [1.0, 2.0, 15.0], [False] * 3)
    once = rag.filter_results(results, threshold=0.55, margin=0.12, strong_keyword=12.0)
    twice = rag.filter_results(once, threshold=0.55, margin=0.12, strong_keyword=12.0)
    assert once == twice
    assert once["ids"][0] == ["id0", "id2"]


def test_filter_accepts_vector_only_results():
    results = {
        "documents": [["a", "b"]],
        "metadatas": [[{"source": "x"}, {"source": "y"}]],
        "distances": [[0.30, 0.90]],
        "ids": [["1", "2"]],
    }
    filtered = rag.filter_results(results)
    assert filtered["ids"][0] == ["1"]
    assert "methods" not in filtered


# --------------------------------------------------
# RETRIEVAL ON A SMALL INDEX
# --------------------------------------------------

QUERY_VECTOR = [1.0, 0.0, 0.0]

CHUNKS = [
    # id, text, embedding, sensitivity, articles, continues_article
    ("annex", "Прилог 5 Стандарди за внатрешна контрола во јавниот сектор.",
     [0.9, 0.3, 0.0], "public", "", ""),
    ("law_5", "Член 5 (1) Процесот на преземање финансиски обврски опфаќа набавки.",
     [0.2, 1.0, 0.0], "public", "5", ""),
    ("law_5b", "(2) Обврските ги одобрува раководителот на субјектот.",
     [0.0, 0.0, 1.0], "public", "", "5"),
    ("it", "Passwords must be changed regularly by every employee.",
     [1.0, 0.05, 0.0], "internal", "", ""),
    ("finance", "Expenses over 500 EUR need written manager approval before payment.",
     [0.95, 0.25, 0.0], "confidential", "", ""),
    ("hr", "Employees get 21 days of annual leave.",
     [0.7, 0.7, 0.0], "internal", "", ""),
]


@pytest.fixture
def small_index(tmp_path, monkeypatch):
    client = chromadb.EphemeralClient()
    collection = client.create_collection(f"test_{uuid.uuid4().hex}", metadata=rag.COLLECTION_META)
    collection.add(
        ids=[c[0] for c in CHUNKS],
        documents=[c[1] for c in CHUNKS],
        embeddings=[c[2] for c in CHUNKS],
        metadatas=[{"source": f"{c[0]}.txt", "page": 0, "sensitivity": c[3],
                    "articles": c[4], "continues_article": c[5]} for c in CHUNKS],
    )
    index_file = tmp_path / "bm25_index.json"
    rag.save_keyword_index(
        [{"id": c[0], "text": c[1], "articles": c[4], "continues_article": c[5]} for c in CHUNKS],
        index_file,
    )

    monkeypatch.setattr(rag, "collection", collection)
    monkeypatch.setattr(rag, "BM25_INDEX_FILE", index_file)
    monkeypatch.setattr(rag, "create_embedding", lambda text: QUERY_VECTOR)
    # Few candidates, so some chunks are reachable only by keyword or article.
    monkeypatch.setattr(rag, "RETRIEVAL_CANDIDATES", 2)
    # BM25 scores are low in a corpus this small; tests of the minimum set it.
    monkeypatch.setattr(rag, "BM25_MIN_SCORE", 0.0)
    yield collection
    client.delete_collection(collection.name)


def test_vector_only_returns_the_annex_for_article_question(small_index):
    results = rag.retrieve_documents("Што пишува во Член 5?", n_results=3, hybrid=False)
    assert results["ids"][0][0] != "law_5"
    assert "law_5" not in results["ids"][0]
    assert results["methods"][0] == ["vector"] * 3


def test_hybrid_puts_the_named_article_first(small_index):
    results = rag.retrieve_documents("Што пишува во Член 5?", n_results=3, hybrid=True)

    assert results["ids"][0][:2] == ["law_5", "law_5b"]
    assert results["article_match"][0][:2] == [True, True]
    # law_5b is found only through its article number; its distance is
    # computed from the stored embedding.
    assert results["methods"][0][1] == "article"
    assert results["distances"][0][1] == pytest.approx(1.0, abs=1e-6)

    # Kept although they fail the distance threshold.
    filtered = rag.filter_results(results)
    assert filtered["ids"][0][:2] == ["law_5", "law_5b"]


def test_hybrid_reports_how_each_chunk_was_found(small_index):
    results = rag.retrieve_documents(
        "Over which amount do expenses need manager approval?", n_results=6, hybrid=True
    )
    methods = dict(zip(results["ids"][0], results["methods"][0]))
    assert methods["finance"] == "both"
    assert methods["it"] == "vector"
    assert results["ids"][0][0] == "finance"


def test_weak_keyword_matches_do_not_enter_the_fusion(small_index, monkeypatch):
    monkeypatch.setattr(rag, "BM25_MIN_SCORE", 1000.0)
    question = "Over which amount do expenses need manager approval?"

    results = rag.retrieve_documents(question, n_results=3, hybrid=True)

    assert set(results["methods"][0]) == {"vector"}
    assert results["ids"][0] == rag.retrieve_documents(question, n_results=3, hybrid=False)["ids"][0]
    # The score is still reported for the debug view.
    assert results["keyword_scores"][0][results["ids"][0].index("finance")] > 0


def test_exact_number_match_enters_the_fusion_below_the_minimum(small_index, monkeypatch):
    monkeypatch.setattr(rag, "BM25_MIN_SCORE", 1000.0)

    results = rag.retrieve_documents("What is needed over 500?", n_results=3, hybrid=True)

    methods = dict(zip(results["ids"][0], results["methods"][0]))
    assert methods["finance"] == "both"
    assert results["ids"][0][0] == "finance"


def test_article_match_does_not_depend_on_the_keyword_minimum(small_index, monkeypatch):
    monkeypatch.setattr(rag, "BM25_MIN_SCORE", 1000.0)
    results = rag.retrieve_documents("Што пишува во Член 5?", n_results=3, hybrid=True)
    assert results["ids"][0][:2] == ["law_5", "law_5b"]


def test_hybrid_flag_in_config_is_the_default(small_index, monkeypatch):
    monkeypatch.setattr(rag, "HYBRID_RETRIEVAL", False)
    results = rag.retrieve_documents("Што пишува во Член 5?", n_results=3)
    assert set(results["methods"][0]) == {"vector"}


def test_missing_keyword_index_is_built_from_the_vector_store(small_index, tmp_path, monkeypatch):
    index_file = tmp_path / "rebuilt" / "bm25_index.json"
    monkeypatch.setattr(rag, "BM25_INDEX_FILE", index_file)

    results = rag.retrieve_documents("Што пишува во Член 5?", n_results=3, hybrid=True)

    assert index_file.exists()
    assert results["ids"][0][0] == "law_5"


# --------------------------------------------------
# CONFIDENTIAL CHUNKS WITH THE HYBRID RANKING
# --------------------------------------------------

def routed(results):
    filtered = rag.filter_results(results)
    decision = route_question(
        chunk_sensitivities=[rag.get_chunk_sensitivity(m) for m in filtered["metadatas"][0]],
        privacy_risk="low",
        language="en",
        complexity_level="medium",
        allow_masked_cloud=True,
        route_mk_to_cloud=True,
    )
    return filtered, decision


def test_confidential_chunk_ranked_first_by_fusion_stays_local(small_index):
    question = "Over which amount do expenses need manager approval?"

    # By distance alone the internal IT chunk is first ...
    vector_only = rag.retrieve_documents(question, n_results=3, hybrid=False)
    assert vector_only["ids"][0][0] == "it"

    # ... but fusion ranks the confidential finance chunk first, so the
    # top-chunk rule now keeps the question local.
    _, decision = routed(rag.retrieve_documents(question, n_results=3, hybrid=True))
    assert decision.model == LOCAL_MODEL


def test_lower_ranked_confidential_chunk_is_excluded_from_cloud(small_index, monkeypatch):
    sent = []
    monkeypatch.setattr(rag, "generate_cloud",
                        lambda system, user: sent.append(user) or "Answer [S1].")
    question = "How often must passwords be changed?"

    results = rag.retrieve_documents(question, n_results=3, hybrid=True)
    assert results["ids"][0][0] == "it"
    assert "finance" in results["ids"][0][1:]

    filtered, decision = routed(results)
    assert decision.model == CLOUD_MODEL
    assert decision.excluded_confidential == 1

    prepared = rag.prepare_prompt(question, decision.model, filtered)
    assert [s["source"] for s in prepared["excluded_sources"]] == ["finance.txt"]

    rag.ask_question(question, decision.model, filtered)
    assert "500 EUR" not in sent[0]
    assert "Passwords must be changed" in sent[0]
