"""Mini-LLM : tokenizer, corpus, recherche documentaire, comportement sans modèle entraîné."""
from atelier.llm.assistant import Assistant, grounding, token_f1
from atelier.llm.corpus import build_training_text, format_prompt, split_holdout, load_passages
from atelier.llm.retrieval import Passage, Retriever
from atelier.llm.tokenizer import BPETokenizer

TEXT = "Le makespan est la durée totale du planning. Le retard pondéré dépend de la priorité. " * 30


def test_bpe_roundtrip_including_unicode():
    tok = BPETokenizer.train(TEXT, 320)
    for s in ["Le makespan est la durée.", "Éàù 123 ✓ — « test »", ""]:
        assert tok.decode(tok.encode(s)) == s


def test_bpe_compresses_trained_text():
    tok = BPETokenizer.train(TEXT, 320)
    assert len(tok.encode(TEXT)) < len(TEXT.encode("utf-8")) * 0.6


def test_bpe_special_tokens_and_save_load(tmp_path=None):
    import tempfile
    import pathlib
    tok = BPETokenizer.train(TEXT, 300)
    ids = tok.encode("planning", bos=True, eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "t.json"
        tok.save(p)
        assert BPETokenizer.load(p).encode("planning") == tok.encode("planning")


def test_retriever_returns_relevant_passage_and_nothing_off_topic():
    r = Retriever([Passage("Le makespan est la durée totale du planning.", "a"), Passage("La peinture a une seule cabine.", "b")])
    assert r.search("c'est quoi le makespan ?")[0][0].source == "a"
    assert r.search("recette de pizza napolitaine") == []


def test_holdout_questions_are_excluded_from_training_text():
    text, stats = build_training_text()
    assert stats["qa_pairs_heldout"] > 0
    for q, _ in stats["heldout"]:
        assert f"Question : {q}" not in text


def test_split_holdout_is_disjoint():
    pairs = [(f"q{i}", f"a{i}") for i in range(20)]
    train, held = split_holdout(pairs, 5)
    assert not set(train) & set(held) and len(train) + len(held) == 20


def test_prompt_format():
    assert format_prompt(["fait"], "Qui ?").endswith("Question : Qui ?\nRéponse :")


def test_metrics_helpers():
    assert token_f1("le makespan est la durée", "Le makespan est la durée totale") > 0.7
    assert grounding("durée totale planning", ["la durée totale du planning"]) == 1.0
    assert grounding("blablabla inconnu", ["la durée totale"]) == 0.0


def test_assistant_without_model_is_honest_and_cites_sources():
    a = Assistant(None, "non entraîné")
    ok = a.answer("Qu'est-ce que le makespan ?")
    assert ok["sources"] and "non entraîné" in ok["generated_by"]
    unknown = a.answer("recette de pizza")
    assert unknown["sources"] == [] and "Je ne sais pas" in unknown["answer"]


def test_live_context_is_retrievable():
    a = Assistant(None)
    live = [Passage("Le planning courant contient 30 ordres et 174 opérations.", "planning courant")]
    res = a.answer("combien d'opérations contient le planning courant ?", live)
    assert any(s["source"] == "planning courant" for s in res["sources"])


def test_corpus_has_enough_material():
    passages, pairs = load_passages()
    assert len(pairs) >= 50 and len(passages) >= 80
