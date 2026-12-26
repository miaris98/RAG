"""Phase 4: the labels follow from the evidence, and nothing from the evaluation questions gets into the training data."""

import random

import pytest

from finetuning import data
from finetuning.data import balance, build_examples, check_written, choose_pairs, dataset_hash, find_leaks, make_sources
from finetuning.grading import LABELS, compare, confusion, grade_evidence, make_prompt, parse_label, rule_grade, scores

A = "The five functions are Identify, Protect, Detect, Respond, and Recover."
B = "There are six CSF Functions, and the new one is called Govern."


# --- the task ---


def test_the_label_follows_from_the_quotes_in_the_passages():
    quotes = {1: [A], 2: [B]}
    assert grade_evidence(quotes, [f"x {A} y", f"{B} z"]) == "sufficient"
    assert grade_evidence(quotes, [f"x {A} y", "nothing"]) == "partial"
    assert grade_evidence(quotes, ["nothing"]) == "insufficient"
    assert grade_evidence({1: [A, B]}, [B]) == "sufficient", "quotes of the same part are alternatives"
    assert grade_evidence({}, [A]) == "insufficient", "a question that the documents do not answer"


def test_the_current_rule_is_the_one_of_the_pipeline():
    from app.agent.nodes import grade_retrieval_crag

    names = {"sufficient": "sufficient", "ambiguous_web_augmented": "partial", "insufficient_web_fallback": "insufficient"}
    for probs in ([0.9, 0.3], [0.40], [0.39, 0.3], []):
        decision = grade_retrieval_crag({"relevant_chunks": [{"calibrated_prob": p} for p in probs]})["crag_decision"]
        assert rule_grade(probs) == names[decision]


def test_the_prompt_holds_the_question_and_every_passage_but_not_the_answer():
    prompt = make_prompt("How many functions?", [A, B])
    assert all(text in prompt for text in ("How many functions?", A, B, *LABELS))
    assert prompt == make_prompt("How many functions?", [A, B])
    assert "data" in prompt and "instructions" in prompt, "a planted instruction must not decide the grade"


@pytest.mark.parametrize(
    "text, label",
    [("Insufficient.", "insufficient"), ("sufficient", "sufficient"), (" **partial**", "partial"), ("I cannot say", None)],
)
def test_a_reply_is_read_without_confusing_the_labels(text, label):
    assert parse_label(text) == label


def rows(pairs):
    return [{"id": str(i), "group": str(i), "label": a, "predicted": b} for i, (a, b) in enumerate(pairs)]


def test_macro_f1_counts_every_label_equally():
    always = rows([("sufficient", "sufficient")] * 8 + [("partial", "sufficient"), ("insufficient", "sufficient")])
    result = scores(always)
    assert result["accuracy"] == 0.8 and result["macro_f1"] == pytest.approx((16 / 18) / 3, abs=1e-4)
    assert confusion(always)["partial"]["sufficient"] == 1
    assert scores(rows([("partial", None)]))["accuracy"] == 0, "an unreadable reply is wrong, not missing"


def test_the_comparison_pairs_the_questions_and_gives_an_interval():
    truth = [LABELS[i % 3] for i in range(60)]
    good, bad = rows([(t, t) for t in truth]), rows([(t, "sufficient") for t in truth])
    better = compare(bad, good)
    assert better["difference"] > 0.5 and better["low"] > 0
    same = compare(good, good)
    assert same["difference"] == same["low"] == same["high"] == 0
    with pytest.raises(ValueError, match="same questions"):
        compare(bad, good[1:])


# --- the training data ---


def written(number, quotes, passages, question=None):
    return {"id": f"q{number}", "question": question or f"Question number {number}?", "quotes": quotes, "passages": passages}


def test_passages_of_evaluation_questions_are_left_out():
    parents = {"doc": [f"long text {A}" + " x" * 200, "another long passage" + " y" * 200, "short"]}
    assert [s["text"] for s in make_sources(parents, [A])] == [parents["doc"][1]]


def test_only_questions_with_an_exact_quote_are_kept():
    ok = {"question": "Which five functions does the framework have?", "quote": A}
    assert check_written([ok["question"]], [(A, f"before {A} after")]) is None
    assert "quote" in check_written([ok["question"]], [("The six functions are something else.", A)])
    assert "refers" in check_written(["What does this passage say about the functions?"], [(A, A)])
    assert "question" in check_written(["Functions"], [(A, A)])


def test_each_question_gives_the_labels_that_its_evidence_allows():
    single = written(1, {1: [A]}, [A, "p1", "p2", "p3", "p4", "p5", "p6"])
    double = written(2, {1: [A], 2: [B]}, [A, "p1", B, "p2", "p3", "p4", "p5", "p6"])
    examples = build_examples([single, double], forbidden=[], seed=0)
    by = {(e["question_id"], e["label"]): e for e in examples}
    assert set(by) == {("q1", "sufficient"), ("q1", "insufficient"), ("q2", "sufficient"), ("q2", "partial"), ("q2", "insufficient")}
    assert A not in by["q1", "insufficient"]["passages"] and len(by["q1", "insufficient"]["passages"]) == 5
    assert len({A, B} & set(by["q2", "partial"]["passages"])) == 1
    for example in examples:
        assert example["label"] == grade_evidence(example["quotes"], example["passages"])


def test_a_file_can_be_read_while_another_process_still_writes_it(tmp_path):
    rows = [{"text": "one\u2028two\x85three"}, {"text": "second"}]  # both characters end a line for str.splitlines
    data.write_jsonl(tmp_path / "rows.jsonl", rows)
    with open(tmp_path / "rows.jsonl", "a", encoding="utf-8") as out:
        out.write('{"text": "half a li')
    assert data.read_jsonl(tmp_path / "rows.jsonl") == rows


def test_a_source_that_the_search_missed_is_inserted_and_marked():
    """Without this, half of the two-part questions give no `partial` example, and that is the hardest grade."""
    missed = {**written(3, {"1": [A], "2": [B]}, ["p1", "p2", "p3", "p4", "p5", "p6"]), "sources": {"1": f"a {A}", "2": f"b {B}"}}
    by = {e["label"]: e for e in build_examples([missed], [], seed=0)}
    assert {label: e["inserted"] for label, e in by.items()} == {"sufficient": 2, "partial": 1, "insufficient": 0}
    assert all(len(e["passages"]) == 5 and e["label"] == grade_evidence(e["quotes"], e["passages"]) for e in by.values())
    places = set()
    for seed in range(20):
        [example] = [e for e in build_examples([missed], [], seed) if e["label"] == "partial"]
        places.add(next(i for i, text in enumerate(example["passages"]) if A in text or B in text))
    assert len(places) == 5, "a fixed place would give the grade away"


def test_what_the_search_found_is_preferred_to_an_inserted_source():
    """One of the two parts was found. Removing the other one needs no insertion, whatever the random order is."""
    half = {**written(4, {"1": [A], "2": [B]}, ["p1", A, "p2", "p3"]), "sources": {"1": A, "2": B}}
    for seed in range(10):
        [example] = [e for e in build_examples([half], [], seed) if e["label"] == "partial"]
        assert example["inserted"] == 0 and A in example["passages"]


def test_an_inserted_passage_does_not_give_the_label_away():
    """Without decoys, only examples with evidence would hold a passage that the search did not find."""
    passages = ["p1", "p2", "p3", "p4", "p5", "p6"]
    sources, decoys = {"1": f"a {A}", "2": f"b {B}"}, {"1": "decoy 1", "2": "decoy 2"}
    missed = {**written(6, {"1": [A], "2": [B]}, passages), "sources": sources, "decoys": decoys}
    by = {e["label"]: e for e in build_examples([missed], [], seed=0)}
    assert set(by) == set(LABELS)
    for example in by.values():
        assert len(set(example["passages"]) - set(passages)) == 2 and len(example["passages"]) == 5
        assert example["inserted"] + example["decoys"] == 2
    found = {**written(7, {"1": [A]}, [A, *passages]), "sources": {"1": A}, "decoys": {"1": "decoy 1"}}
    assert all(e["decoys"] == 0 for e in build_examples([found], [], seed=0)), "the search found it, so nothing is inserted"


def test_a_decoy_comes_from_the_same_document_and_side_but_holds_no_evidence():
    works = [[{"id": str(n), "doc": "d" if n < 6 else "x", "side": "train" if n % 2 else "validation", "text": f"t{n}"}] for n in range(12)]
    quotes = {"1": ["t3"]}
    decoys = {data.choose_decoys(works[1], quotes, works, seed)["1"] for seed in range(30)}
    assert decoys == {"t5"}, "not itself, not the quote, not another document, not the other side"


def test_a_source_that_gives_the_other_part_away_is_not_inserted():
    both = {**written(5, {"1": [A], "2": [B]}, ["p1", "p2"]), "sources": {"1": f"{A} {B}", "2": f"{A} {B}"}}
    assert "partial" not in {e["label"] for e in build_examples([both], [], seed=0)}


def test_a_passage_that_says_the_same_in_other_words_does_not_stay_as_insufficient():
    twin = "Identify, Protect, Detect, Respond, and Recover are the five functions of the framework core."
    [example] = [e for e in build_examples([written(1, {1: [A]}, [A, twin, "p1", "p2"])], [], seed=0) if e["label"] == "insufficient"]
    assert twin not in example["passages"]


def test_held_out_passages_are_removed_from_the_training_inputs():
    quote = "Evidence that belongs to an evaluation question."
    examples = build_examples([written(1, {1: [A]}, [f"so: {quote}", A, "p1", "p2"])], forbidden=[quote], seed=0)
    assert examples and not any(quote in passage for e in examples for passage in e["passages"])


def test_the_leak_check_finds_questions_paraphrases_and_passages():
    clean = {"id": "e1", "question": "What is a zero trust architecture?", "passages": ["p"]}
    evaluation = [{"id": "sf-001", "question": "How long may an authenticator secret be valid?"}]
    vectors = {"What is a zero trust architecture?": [1, 0], evaluation[0]["question"]: [0, 1], "For how long is a secret valid?": [0.1, 1]}
    embed = lambda texts: [vectors.get(text, [0, 1]) for text in texts]  # noqa: E731
    assert find_leaks([clean], evaluation, [A], embed) == []
    same = {**clean, "question": "how long may an authenticator  secret be valid?"}
    near = {**clean, "question": "For how long is a secret valid?"}
    passage = {**clean, "passages": [f"x {A}"]}
    assert [len(find_leaks([e], evaluation, [A], embed)) > 0 for e in (same, near, passage)] == [True] * 3


def examples_of(count):
    """Even questions have one part and two labels, odd ones have two parts and three labels."""
    return [
        {
            "id": f"{q}-{label}", "question_id": f"q{q}", "label": label, "question": f"Q{q}?", "passages": ["p"],
            "quotes": {"1": [A], "2": [B]} if q % 2 else {"1": [A]},
        }
        for q in range(count)
        for label in (LABELS if q % 2 else ("sufficient", "insufficient"))
    ]  # fmt: skip


def test_neighbouring_passages_are_on_the_same_side_and_pairs_never_mix_sides():
    """Passages next to each other often state the same fact, so they must not be split between training and validation."""
    parents = {doc: [f"{doc} passage {i} " + "text " * 80 for i in range(200)] for doc in ("one", "two")}
    sources = make_sources(parents, [], validation_share=0.2)
    assert sources == make_sources(parents, [], validation_share=0.2)
    sides = [s["side"] for s in sources if s["doc"] == "one"]
    assert 0.05 < sides.count("validation") / len(sides) < 0.4
    assert sum(x != y for x, y in zip(sides, sides[1:])) < 20, "whole blocks, not single passages"
    rng = random.Random(0)
    pairs = choose_pairs(sources, [[rng.random() for _ in range(8)] for _ in sources], count=100)
    assert len(pairs) == 100
    assert all(x["side"] == y["side"] and x["doc"] != y["doc"] for x, y in pairs)


def test_the_form_of_a_question_does_not_give_the_label_away():
    """In the first trial, 58 % of the two-part questions were `partial`. The model then called all of them partial."""
    chosen = balance(examples_of(300), double=40, single=30, seed=0)
    by_question = {}
    for example in chosen:
        by_question.setdefault((example["question_id"], len(example["quotes"])), []).append(example["label"])
    assert sum(parts == 2 for _, parts in by_question) == 40 and sum(parts == 1 for _, parts in by_question) == 30
    for (_, parts), labels in by_question.items():
        assert sorted(labels) == sorted(LABELS if parts == 2 else ("sufficient", "insufficient"))


def test_a_question_without_all_its_labels_is_left_out():
    examples = [e for e in examples_of(10) if e["id"] not in ("1-sufficient", "2-insufficient")]
    assert not {"q1", "q2"} & {e["question_id"] for e in balance(examples, double=10, single=10)}


def test_the_choice_of_questions_can_be_repeated():
    ids = [[e["id"] for e in balance(examples_of(300), double=40, single=30, seed=seed)] for seed in (0, 0, 1)]
    assert ids[0] == ids[1] != ids[2]


# --- everyday language ---


def test_a_rewritten_question_must_use_other_words_than_the_document():
    """In the first trial, the questions repeated the words of the document, and the model learned to compare words."""
    quotes = ["Recovering from them often takes weeks or months due to their breadth and complexity."]
    original = "How long does recovering often take due to breadth and complexity?"
    assert data.shared_words(original, quotes) > 0.5
    assert data.check_rewritten("After an attack, when can we work normally again?", original, quotes) is None
    assert "words" in data.check_rewritten("Do these often take weeks or months owing to breadth?", original, quotes)


def test_rewriting_continues_where_it_stopped_and_some_questions_keep_the_words_of_the_document(tmp_path):
    rows = [written(n, {"1": [A]}, []) | {"question": f"What are the five functions called in case {n}?", "docs": ["d"]} for n in range(40)]
    asked = []

    def ask(prompt, attempt):
        asked.append(prompt)
        number = int(prompt.rsplit("in case ", 1)[1].split("?")[0])
        if number % 2 and attempt < 2:
            return "Identify?"
        return "I\u2019m new here. Which main jobs does the whole thing consist of?" if number % 4 else "Identify?"

    file = tmp_path / "rewritten.jsonl"
    half = data.rewrite_questions(rows[:20], file, ask, lambda *a, **k: None)
    done = data.rewrite_questions(rows, file, ask, lambda *a, **k: None)
    assert len(half) == 20 and len(done) == 40 and len({prompt for prompt in asked}) == 40
    assert max(asked.count(prompt) for prompt in asked) == data.ATTEMPTS
    assert sum(row["rejected"] is None for row in done) == 30
    assert "I'm new" in done[1]["question"]
    final = data.final_questions(rows, done)
    changed = [row for row in final if row["id"].endswith("-everyday")]
    assert len(final) == 40 and 10 <= len(changed) < sum(row["rejected"] is None for row in done)
    assert all(row["quotes"] == {"1": [A]} and row["source_id"] in {r["id"] for r in rows} for row in final)
    assert final == data.final_questions(rows, done)


def test_a_question_that_lost_its_meaning_keeps_the_original_words():
    """Its label belongs to the original question. If half of it is gone, the label is wrong."""
    rows = [
        {"id": "good", "question": "g", "original": "g0", "rejected": None},
        {"id": "lost", "question": "l", "original": "l0", "rejected": None},
        {"id": "never", "question": "l", "original": "l0", "rejected": "not a clear question"},
    ]
    vectors = {"g": [1, 0.5], "g0": [1, 0], "l": [0.3, 1], "l0": [1, 0]}
    result = data.reject_drifted(rows, lambda texts: [vectors[text] for text in texts])
    assert [row["rejected"] for row in result] == [None, "lost a part of the meaning", "not a clear question"]
    assert rows[1]["rejected"] is None, "the saved rows stay as they are"


def test_a_rewritten_question_must_stay_the_same_question():
    original = "What does NIST SP 800-63B-4 say about the length of passwords?"
    quotes = ["Verifiers SHALL require single-factor passwords to be a minimum of 15 characters in length."]
    assert data.check_rewritten("How long must my login secret be by SP 800-63B-4?", original, quotes) is None
    assert "publication" in data.check_rewritten("How long must my login secret be by SP 800-63B-3?", original, quotes)
    assert "publication" in data.check_rewritten("How long must my login secret be at least?", original, quotes)
    assert data.check_rewritten(original.replace("What does", "So what does"), original, []) == "is almost unchanged"
    long = "How does the NIST Cybersecurity Framework (CSF) 2.0 describe governance duties?"
    assert data.check_rewritten("Who is in charge of what, going by the NIST CSF 2.0?", long, quotes) is None
    assert "number" in data.check_rewritten("Is it true that 15 is the smallest size allowed by SP 800-63B-4?", original, quotes)
    assert "clear" in data.check_rewritten("Tell me the size.", original, quotes)


def test_the_fingerprint_changes_with_the_data():
    first = examples_of(4)
    assert dataset_hash(first) == dataset_hash([dict(e) for e in first])
    assert dataset_hash(first) != dataset_hash([{**first[0], "label": "partial"}, *first[1:]])


def test_the_writer_model_cannot_add_a_question_twice(tmp_path):
    """Writing takes more than an hour, so a stopped run must continue where it was."""
    file, calls = tmp_path / "questions.jsonl", []

    def ask(prompt, fields):
        calls.append(prompt)
        return {"question": "Which five functions does the framework have?", "quote": A}

    sources = [{"id": f"s{i}", "doc": "doc", "text": f"{A} number {i}", "side": "train"} for i in range(3)]
    log = []
    data.write_questions(sources[:2], [], file, ask, step=lambda n, **v: log.append(n))
    data.write_questions(sources, [], file, ask, step=lambda n, **v: log.append(n))
    assert len(calls) == 3 and len(data.read_jsonl(file)) == 3 and log == [1, 2, 3]


def test_a_garbled_publication_number_is_repaired_only_from_the_passage():
    """The writer model sometimes wrote 'SP 80.171' or 'SP 8:63B'."""
    passages = ["[Document: NIST SP 800-171 Rev. 3: Protecting ...]\ntext", "NIST SP 800-63B-4"]
    assert data.repair_numbers("What does NIST SP 80.171 Rev. 3 say?", passages) == "What does NIST SP 800-171 Rev. 3 say?"
    assert data.repair_numbers("What does SP 8:63B say?", passages) == "What does SP 800-63B say?"
    assert data.repair_numbers("What does SP 800-171 say?", passages) == "What does SP 800-171 say?"
    assert data.repair_numbers("What does SP 80.999 say?", passages) is None, "not in the passages, so it cannot be repaired"


def test_a_joined_quote_is_cut_to_the_part_that_is_really_there():
    passage = "a. Define acceptable mobile code and mobile code technologies.\nb. Authorize, monitor, and control the use of mobile code."
    joined = "Define acceptable mobile code and mobile code technologies. Authorize, monitor, and control the use of mobile code."
    quote = data.exact_quote(passage, joined)
    assert quote and data._contains(passage, quote) and len(quote.split()) >= 8
    assert data.exact_quote(passage, "Mobile code must never be used by anybody in the whole organization.") is None
    assert data.exact_quote(passage, "Authorize, monitor, and control the use of mobile code.") == (
        "Authorize, monitor, and control the use of mobile code."
    )


def test_lists_of_references_are_not_a_source():
    text = "[Document: X | Source: y | Section: REFERENCES]\n" + "Source Controls: AC-17, AC-18. " * 20
    short = "[Document: " + "X" * 400 + " | Section: One]\nToo short."
    assert make_sources({"doc": [text, short]}, []) == []
