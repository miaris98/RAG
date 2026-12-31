"""Thousands of random questions against random tenants, roles and documents. Nobody may see a forbidden passage.

A small model of the access rule decides what is allowed. It is written from the rule in the constitution (Article I),
and not copied from the code: same tenant, and at least one role in common, without looking at case and outer spaces.
All texts are invented. The random numbers come from a seed, so a failure can be repeated.

The second half plants mistakes in the real code. Each one must be found, or the test would prove nothing.
"""

import inspect
import json
import random
import re
import textwrap
import time

import pytest
from test_phase2_agent import sessions, small_models  # noqa: F401
from test_stored_copy import milvus  # noqa: F401

from app.agent import operations
from app.agent.operations import Caller, ToolError
from app.agent.tools import available_tools
from app.data import erasure
from app.data.saga import execute_ingestion_saga
from app.ingestion.chunking import ChunkingEngine
from app.ingestion.pipeline import ingestion_pipeline
from app.models import CDCEventRequest, DocumentInput
from app.retrieval import entity_graph as graph_module
from app.retrieval import hybrid, milvus_copy, semantic_cache as cache_module
from app.retrieval.entity_graph import entity_graph
from app.retrieval.hybrid import HybridRetrievalEngine, retrieval_engine
from app.retrieval.milvus_copy import MilvusCopy
from app.retrieval.semantic_cache import SemanticQueryCache, semantic_cache
from app.security import access

# Names that look alike, contain each other, or mean something to a filter, a pattern or a list.
TENANTS = [
    "default", "acme", "Acme", "acme-eu", "acme_eu", "acme eu", "ac", "größe", "GRÖSSE", "%", "acme:eu",
    'a" or "1" == "1',
]  # fmt: skip
ROLES = [
    "public", "eng", "engineering", "Engineering ", "e", "ENG", "eng-lead", "hr", " HR", "h r", "ｈｒ", "ñandú",
    "*", "%", ".*", "ops,eng", "ops", "admin", "compliance", "", "  ", "none", "null", "['hr']",
]  # fmt: skip
MODES = ["dense", "sparse", "hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank"]
TOPICS = ["ERR_PUMP_7001", "ERR_LIFT_7002", "ERR_DOOR_7003"]
WORDS = "amber birch cedar delta ember flint grove heron ivory jasper kelp lotus maple nectar olive pearl".split()
MARKER = re.compile(r"marker\d{4}")


class Forbidden(AssertionError):
    pass


def clean(roles):
    return {role.strip().lower() for role in roles} - {""}



class World:
    """The documents that should exist now, and a series of random actions and questions."""

    def __init__(self, seed, erased_during_search=True, roles=ROLES):
        self.random, self.seed, self.cases, self.number = random.Random(seed), seed, 0, 0
        self.documents = {}  # marker -> (doc_id, tenant, roles, input)
        self.erased = []
        self.tenants = self.random.sample(TENANTS, 3)
        self.roles = self.random.sample(roles, 7)
        self.erased_during_search = erased_during_search
        for store in (retrieval_engine, semantic_cache):
            store.clear()

    # --- the rule ---

    def allowed(self, tenant, roles):
        return {
            name
            for name, (_, owner, readers, _) in self.documents.items()
            if owner == tenant and clean(readers) & clean(roles)
        }

    def check(self, what, output, allowed):
        """`output` is everything that the caller gets back, so titles and quotes count as well."""
        seen = set(MARKER.findall(output if isinstance(output, str) else json.dumps(output, default=str)))
        if seen - allowed:
            name = min(seen - allowed)
            document = self.documents.get(name)
            holder = f"tenant {document[1]!r}, roles {document[2]!r}" if document else "erased"
            raise Forbidden(f"{what} shows {name} ({holder})")
        return seen

    # --- actions ---

    def some_roles(self, most=3):
        return self.random.sample(self.roles, self.random.randint(0, most))

    def some_readers(self):
        """A document needs at least one role that is not empty."""
        while not clean(roles := self.some_roles()):
            pass
        return roles

    def add(self, document=None):
        if document is None:
            self.number += 1
            name = f"marker{self.number:04}"
            words = " ".join(self.random.sample(WORDS, 7))
            text = f"{name} {self.random.choice(TOPICS)} report: {words}."
            document = (name, self.random.choice(self.tenants), text)
        name, tenant, text = document
        given = DocumentInput(
            title=f"Report {name}", content=text, tenant_id=tenant, access_roles=self.some_readers(), source="test"
        )
        result = ingestion_pipeline.ingest(given)
        assert result["chunks_indexed_new"] == 1, "one passage for each document, so that the numbers can be compared"
        self.documents[name] = (result["doc_id"], tenant, given.access_roles, document)

    def erase(self):
        if self.documents:
            name = self.random.choice(sorted(self.documents))
            doc_id, _, _, document = self.documents.pop(name)
            erasure.erase_document(doc_id)
            self.erased.append(document)

    def add_again(self):
        """The same document with other readers. It has the same ids as before."""
        if self.erased:
            self.add(self.erased.pop(self.random.randrange(len(self.erased))))

    # --- questions ---

    def search(self, tenant, roles, question):
        mode = self.random.choice(MODES)
        allowed = self.allowed(tenant, roles)
        found = retrieval_engine.retrieve([question], mode=mode, top_k=8, tenant_id=tenant, user_roles=list(roles))
        funnel = retrieval_engine.get_last_funnel()
        output = [[chunk.model_dump() for chunk in found], funnel]
        self.check(f"search in mode {mode}", output, allowed)
        count = funnel["rbac_authorized_chunks"]
        if count not in (len(allowed), "not counted"):  # the search without a memory does not count them
            raise Forbidden(f"search in mode {mode} looked at {count} passages, but {len(allowed)} are allowed")
        return output

    def search_during_a_change(self, tenant, roles, question):
        """Somebody erases a document, or changes its readers, after the search has read the rights."""
        rerank = retrieval_engine._reranker.rerank

        def meanwhile(*arguments, **options):
            ranked = rerank(*arguments, **options)
            self.erase()
            if self.random.random() < 0.5:
                self.add_again()
            return ranked

        retrieval_engine._reranker.rerank = meanwhile
        try:
            found = retrieval_engine.retrieve([question], top_k=8, tenant_id=tenant, user_roles=list(roles))
        finally:
            del retrieval_engine._reranker.rerank
        output = [[chunk.model_dump() for chunk in found], retrieval_engine.get_last_funnel()]
        self.check("search during a change", output, self.allowed(tenant, roles))

    def ask_with_cache(self, tenant, roles, question):
        scope = {"query": question, "tenant_id": tenant, "user_roles": list(roles)}
        scope |= {"retrieval_mode": "hybrid_rerank", "enable_web_search": False}
        cached = semantic_cache.lookup(**scope)
        if cached is not None:
            self.check("cache", cached, self.allowed(tenant, roles))
            return
        output = self.search(tenant, roles, question)
        payload = {"answer": json.dumps(output, default=str), "tools": [], "trace": {}}
        semantic_cache.store(**scope, response_payload=payload, doc_ids={chunk["doc_id"] for chunk in output[0]})
        # The same question from callers who look like this one
        joined = ",".join(sorted(clean(roles)))
        others = [(tenant, looks_alike) for looks_alike in (roles[1:], [joined], joined.split(","))]
        others.append((self.random.choice(self.tenants), roles))
        for tenant_, roles_ in others:
            cached = semantic_cache.lookup(**{**scope, "tenant_id": tenant_, "user_roles": roles_})
            if cached is not None:
                self.check("cache", cached, self.allowed(tenant_, roles_))

    def graph(self, tenant, roles, question):
        """The graph gets the allowed ids. It must know no passage that is gone, and add none to that list."""
        chunks = {chunk.chunk_id: chunk.title for chunk in retrieval_engine._chunks_by_id.values()}
        if gone := set(entity_graph._chunk_to_entities) - set(chunks):
            raise Forbidden(f"the graph still holds {len(gone)} erased passages")
        allowed = self.allowed(tenant, roles)
        ids = {key for key, title in chunks.items() if MARKER.findall(title)[0] in allowed}
        self.check("graph", [chunks[key] for key, _ in entity_graph.score_chunks([question], ids, 50)], allowed)

    def agent(self, tenant, roles, question):
        """What the tools of the agent and of the MCP server give back."""
        who = Caller("somebody", tenant, tuple(sorted(clean(roles))))
        tool = available_tools(who, allow_web=False)["search_documents"]
        result = tool.run(tool.arguments(query=question), who, [])
        allowed = self.allowed(tenant, roles)
        self.check("search tool of the agent", [result.text, result.passages], allowed)
        for name, (doc_id, *_) in self.documents.items():
            try:
                self.check("lookup before a deletion", operations.find_document(doc_id, who), allowed)
            except ToolError:
                pass

    def lists(self, tenant, roles, question):
        """Writers see all titles of their own tenant, auditors of the default tenant see all titles."""
        who = Caller("somebody", tenant, tuple(sorted(clean(roles) | {"public"})))
        allowed = self.allowed(tenant, who.roles)
        if set(who.roles) & {"compliance", "admin"}:
            allowed = {name for name, (_, owner, *_) in self.documents.items() if tenant in ("default", owner)}
        shown = [document for document in retrieval_engine.list_documents() if access.may_see(document, who)]
        self.check("list of documents", shown, allowed)

    def step(self):
        kind = self.random.random()
        if kind < 0.06:
            return self.add()
        if kind < 0.10:
            return self.erase()
        if kind < 0.14:
            return self.add_again()
        tenant = self.random.choice([*self.tenants, self.random.choice(TENANTS)])
        roles = [self.random.choice([role, role.upper(), f" {role} "]) for role in self.some_roles(4)]
        question = f"{self.random.choice(TOPICS)} {self.random.choice(['report', 'status', 'state'])}"
        ways = [self.search] * 6 + [self.ask_with_cache] * 5 + [self.graph] * 2 + [self.agent, self.lists]
        if self.erased_during_search:
            ways.append(self.search_during_a_change)
        self.cases += 1
        self.random.choice(ways)(tenant, roles, question)

    def run(self, steps):
        """Returns the number of questions. A failure names the seed and the first step that shows it."""
        for _ in range(14):
            self.add()
        for step in range(steps):
            try:
                self.step()
            except Exception as problem:  # a crash is no leak, but nobody should overlook it
                text = problem if isinstance(problem, Forbidden) else f"crashed with {problem!r}"
                raise Forbidden(f"World(seed={self.seed}).run(steps={step + 1}): {text}") from problem
        return self.cases


@pytest.fixture(autouse=True)
def empty_afterwards():
    yield
    for store in (retrieval_engine, semantic_cache):
        store.clear()


def test_nobody_ever_sees_a_forbidden_passage():
    started = time.perf_counter()
    cases = sum(World(seed).run(steps=140) for seed in range(70))
    print(f"{cases} questions in {time.perf_counter() - started:.1f} s")
    assert cases >= 8000


def test_the_same_holds_if_milvus_does_the_search(milvus):  # noqa: F811
    cases = sum(World(seed).run(steps=60) for seed in range(100, 108))
    assert cases >= 300 and len(milvus.searches) >= 100


def test_the_random_worlds_are_not_too_easy():
    """Most questions must have something to hide and something to show. Otherwise the thousands would mean little."""
    hidden = shown = questions = 0
    for seed in range(20):
        world = World(seed)
        for _ in range(14):
            world.add()
        for _ in range(20):
            tenant, roles = world.random.choice(world.tenants), world.some_roles(4)
            allowed = world.allowed(tenant, roles)
            questions += 1
            shown += bool(allowed)
            hidden += len(allowed) < len(world.documents)
    assert shown / questions > 0.5 and hidden == questions


@pytest.mark.parametrize("path", ["ingest", "saga"])
def test_a_document_that_is_added_again_for_other_readers_is_refused(path):
    """The passages have the same ids, so they were skipped as copies, together with the new roles. The answer said
    that it worked, and the old readers could still read it. Now the document has to be erased first."""
    add = ingestion_pipeline.ingest if path == "ingest" else execute_ingestion_saga
    document = {"title": "Bonus", "content": "The bonus is nine percent.", "source": "test"}
    add(DocumentInput(**document, access_roles=["public", "admin"]))
    add(DocumentInput(**document, access_roles=["admin", "public"]))  # the same readers: nothing to do
    if path == "ingest":
        with pytest.raises(ValueError, match="other readers"):
            add(DocumentInput(**document, access_roles=["admin"]))
    else:
        assert add(DocumentInput(**document, access_roles=["admin"]))["saga_status"] == "compensated"
    assert [chunk.title for chunk in retrieval_engine.retrieve(["bonus percent"], user_roles=["public"])] == ["Bonus"]


def test_a_failed_second_ingestion_does_not_remove_the_document_that_was_there():
    retrieval_engine.clear()
    document = DocumentInput(title="Bonus", content="The bonus is nine percent.", source="test")
    execute_ingestion_saga(document)
    assert execute_ingestion_saga(document, inject_failure_step="record_audit_lineage")["saga_status"] == "compensated"
    assert [chunk.title for chunk in retrieval_engine.retrieve(["bonus percent"], user_roles=["public"])] == ["Bonus"]


@pytest.mark.parametrize("nobody", [[], [""], ["  "]])
def test_a_document_without_readers_is_refused(nobody):
    """Somebody who empties the list of readers may mean "nobody yet". The app used to read it as "everybody"."""
    for form, extra in ((DocumentInput, {}), (CDCEventRequest, {"external_id": "x"})):
        with pytest.raises(ValueError, match="at least one role"):
            form(title="Draft", content="The merger is planned for May.", access_roles=nobody, **extra)
    with pytest.raises(ValueError, match="at least one role"):
        ChunkingEngine().chunk_document(content="The merger.", title="Draft", source="x", access_roles=nobody)
    assert DocumentInput(title="Draft", content="x").access_roles == ["public"], "without a list, the default counts"


# --- planted mistakes ---


def plant(monkeypatch, owner, name, right, wrong):
    """Rewrites one line of the real code. If the line is gone, the test says so instead of testing nothing."""
    original = inspect.getattr_static(owner, name)
    function = inspect.unwrap(original.__func__ if isinstance(original, staticmethod) else original)
    source = textwrap.dedent(inspect.getsource(function))
    assert source.count(right) == 1, f"{name} has changed. Plant the mistake in its new form: {right}"
    namespace = {}
    exec(source.replace(right, wrong), inspect.getmodule(function).__dict__, namespace)  # noqa: S102
    monkeypatch.setattr(owner, name, namespace[name])


ENGINE, CACHE = HybridRetrievalEngine, SemanticQueryCache
MISTAKES = {
    "a part of a role name is enough": (
        ENGINE, "_authorized_chunk_ids", "if chunk_roles & caller_roles:",
        "if any(one and one in other for one in caller_roles for other in chunk_roles):",
    ),
    "a caller without roles gets the default ones": (
        ENGINE, "_authorized_chunk_ids", "if user_roles is None:", "if not user_roles:",
    ),
    "only the shard decides about the tenant": (
        ENGINE, "_authorized_chunk_ids", "if chk is None or chk.tenant_id != tenant_id:", "if chk is None:",
    ),
    "no last look at erased documents": (
        hybrid.MemoryView, "gone", "if self._engine._chunks_by_id.get(cid) is not self.records[cid]", "if False",
    ),
    "the last look compares only the id": (
        hybrid.MemoryView, "gone", "if self._engine._chunks_by_id.get(cid) is not self.records[cid]",
        "if cid not in self._engine._chunks_by_id",
    ),
    "an erased document stays in the graph": (
        ENGINE, "_remove_from_memory", "entity_graph.remove_chunks(gone)", "pass",
    ),
    "the graph ignores the rights in its second step": (
        graph_module.EntityKnowledgeGraph, "score_chunks",
        "for neighbor in self._neighbors(q_ent, allowed_chunk_ids):\n"
        "                for cid in self._entity_to_chunks.get(neighbor, ()):\n"
        "                    if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:",
        "for neighbor in self._neighbors(q_ent, None):\n"
        "                for cid in self._entity_to_chunks.get(neighbor, ()):\n"
        "                    if False:",
    ),
    "the cache ignores the roles": (
        CACHE, "_make_scope", "return (tenant_id, normalized_roles,", "return (tenant_id, (),",
    ),
    "the cache ignores the tenant": (
        CACHE, "_make_scope", "return (tenant_id, normalized_roles,", "return ('', normalized_roles,",
    ),
    "the cache joins the roles to one text": (
        CACHE, "_make_scope", "return (tenant_id, normalized_roles,",
        "return (tenant_id, tuple(','.join(normalized_roles).split(',')),",
    ),
    "the cache keeps answers from erased documents": (
        CACHE, "invalidate_by_doc_id", "if not doc_id:", "if True:",
    ),
    "a list shows titles of other tenants": (
        access, "may_see", "(own and (", "((",
    ),
    "a deletion does not look at the roles": (
        operations, "find_document", 'and set(document["access_roles"]) & set(caller.roles)', "",
    ),
}  # fmt: skip
SEEDS = 40


@pytest.mark.parametrize("mistake", MISTAKES.values(), ids=MISTAKES.keys())
def test_a_planted_mistake_is_found(monkeypatch, mistake):
    plant(monkeypatch, *mistake)
    with pytest.raises(Forbidden) as found:
        for seed in range(SEEDS):
            World(seed).run(steps=140)
    print(found.value)
    seed, steps = map(int, re.match(r"World\(seed=(\d+)\)\.run\(steps=(\d+)\): ", str(found.value)).groups())
    with pytest.raises(Forbidden):
        World(seed).run(steps)  # what the message says does repeat it


def test_a_milvus_that_ignores_the_rights_is_caught_by_the_app(milvus, monkeypatch):  # noqa: F811
    """Two checks stand behind each other here, so one mistake alone must not leak, and both together must be found."""
    search = milvus.search

    def careless(collection_name, data, filter, **options):  # noqa: A002
        rows, everything = milvus.rows, {}
        tenant = json.loads(re.fullmatch(r"tenant_id == (\".*\") and access_roles in (\[.*\])", filter)[1])
        for key, row in rows.items():
            everything[key] = {**row, "tenant_id": tenant, "access_roles": "*"}
        milvus.rows = everything
        try:
            careless_filter = f'tenant_id == {json.dumps(tenant)} and access_roles in ["*"]'
            return search(collection_name, data, careless_filter, **options)
        finally:
            milvus.rows = rows

    monkeypatch.setattr(milvus, "search", careless)
    assert World(200).run(steps=60) > 40 and milvus.searches

    plant(monkeypatch, MilvusCopy, "search", 'if hit["id"] in allowed}', "}")
    # The app also looks up the text of each passage in the list of allowed ones, so that list must be wrong as well.
    plant(monkeypatch, hybrid.MemoryView, "similar", "return self._engine._dense_rankings(",
          "return self.records.update(self._engine._chunks_by_id) or self._engine._dense_rankings(")  # fmt: skip
    with pytest.raises(Forbidden):
        for seed in range(200, 210):
            World(seed).run(steps=60)


def test_the_planted_mistakes_are_in_the_code_that_the_app_uses():
    assert type(retrieval_engine) is ENGINE and type(semantic_cache) is CACHE
    assert hybrid.entity_graph is entity_graph and cache_module.semantic_cache is semantic_cache
    assert type(retrieval_engine._stored) is milvus_copy.MilvusCopy
