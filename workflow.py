"""Stages 2 and 3: an event-driven workflow with validations and routing."""
import asyncio
import json
import os
from datetime import date

from llama_index.core import PromptTemplate, VectorStoreIndex, get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.program import LLMTextCompletionProgram
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import ToolMetadata
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone

from config import DATA_FILE, INDEX_NAME, NAMESPACE, get_embed_model, get_llm
from query_data import load_data, run_query
from schemas import StructuredQuery

MIN_SCORE = 0.2  # chunks less similar than this are ignored

ROUTES = [
    ToolMetadata(name="semantic", description="A question about a specific topic, such as how to install or which color was chosen."),
    ToolMetadata(name="structured", description="A full list of decisions, rules, warnings or changes; the latest guidance; or a time range such as last week."),
]

ANSWER_PROMPT = PromptTemplate(
    "Context from the md files of coding tools:\n{context_str}\n\n"
    "Answer using only the context. If the answer is not there, say so. "
    "Answer in the language of the question.\nQuestion: {query_str}\nAnswer:"
)


def build_retriever():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    store = PineconeVectorStore(pinecone_index=pc.Index(INDEX_NAME), namespace=NAMESPACE)
    index = VectorStoreIndex.from_vector_store(store, embed_model=get_embed_model("search_query"))
    return index.as_retriever(similarity_top_k=5)


def reply(answer, route, sources=()):
    return StopEvent(result={"answer": answer, "route": route, "sources": list(sources)})


# Events carry what the next step needs
class RouteEvent(Event):
    question: str


class SearchEvent(Event):
    query: str


class StructuredEvent(Event):
    question: str


class RephraseEvent(Event):
    query: str


class SynthesizeEvent(Event):
    nodes: list


class DataEvent(Event):
    rows: list


class RagWorkflow(Workflow):
    def __init__(self, retriever, llm=None, **kwargs):
        super().__init__(**kwargs)
        self.retriever = retriever
        self.llm = llm or get_llm()

    @step
    async def validate(self, ctx: Context, ev: StartEvent) -> RouteEvent | StopEvent:
        question = (ev.get("question") or "").strip()
        if not question:
            return reply("Please type a question.", "-")
        # State: needed by several steps, so it is not passed from event to event
        await ctx.store.set("question", question)
        await ctx.store.set("retried", False)
        return RouteEvent(question=question)

    @step
    async def route(self, ev: RouteEvent) -> SearchEvent | StructuredEvent:
        if not os.path.exists(DATA_FILE):  # missing data: only semantic search is possible
            return SearchEvent(query=ev.question)
        selector = LLMSingleSelector.from_defaults(llm=self.llm)
        choice = await asyncio.to_thread(selector.select, ROUTES, ev.question)
        if ROUTES[choice.ind].name == "structured":
            return StructuredEvent(question=ev.question)
        return SearchEvent(query=ev.question)

    @step
    async def search(self, ctx: Context, ev: SearchEvent) -> SynthesizeEvent | RephraseEvent | StopEvent:
        nodes = await asyncio.to_thread(self.retriever.retrieve, ev.query)
        nodes = SimilarityPostprocessor(similarity_cutoff=MIN_SCORE).postprocess_nodes(nodes)
        if nodes:
            return SynthesizeEvent(nodes=nodes)
        if not await ctx.store.get("retried"):
            return RephraseEvent(query=ev.query)
        return reply("I found nothing relevant in the files.", "semantic")

    @step
    async def rephrase(self, ctx: Context, ev: RephraseEvent) -> SearchEvent:
        """Low confidence: try once more with different wording."""
        await ctx.store.set("retried", True)
        prompt = PromptTemplate(
            "Rewrite this as a short English search query for software project documentation. "
            "Return only the query.\n{question}"
        )
        new_query = await asyncio.to_thread(self.llm.predict, prompt, question=ev.query)
        return SearchEvent(query=new_query.strip())

    @step
    async def query_structured(self, ev: StructuredEvent) -> DataEvent | SearchEvent:
        program = LLMTextCompletionProgram.from_defaults(
            output_cls=StructuredQuery,
            llm=self.llm,
            prompt_template_str="Today is {today}. Build a query for this question about "
            "a project's documentation.\nQuestion: {question}",
        )
        try:
            query = await asyncio.to_thread(program, today=date.today().isoformat(), question=ev.question)
            rows = run_query(load_data(DATA_FILE), query)
        except ValueError:  # the model or the file gave invalid JSON
            return SearchEvent(query=ev.question)
        # An empty result for a time range is a real answer, so it goes on as is
        if not rows and not query.since:
            return SearchEvent(query=ev.question)
        return DataEvent(rows=rows)

    @step
    async def synthesize(self, ctx: Context, ev: SynthesizeEvent) -> StopEvent:
        synthesizer = get_response_synthesizer(llm=self.llm, text_qa_template=ANSWER_PROMPT)
        question = await ctx.store.get("question")
        response = await asyncio.to_thread(synthesizer.synthesize, question, ev.nodes)
        sources = [
            f"{n.metadata['tool']} / {n.metadata['file_name']} / {n.metadata.get('title', '')} ({n.score:.3f})"
            for n in ev.nodes
        ]
        return reply(str(response), "semantic", sources)

    @step
    async def answer_from_data(self, ctx: Context, ev: DataEvent) -> StopEvent:
        if not ev.rows:
            return reply("No matching items in that time range.", "structured")
        prompt = PromptTemplate(
            "Items extracted from project documentation, newest first:\n{rows}\n\n"
            "Answer using only these items. Include every relevant one. If two conflict, "
            "the newer observed_at wins; say that they conflict. "
            "Answer in the language of the question.\nQuestion: {question}"
        )
        answer = await asyncio.to_thread(
            self.llm.predict,
            prompt,
            rows=json.dumps(ev.rows, ensure_ascii=False),
            question=await ctx.store.get("question"),
        )
        sources = sorted(
            {f"{r['source']['tool']} / {r['source']['file']} lines {r['source']['line_range']}" for r in ev.rows}
        )
        return reply(answer, "structured", sources)