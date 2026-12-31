"""Resilient RabbitMQ worker and job orchestration with automatic local thread fallback."""

import json
import threading
import time
import uuid
from typing import Any, Dict, Optional, Sequence

try:
    import pika
except ImportError:
    pika = None  # type: ignore[assignment]

from app.agent.graph import execute_rag_pipeline
from app.agent.sessions import person_key
from app.config import settings
from app.data import kept_texts
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput, QueryInput
from app.shared_state import Shelf, StateDown


# If there are too many, whoever has the most jobs loses the oldest one
JOBS = Shelf("jobs", most=5000, fair=True)


def _new_job(job_id: str, owner: Any, **more: Any) -> None:
    job = {"job_id": job_id, "status": "queued", "result": None, **more, "created_at": time.time(), "owner": list(owner) if owner else None}
    JOBS.put(job_id, job, person=person_key(*owner) if owner else "")


def process_rag_job(query_payload: Dict[str, Any], job_id: str) -> None:
    """Executes the LangGraph CRAG + Self-RAG pipeline for a queued job and updates JOBS[job_id]."""
    print(f"[Worker] Processing Job {job_id}...")
    JOBS.change(job_id, lambda job: job.update(status="processing", started_at=time.time()), start={})

    try:
        # Support both legacy {"prompt": "..."} payloads and full QueryInput payloads
        if "text" not in query_payload and "prompt" in query_payload:
            query_payload = {**query_payload, "text": query_payload["prompt"]}

        query_input = QueryInput(**query_payload)
        output = execute_rag_pipeline(query_input)

        done = {
            "status": "completed",
            "result": output["answer"],
            "tools": output["tools"],
            "trace": output["trace"],
            "completed_at": time.time(),
        }
        documents = kept_texts.documents_behind(output["trace"])
        JOBS.change(job_id, lambda job: job.update(done), documents=documents.values())
        kept_texts.check(documents, query_input.as_of, query_input.tenant_id, query_input.user_roles)
        print(f"[Worker] Job {job_id} Completed. Tools: {output['tools']}")
    except Exception as exc:
        failed = {"status": "failed", "result": str(exc), "tools": [], "trace": None, "completed_at": time.time()}
        JOBS.change(job_id, lambda job: job.update(failed))
        print(f"[Worker] Job {job_id} Failed: {exc}")


def enqueue_rag_job(query_input: QueryInput, owner: Any = None) -> Dict[str, Any]:
    """Publishes a RAG query job to RabbitMQ, or falls back to a background thread if broker is offline."""
    job_id = str(uuid.uuid4())
    payload = {**query_input.model_dump(mode="json"), "job_id": job_id}

    _new_job(job_id, owner, tools=[], trace=None)

    try:
        if pika is None:
            raise RuntimeError("pika not installed in local host Python")
        params = pika.ConnectionParameters(
            host=settings.rabbitmq_host,
            port=settings.rabbitmq_port,
            connection_attempts=1,
            socket_timeout=2.0,
        )
        connection = pika.BlockingConnection(params)
        channel = connection.channel()
        channel.queue_declare(queue=settings.rabbitmq_queue)
        channel.basic_publish(
            exchange="",
            routing_key=settings.rabbitmq_queue,
            body=json.dumps(payload),
            properties=pika.BasicProperties(delivery_mode=2),
        )
        connection.close()
        return {"job_id": job_id, "status": "queued", "broker": "rabbitmq"}
    except Exception as exc:
        if settings.async_fallback_on_broker_down:
            print(f"[Worker] RabbitMQ unreachable ({exc}); executing job {job_id} via local async thread.")
            t = threading.Thread(target=process_rag_job, args=(payload, job_id), daemon=True)
            t.start()
            return {"job_id": job_id, "status": "queued", "broker": "in_process_thread_fallback"}
        raise RuntimeError(f"RabbitMQ unavailable: {exc}") from exc


def process_ingestion_job(doc_payload: Dict[str, Any], job_id: str, added_by: Sequence[str] = ("public",)) -> None:
    """Executes asynchronous document chunking, guardrail sanitization, and indexing."""
    JOBS.change(job_id, lambda job: job.update(status="processing", started_at=time.time()))
    try:
        doc_input = DocumentInput(**doc_payload)
        res = ingestion_pipeline.ingest(doc_input, added_by=added_by)
        JOBS.change(job_id, lambda job: job.update(status="completed", result=res, completed_at=time.time()))
    except Exception as exc:
        why = str(exc)
        JOBS.change(job_id, lambda job: job.update(status="failed", result=why, completed_at=time.time()))


def enqueue_ingestion_job(
    doc_input: DocumentInput, owner: Any = None, added_by: Sequence[str] = ("public",)
) -> Dict[str, Any]:
    """Queues an async document ingestion job (RabbitMQ or local thread fallback)."""
    job_id = str(uuid.uuid4())
    payload = doc_input.model_dump()
    _new_job(job_id, owner)

    t = threading.Thread(target=process_ingestion_job, args=(payload, job_id, added_by), daemon=True)
    t.start()
    return {"job_id": job_id, "status": "queued", "broker": "async_ingestion_worker"}


def get_job_state(job_id: str, owner: Any = None) -> Optional[Dict[str, Any]]:
    """The state of a job, for the caller who started it. The answer may quote documents that others may not read."""
    job = JOBS.get(job_id)
    if job is None or job.get("owner") != (list(owner) if owner else None):
        return None
    return {key: value for key, value in job.items() if key != "owner"}


def forget_document(doc_id: str) -> int:
    """Deletes the answers that used this document. Their owners see why the answer is gone."""
    gone = {"status": "failed", "result": "A document behind this answer was erased, so the answer is gone.", "trace": None}
    jobs = JOBS.quoting(doc_id)
    return sum(JOBS.change(job_id, lambda job: job.update(gone), emptied=True) is not None for job_id in jobs)


def forget_person(tenant_id: str, subject: str) -> int:
    return JOBS.delete(JOBS.of(person_key(tenant_id, subject)))


kept_texts.register("jobs", forget_document, forget_person)


def consume_messages_forever() -> None:
    """Long-running daemon loop consuming RAG jobs from RabbitMQ."""
    if pika is None:
        print(" [*] RabbitMQ client (pika) not installed on host; using local async thread worker.")
        return
    print(" [*] RabbitMQ Worker thread started...")
    while True:
        try:
            params = pika.ConnectionParameters(
                host=settings.rabbitmq_host,
                port=settings.rabbitmq_port,
                heartbeat=600,
            )

            def callback(ch, method, properties, body):
                data = json.loads(body)
                job_id = data.get("job_id")
                print(f" [x] Received Job from RabbitMQ: {job_id}")
                if job_id:
                    process_rag_job(data, job_id)
                ch.basic_ack(delivery_tag=method.delivery_tag)

            with pika.BlockingConnection(params) as connection:  # once it is closed, RabbitMQ sends an open job again
                channel = connection.channel()
                channel.queue_declare(queue=settings.rabbitmq_queue)
                channel.basic_qos(prefetch_count=1)
                channel.basic_consume(queue=settings.rabbitmq_queue, on_message_callback=callback)
                print(" [*] Worker: Connected to RabbitMQ and waiting for messages...")
                channel.start_consuming()
        except (pika.exceptions.AMQPConnectionError, StateDown):
            time.sleep(5)
        except Exception as exc:
            print(f" [!] Worker error: {exc}. Retrying in 5s...")
            time.sleep(5)


def start_background_worker() -> threading.Thread:
    """Spawns the RabbitMQ consumer daemon thread."""
    thread = threading.Thread(target=consume_messages_forever, daemon=True)
    thread.start()
    return thread
