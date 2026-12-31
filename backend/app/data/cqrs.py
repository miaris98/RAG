"""P4.3 CQRS Materialized Read Model Projection & Database-per-Service Ownership Contracts."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List

from app.shared_state import Shelf


DATABASE_PER_SERVICE_BOUNDARIES: List[Dict[str, Any]] = [
    {
        "service": "retrieval_service",
        "owned_datastore": "Milvus Vector DB + BM25 Lexical Index + Entity Knowledge Graph",
        "access_mode": "API-only via HybridRetrievalEngine / POST /ingest / POST /retrieve",
        "shared_db_forbidden": True,
    },
    {
        "service": "sql_opsbot_service",
        "owned_datastore": "Operational SQLite (service_inventory, active_incidents)",
        "access_mode": "Read-only SELECT API via GET /inventory/sql-status & POST /inventory/sql-query",
        "shared_db_forbidden": True,
    },
    {
        "service": "compliance_audit_service",
        "owned_datastore": "Append-only SHA-256 Hash-Chained Audit Ledger",
        "access_mode": "Append-only via TamperEvidentAuditLogger / GET /audit-logs & /compliance/audit-report",
        "shared_db_forbidden": True,
    },
    {
        "service": "feedback_service",
        "owned_datastore": "User Feedback Satisfaction Store",
        "access_mode": "API-only via POST /feedback & GET /feedback",
        "shared_db_forbidden": True,
    },
]


class CQRSReadProjection:
    """Read model updated by write commands (ingest, CDC, GDPR erasure)."""

    def __init__(self):
        self._docs = Shelf("documents")

    @staticmethod
    def _summary(docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_tenant: Dict[str, int] = {}
        by_role: Dict[str, int] = {}
        total_chunks = 0
        for doc in docs:
            t = doc["tenant_id"]
            by_tenant[t] = by_tenant.get(t, 0) + 1
            for role in doc["access_roles"]:
                by_role[role] = by_role.get(role, 0) + 1
            total_chunks += int(doc.get("chunk_count", 0))
        return {
            "total_documents": len(docs),
            "total_chunks": total_chunks,
            "documents_by_tenant": by_tenant,
            "documents_by_role": by_role,
            "documents": docs,
        }

    def project_document_upserted(
        self,
        doc_id: str,
        title: str,
        source: str,
        tenant_id: str,
        access_roles: List[str],
        chunk_count: int,
    ) -> None:
        if not doc_id:
            return
        document = {
            "doc_id": doc_id,
            "title": title,
            "source": source,
            "tenant_id": tenant_id,
            "access_roles": list(access_roles),
            "chunk_count": int(chunk_count),
            "projected_at": round(time.time(), 3),
        }
        self._docs.put(doc_id, document)

    def remove_document(self, doc_id: str) -> bool:
        return bool(self._docs.delete([doc_id]))

    def snapshot(self, visible: Callable[[Dict[str, Any]], bool] = lambda document: True) -> Dict[str, Any]:
        """The projection without a scan of the write stores. The lists and the counts cover only visible documents."""
        version, last_updated = self._docs.changes()
        documents = [doc for doc in reversed(self._docs.newest()) if visible(doc)]
        return {"projection_version": version, "last_projected_at": round(last_updated, 3), **self._summary(documents)}

    def clear(self) -> None:
        self._docs.clear()


cqrs_read_model = CQRSReadProjection()
