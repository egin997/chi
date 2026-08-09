from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from chimera.core.models import utc_now_iso
from chimera.relations.models import ALLOWED_ENTITY_TYPES, FUNCTIONAL_PREDICATES
from chimera.relations.producers import PRODUCERS
from chimera.vault.deduplication import sha256_bytes, sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

GRAPH_SCHEMA_VERSION = "chimera.graph_projection.v1"

ENTITY_TABLES = {
    "document": ("documents", "id"),
    "source": ("sources", "id"),
    "asset": ("assets", "id"),
    "chunk": ("chunks", "id"),
    "dataset": ("datasets", "id"),
    "vision_annotation": ("vision_annotations", "id"),
    "temporal_annotation": ("temporal_annotations", "id"),
}


@dataclass(frozen=True, slots=True)
class GraphAdmissionReport:
    admitted: bool
    relation_snapshot: str
    active_relation_count: int
    active_producers: tuple[str, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GraphBuildReport:
    graph_id: str
    relation_snapshot: str
    node_count: int
    edge_count: int
    graph_path: str
    reused: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GraphVerifyReport:
    graph_id: str
    valid: bool
    current: bool
    errors: tuple[str, ...]
    node_count: int
    edge_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GraphService:
    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    @staticmethod
    def _active_relations(database: SQLiteVault) -> list[dict[str, Any]]:
        rows = database.connection.execute(
            """
            SELECT a.id, a.subject_type, a.subject_id, a.predicate,
                   a.object_type, a.object_id, a.confidence,
                   COUNT(e.id) AS evidence_count,
                   GROUP_CONCAT(DISTINCT e.producer) AS producers
            FROM relation_assertions a
            JOIN relation_evidence e ON e.relation_id=a.id AND e.active=1
            WHERE a.active=1
            GROUP BY a.id
            ORDER BY a.subject_type, a.subject_id, a.predicate, a.object_type, a.object_id
            """
        ).fetchall()
        result=[]
        for row in rows:
            item=dict(row)
            item["producers"] = sorted(filter(None, str(item.pop("producers") or "").split(",")))
            result.append(item)
        return result

    @staticmethod
    def _relation_snapshot(relations: list[dict[str, Any]]) -> str:
        payload=[
            {
                "id": item["id"],
                "subject_type": item["subject_type"],
                "subject_id": item["subject_id"],
                "predicate": item["predicate"],
                "object_type": item["object_type"],
                "object_id": item["object_id"],
                "confidence": item["confidence"],
                "producers": item["producers"],
                "evidence_count": item["evidence_count"],
            }
            for item in relations
        ]
        return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    @staticmethod
    def _exists(database: SQLiteVault, entity_type: str, entity_id: str) -> bool:
        table, column = ENTITY_TABLES[entity_type]
        return database.connection.execute(
            f"SELECT 1 FROM {table} WHERE {column}=? LIMIT 1", (entity_id,)
        ).fetchone() is not None

    @staticmethod
    def _duplicate_cycles(relations: list[dict[str, Any]]) -> list[list[str]]:
        edges={
            str(item["subject_id"]): str(item["object_id"])
            for item in relations
            if item["predicate"] == "duplicate_of"
            and item["subject_type"] == "document"
            and item["object_type"] == "document"
        }
        cycles=[]; seen_global:set[str]=set()
        for start in sorted(edges):
            if start in seen_global: continue
            order=[]; positions={}; node=start
            while node in edges and node not in positions and node not in seen_global:
                positions[node]=len(order); order.append(node); node=edges[node]
            seen_global.update(order)
            if node in positions:
                cycles.append(order[positions[node]:] + [node])
        return cycles

    def admit(self) -> GraphAdmissionReport:
        errors=[]; warnings=[]
        with SQLiteVault(self.vault.config.database_path) as database:
            relations=self._active_relations(database)
            snapshot=self._relation_snapshot(relations)
            producers=sorted({producer for item in relations for producer in item["producers"]})
            missing=sorted(set(PRODUCERS)-set(producers))
            if missing:
                errors.append("Missing active relation producers: " + ", ".join(missing))
            for producer in sorted(PRODUCERS):
                row=database.connection.execute(
                    "SELECT status, relation_count FROM relation_runs WHERE producer=? ORDER BY updated_at DESC, id DESC LIMIT 1",
                    (producer,),
                ).fetchone()
                if row is None or str(row["status"]) != "completed":
                    errors.append(f"Producer has no completed latest run: {producer}")
                elif int(row["relation_count"]) <= 0:
                    errors.append(f"Producer emitted no relations: {producer}")
            if not relations:
                errors.append("No active relations are available")
            by_functional: dict[tuple[str,str,str], set[tuple[str,str]]] = {}
            for item in relations:
                st=str(item["subject_type"]); ot=str(item["object_type"])
                if st not in ALLOWED_ENTITY_TYPES or ot not in ALLOWED_ENTITY_TYPES:
                    errors.append(f"Unsupported endpoint type in relation {item['id']}")
                    continue
                if not self._exists(database, st, str(item["subject_id"])):
                    errors.append(f"Missing subject endpoint for relation {item['id']}")
                if not self._exists(database, ot, str(item["object_id"])):
                    errors.append(f"Missing object endpoint for relation {item['id']}")
                if item["predicate"] in FUNCTIONAL_PREDICATES:
                    key=(st,str(item["subject_id"]),str(item["predicate"]))
                    by_functional.setdefault(key,set()).add((ot,str(item["object_id"])))
                if int(item["evidence_count"]) <= 0:
                    errors.append(f"Active relation has no active evidence: {item['id']}")
            for key, objects in sorted(by_functional.items()):
                if len(objects)>1:
                    errors.append(f"Functional predicate conflict for {key[0]}:{key[1]} {key[2]}")
            for cycle in self._duplicate_cycles(relations):
                errors.append("duplicate_of cycle detected: " + " -> ".join(cycle))
            if len(producers) < 2:
                errors.append("At least two active relation producers are required")
            if not any(item["predicate"] == "duplicate_of" for item in relations):
                warnings.append("No accepted duplicate relation is active")
        return GraphAdmissionReport(
            admitted=not errors,
            relation_snapshot=snapshot,
            active_relation_count=len(relations),
            active_producers=tuple(producers),
            errors=tuple(dict.fromkeys(errors)),
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def _node_payload(self, database: SQLiteVault, entity_type: str, entity_id: str) -> dict[str, Any]:
        table, _ = ENTITY_TABLES[entity_type]
        if entity_type == "document":
            row=database.connection.execute("SELECT title, media_type, language, normalized_checksum FROM documents WHERE id=?",(entity_id,)).fetchone()
            data=dict(row) if row else {}
        elif entity_type == "source":
            row=database.connection.execute("SELECT kind, locator FROM sources WHERE id=?",(entity_id,)).fetchone(); data=dict(row) if row else {}
        elif entity_type == "asset":
            row=database.connection.execute("SELECT kind, media_type, checksum, size_bytes FROM assets WHERE id=?",(entity_id,)).fetchone(); data=dict(row) if row else {}
        else:
            row=database.connection.execute(f"SELECT * FROM {table} WHERE id=?",(entity_id,)).fetchone(); data=dict(row) if row else {}
            # Avoid embedding large or unstable payloads in the projection.
            data={k:v for k,v in data.items() if k in {"name","task","version","checksum","ordinal"}}
        return {"id": f"{entity_type}:{entity_id}", "entity_type": entity_type, "entity_id": entity_id, "properties": data}

    def graph_directory(self, graph_id: str) -> Path:
        return self.vault.config.derived_path / "graphs" / graph_id

    @staticmethod
    def _jsonl_bytes(records: list[dict[str, Any]]) -> bytes:
        return "".join(
            json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
            for item in records
        ).encode("utf-8")

    @classmethod
    def _write_jsonl(cls, path: Path, records: list[dict[str, Any]]) -> str:
        data = cls._jsonl_bytes(records)
        temporary=path.with_suffix(path.suffix+".tmp"); temporary.write_bytes(data); temporary.replace(path)
        return sha256_bytes(data)

    def build(self) -> GraphBuildReport:
        admission=self.admit()
        if not admission.admitted:
            raise ValueError("Graph admission failed: " + "; ".join(admission.errors))
        graph_id=stable_id("graph", sha256_text(f"{GRAPH_SCHEMA_VERSION}\x1f{admission.relation_snapshot}"))
        directory=self.graph_directory(graph_id); manifest_path=directory/"manifest.json"
        if manifest_path.exists():
            verification=self.verify(graph_id)
            if verification.valid and verification.current:
                return GraphBuildReport(graph_id, admission.relation_snapshot, verification.node_count, verification.edge_count, directory.relative_to(self.vault.config.root).as_posix(), True)
        directory.mkdir(parents=True, exist_ok=True)
        with SQLiteVault(self.vault.config.database_path) as database:
            registry = database.connection.execute(
                "SELECT created_at FROM graph_projections WHERE id = ?", (graph_id,)
            ).fetchone()
            created_at = str(registry["created_at"]) if registry is not None else utc_now_iso()
            relations=self._active_relations(database)
            endpoints=sorted({(str(item["subject_type"]),str(item["subject_id"])) for item in relations}|{(str(item["object_type"]),str(item["object_id"])) for item in relations})
            nodes=[self._node_payload(database,*endpoint) for endpoint in endpoints]
        edges=[
            {
                "id": item["id"],
                "subject": f"{item['subject_type']}:{item['subject_id']}",
                "predicate": item["predicate"],
                "object": f"{item['object_type']}:{item['object_id']}",
                "confidence": item["confidence"],
                "evidence_count": item["evidence_count"],
                "producers": item["producers"],
            }
            for item in relations
        ]
        nodes_checksum=self._write_jsonl(directory/"nodes.jsonl",nodes)
        edges_checksum=self._write_jsonl(directory/"edges.jsonl",edges)
        manifest={
            "schema_version": GRAPH_SCHEMA_VERSION,
            "graph_id": graph_id,
            "relation_snapshot": admission.relation_snapshot,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "active_producers": list(admission.active_producers),
            "nodes_path": "nodes.jsonl",
            "edges_path": "edges.jsonl",
            "nodes_checksum": nodes_checksum,
            "edges_checksum": edges_checksum,
            "created_at": created_at,
        }
        manifest_bytes=(json.dumps(manifest,indent=2,sort_keys=True,ensure_ascii=False)+"\n").encode("utf-8")
        temp=manifest_path.with_suffix(".json.tmp"); temp.write_bytes(manifest_bytes); temp.replace(manifest_path)
        graph_path=directory.relative_to(self.vault.config.root).as_posix()
        manifest_checksum=sha256_bytes(manifest_bytes)
        with SQLiteVault(self.vault.config.database_path) as database:
            existing=database.connection.execute("SELECT * FROM graph_projections WHERE id=?",(graph_id,)).fetchone()
            values=(GRAPH_SCHEMA_VERSION, admission.relation_snapshot, graph_path, manifest_checksum, nodes_checksum, edges_checksum, len(nodes), len(edges), created_at)
            if existing is not None:
                expected=(str(existing["schema_version"]),str(existing["relation_snapshot"]),str(existing["graph_path"]),str(existing["manifest_checksum"]),str(existing["nodes_checksum"]),str(existing["edges_checksum"]),int(existing["node_count"]),int(existing["edge_count"]),str(existing["created_at"]))
                if expected != values:
                    raise RuntimeError("Graph registry conflict for deterministic graph ID")
            else:
                database.connection.execute(
                    """INSERT INTO graph_projections(
                        id, schema_version, relation_snapshot, graph_path, manifest_checksum,
                        nodes_checksum, edges_checksum, node_count, edge_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (graph_id,*values),
                )
                database.commit()
        return GraphBuildReport(graph_id, admission.relation_snapshot, len(nodes), len(edges), graph_path, False)

    def verify(self, graph_id: str) -> GraphVerifyReport:
        errors=[]; directory=self.graph_directory(graph_id); manifest_path=directory/"manifest.json"
        if not manifest_path.exists():
            return GraphVerifyReport(graph_id,False,False,("manifest missing",),0,0)
        try:
            manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError) as exc:
            return GraphVerifyReport(graph_id,False,False,(f"invalid manifest: {exc}",),0,0)
        manifest_checksum = sha256_bytes(manifest_path.read_bytes())
        with SQLiteVault(self.vault.config.database_path) as database:
            registry = database.connection.execute(
                "SELECT * FROM graph_projections WHERE id = ?", (graph_id,)
            ).fetchone()
        if registry is None:
            errors.append("graph registry entry missing")
        else:
            if str(registry["manifest_checksum"]) != manifest_checksum:
                errors.append("manifest registry checksum mismatch")
            if str(registry["graph_path"]) != directory.relative_to(self.vault.config.root).as_posix():
                errors.append("graph registry path mismatch")
            if str(registry["relation_snapshot"]) != str(manifest.get("relation_snapshot", "")):
                errors.append("graph registry snapshot mismatch")
            if str(registry["nodes_checksum"]) != str(manifest.get("nodes_checksum", "")):
                errors.append("graph registry nodes checksum mismatch")
            if str(registry["edges_checksum"]) != str(manifest.get("edges_checksum", "")):
                errors.append("graph registry edges checksum mismatch")
            if int(registry["node_count"]) != int(manifest.get("node_count", -1)):
                errors.append("graph registry node count mismatch")
            if int(registry["edge_count"]) != int(manifest.get("edge_count", -1)):
                errors.append("graph registry edge count mismatch")
        if manifest.get("schema_version") != GRAPH_SCHEMA_VERSION: errors.append("schema version mismatch")
        if manifest.get("graph_id") != graph_id: errors.append("graph id mismatch")
        nodes_path=directory/str(manifest.get("nodes_path","nodes.jsonl")); edges_path=directory/str(manifest.get("edges_path","edges.jsonl"))
        for label,path,key in (("nodes",nodes_path,"nodes_checksum"),("edges",edges_path,"edges_checksum")):
            if not path.exists(): errors.append(f"{label} file missing")
            elif sha256_bytes(path.read_bytes()) != manifest.get(key): errors.append(f"{label} checksum mismatch")
        node_count=edge_count=0
        try:
            if nodes_path.exists(): node_count=sum(1 for line in nodes_path.read_text(encoding="utf-8").splitlines() if line.strip())
            if edges_path.exists(): edge_count=sum(1 for line in edges_path.read_text(encoding="utf-8").splitlines() if line.strip())
        except OSError as exc: errors.append(str(exc))
        if node_count != int(manifest.get("node_count",-1)): errors.append("node count mismatch")
        if edge_count != int(manifest.get("edge_count",-1)): errors.append("edge count mismatch")
        admission=self.admit(); current=admission.admitted and admission.relation_snapshot == manifest.get("relation_snapshot")
        if not current: errors.append("graph projection is stale")
        expected_id=stable_id("graph",sha256_text(f"{GRAPH_SCHEMA_VERSION}\x1f{manifest.get('relation_snapshot','')}"))
        if expected_id != graph_id: errors.append("graph fingerprint mismatch")
        return GraphVerifyReport(graph_id,not [e for e in errors if e != "graph projection is stale"],current,tuple(errors),node_count,edge_count)
