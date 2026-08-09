from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

from chimera.compiler.recipes.models import Recipe
from chimera.compiler.service import CompilationReport, TextDatasetCompiler
from chimera.core.models import utc_now_iso
from chimera.knowledge_library.adapters import snapshot_document_ids
from chimera.knowledge_library.integrity import validate_snapshot
from chimera.vault.repository import KnowledgeVault


class DatasetFactory:
    """Strategic Dataset Factory 2.0 facade over the existing compiler pipeline.

    It intentionally reuses TextDatasetCompiler, Vault dataset tables, chunk profiles,
    exporters, and multimodal contracts rather than creating a parallel factory stack.
    """

    def __init__(
        self, vault: KnowledgeVault, *, clock: Callable[[], str] = utc_now_iso
    ) -> None:
        self.vault = vault
        self.clock = clock
        self.compiler = TextDatasetCompiler(vault, clock=clock)

    def compile(self, recipe: Recipe, *, knowledge_snapshot: dict[str, Any]) -> CompilationReport:
        validate_snapshot(knowledge_snapshot)
        snapshot_ids = set(snapshot_document_ids(knowledge_snapshot))
        requested = set(recipe.input.document_ids)
        outside_snapshot = sorted(requested - snapshot_ids)
        if outside_snapshot:
            raise ValueError(
                "Recipe document_ids include documents outside the Knowledge Library snapshot: "
                + ", ".join(outside_snapshot)
            )
        membership = snapshot_ids if not requested else requested
        if not membership:
            raise ValueError("Knowledge Library snapshot contains zero selectable documents")
        if recipe.task in {"cognitive_sft", "tool_sft"}:
            probes = recipe.cognitive.probes if recipe.task == "cognitive_sft" else recipe.tool_use.probes
            anchors = {probe.anchor_document_id for probe in probes}
            outside_membership = sorted(anchors - membership)
            if outside_membership:
                label = "Cognitive" if recipe.task == "cognitive_sft" else "Tool-use"
                raise ValueError(
                    f"{label} probe anchors fall outside selected snapshot membership: "
                    + ", ".join(outside_membership)
                )
        # Snapshot membership is historical and immutable. latest_only=False prevents a
        # later source_state update from silently dropping a document that was in the snapshot.
        bounded_input = replace(
            recipe.input,
            latest_only=False,
            document_ids=tuple(sorted(membership)),
        )
        bounded_recipe = replace(recipe, input=bounded_input)
        return self.compiler.compile(bounded_recipe, knowledge_snapshot=knowledge_snapshot)
    def compile_multimodal(self, spec: "MultimodalTrainingSpec", *, knowledge_snapshot: dict[str, Any]) -> CompilationReport:
        from chimera.compiler.multimodal_training import MultimodalDatasetFactory

        return MultimodalDatasetFactory(self.vault, clock=self.clock).compile(
            spec, knowledge_snapshot=knowledge_snapshot
        )

