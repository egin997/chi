from __future__ import annotations

import json

from chimera.publisher.models import (
    ChapterSpec,
    GeneratedSection,
    PublicationChapter,
    PublicationRecipe,
    PublicationSection,
)
from chimera.publisher.provider import StructuredGenerationProvider
from chimera.publisher.retrieval import RetrievedEvidence
from chimera.vault.deduplication import sha256_text, stable_id


class PublicationWriter:
    def __init__(self, provider: StructuredGenerationProvider) -> None:
        self.provider = provider

    def write_chapter(
        self,
        *,
        recipe: PublicationRecipe,
        chapter: ChapterSpec,
        evidence_by_section: tuple[tuple[RetrievedEvidence, ...], ...],
    ) -> PublicationChapter:
        sections: list[PublicationSection] = []
        for section_index, section_title in enumerate(chapter.section_titles):
            evidence = evidence_by_section[section_index]
            request = {
                "recipe_id": recipe.id,
                "chapter_id": chapter.id,
                "section_title": section_title,
                "objective": chapter.objective,
                "audience": recipe.audience,
                "language": recipe.language,
            }
            generated = self.provider.generate_structured(
                schema=GeneratedSection,
                system_prompt=(
                    "Write only from retrieved evidence. Never invent statistics, "
                    "credentials, testimonials, personal experience, or guaranteed results."
                ),
                user_prompt=json.dumps(request, ensure_ascii=False, sort_keys=True),
                context=[item.content for item in evidence],
                temperature=recipe.generation_temperature,
            )
            if not generated.content.strip():
                raise ValueError("Provider returned an empty publication section")
            if not generated.claims:
                raise ValueError("Provider returned a factual section without claims")
            section_id = stable_id(
                "section",
                sha256_text(
                    f"{recipe.id}\0{chapter.id}\0{section_index}\0{section_title}"
                ),
            )
            sections.append(
                PublicationSection(
                    id=section_id,
                    title=section_title,
                    content=generated.content.strip(),
                    claims=tuple(item.strip() for item in generated.claims if item.strip()),
                    evidence=tuple(item.reference for item in evidence),
                )
            )
        return PublicationChapter(
            id=chapter.id,
            order=chapter.order,
            title=chapter.title,
            objective=chapter.objective,
            sections=tuple(sections),
        )
