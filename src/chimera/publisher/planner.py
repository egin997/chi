from __future__ import annotations

import json

from chimera.publisher.models import OutlinePlan, PublicationRecipe
from chimera.publisher.provider import StructuredGenerationProvider


class OutlinePlanner:
    def __init__(self, provider: StructuredGenerationProvider) -> None:
        self.provider = provider

    def plan(self, recipe: PublicationRecipe) -> OutlinePlan:
        request = {
            "recipe_id": recipe.id,
            "title": recipe.title,
            "audience": recipe.audience,
            "objective": recipe.objective,
            "chapter_count": recipe.chapter_count,
            "sections_per_chapter": recipe.sections_per_chapter,
            "topics": list(recipe.source_query.get("topics", ())),
        }
        result = self.provider.generate_structured(
            schema=OutlinePlan,
            system_prompt=(
                "Create a structured publication outline. Do not fabricate authority, "
                "statistics, testimonials, or personal experience."
            ),
            user_prompt=json.dumps(request, ensure_ascii=False, sort_keys=True),
            context=[],
            temperature=recipe.generation_temperature,
        )
        if len(result.chapters) != recipe.chapter_count:
            raise ValueError("Provider returned an outline with an invalid chapter count")
        for chapter in result.chapters:
            if len(chapter.section_titles) != recipe.sections_per_chapter:
                raise ValueError(
                    "Provider returned an outline with an invalid section count"
                )
        return result
