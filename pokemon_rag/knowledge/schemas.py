"""Validated canonical record types for Pokémon Red knowledge."""
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class Source(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    url: str
    revision: str
    sha256: str = Field(pattern=r'^[a-f0-9]{64}$')
    path: str


class Relation(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    relation: str
    target: str
    attributes: dict[str, Any] = Field(default_factory=dict)


class KnowledgeRecord(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    id: str
    entity: str
    category: Literal['species', 'move', 'learnset', 'trainer_party', 'type_matchup', 'map', 'wild_encounter', 'item',
                      'story_progression', 'geography', 'gym', 'walkthrough', 'external_learnset']
    generation: Literal[1] = 1
    version: Literal['red'] = 'red'
    attributes: dict[str, Any]
    relations: list[Relation] = Field(default_factory=list)
    source: Source
    additional_sources: list[Source] = Field(default_factory=list)
    verification_status: Literal['automatically_parsed_from_pinned_source', 'curated_source_grounded_unverified',
                                 'extracted_walkthrough_unverified', 'api_red_blue_filtered_unverified'] = 'automatically_parsed_from_pinned_source'
