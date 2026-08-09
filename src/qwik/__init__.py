"""Pure QWIK corpus models and analysis services.

The package deliberately has no GUI or persistence imports.  The legacy
Tkinter application can adopt these types incrementally.
"""

from .association import AssociationResult, WordAssociationQuery, word_association
from .filters import All, Any, FilterExpression, Not, Predicate, filter_from_json, filter_to_json
from .metadata import MetadataResolver
from .models import Document, HeadingPath, Source, SourceLocation, TextUnit, Token, Unit
from .tokenization import DEFAULT_TOKENIZERS, FugashiTokenizer, StanfordPOSTagger, Tokenizer, TokenizerRegistry
from .scope import AnalysisScope, select_units
from .services.indexing import IndexFingerprint, fingerprint_source, needs_reindex
from .services.state import ProjectState
from .services.tasks import TaskCancelled, TaskHandle, TaskRunner
from .services.variables import VariableManager, VariableSchema
from .analysis.frequency import FrequencyQuery, FrequencyRow, frequency
from .analysis.kwic import KWICQuery, KWICRow, kwic
from .analysis.vocabulary import VocabularyRow, vocabulary

__all__ = [
    "All", "Any", "AnalysisScope", "AssociationResult", "Document",
    "FilterExpression", "HeadingPath", "MetadataResolver", "Not",
    "Predicate", "Source", "SourceLocation", "TextUnit", "Token", "Unit", "Tokenizer", "TokenizerRegistry",
    "DEFAULT_TOKENIZERS", "FugashiTokenizer", "StanfordPOSTagger", "WordAssociationQuery",
    "filter_from_json", "filter_to_json",
    "select_units", "word_association", "IndexFingerprint", "fingerprint_source",
    "needs_reindex", "ProjectState", "TaskCancelled", "TaskHandle", "TaskRunner",
    "VariableManager", "VariableSchema",
    "FrequencyQuery", "FrequencyRow", "frequency", "KWICQuery", "KWICRow", "kwic",
    "VocabularyRow", "vocabulary",
]
