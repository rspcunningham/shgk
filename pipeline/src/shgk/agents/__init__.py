"""Translate Russian ChGK questions into playable English with three agents.

A writer proposes, an independent critic accepts or sends it back, and a copy
editor makes the accepted English read as though it were written that way.
Everything here is one implementation of ``shgk.translator.Translator``; the
rest of the package knows only ``AgentsTranslator``.
"""

from .client import MAX_IN_FLIGHT
from .translator import AgentsTranslator

__all__ = ["MAX_IN_FLIGHT", "AgentsTranslator"]
