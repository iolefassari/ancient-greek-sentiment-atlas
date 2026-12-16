"""Computational atlases of ancient affect.

Lexicon-based sentiment analysis of Ancient Greek literature by literary genre.
The pipeline has four steps, one module each:

    build_corpus  ->  lemmatize  ->  analyze  ->  plots

and two checks of the lemmatiser, `evaluate` (on hand-annotated text it has not
seen) and `audit` (on the corpus itself).
"""

__version__ = "1.0.0"
