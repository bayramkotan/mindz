"""Small hand-made language data for the attention and sampling lessons.

Attention: every word is a 6-number embedding whose dimensions have a meaning
(noun, living, verb, pronoun, adjective, function word). The query and key
matrices are written by hand so that the attention pattern can be explained:
a pronoun looks for something living, a verb looks for things, an adjective and
an article look for the noun they belong to. Real Transformers learn their
embeddings and W_Q, W_K, W_V from data; the arithmetic is exactly the same.

Sampling: a tiny corpus per language for a bigram language model.
"""
from __future__ import annotations

import re

import numpy as np

FEATURES = {
    "tr": ["isim", "canlı", "fiil", "zamir", "sıfat", "bağlaç", "konum·c", "konum·s"],
    "en": ["noun", "living", "verb", "pronoun", "adjective", "function", "pos·cos", "pos·sin"],
}
NOUN, LIVING, VERB, PRON, ADJ, FUNC = range(6)

_LIVING = {
    "tr": "kedi kediler köpek köpekler çocuk çocuklar kız oğlan öğrenci öğretmen kuş balık adam kadın",
    "en": "cat cats dog dogs child children girl boy student teacher bird fish man woman",
}
_NOUNS = {
    "tr": "süt sütü top topu topa kitap kitabı kitaba elma elmayı kemik kemiği resim resmi okul okula okulda ders dersi "
          "veri veriyi veriden model modeli ev evi ağaç ağacı su suyu bahçe bahçede yemek yemeği",
    "en": "milk ball book apple bone picture school lesson data model house tree water garden food",
}
_VERBS = {
    "tr": "içti içer yedi yer okudu okur getirdi sevdi sever gördü görür oynadı oynar uyudu uyur koştu koşar "
          "acıkmıştı öğrendi öğrenir yazdı yazar buldu bulur verdi verir aldı alır",
    "en": "drank drinks ate eats read reads brought brings loved loves saw sees played plays slept sleeps ran runs "
          "learns learned wrote writes found finds gave gives took takes was is were are",
}
_PRONOUNS = {"tr": "o onu ona onlar bu şu", "en": "it he she they him her them"}
_ADJ = {
    "tr": "küçük büyük kırmızı mutlu yaşlı yeni yorgun aç güzel hızlı akıllı tatlı",
    "en": "small big red happy old new tired hungry beautiful fast smart little",
}
_FUNC = {
    "tr": "çünkü ve ama ile çok bir için de da",
    "en": "the a an because and but with very of to in on for from at by into",
}

from .lexicon_more import (BEAM_STARTS_MORE, CORPUS_MORE, FEATURES_MORE, PRESETS_MORE, QK_MORE,  # noqa: E402
                           STARTS_MORE, STOP_MORE, TOKEN_TEXTS, V_MORE, VERB_ENDINGS,
                           WORDS_MORE)

FEATURES.update(FEATURES_MORE)
for _lang, _w in WORDS_MORE.items():
    _LIVING[_lang], _NOUNS[_lang], _VERBS[_lang], _PRONOUNS[_lang], _ADJ[_lang], _FUNC[_lang] = _w

LANGS_WITH_DATA = tuple(_LIVING)

LEXICON: dict[str, dict[str, list[float]]] = {}
for _lang in LANGS_WITH_DATA:
    lex: dict[str, list[float]] = {}
    for w in _LIVING[_lang].split():
        lex[w] = [1, 1, 0, 0, 0, 0]
    for w in _NOUNS[_lang].split():
        lex[w] = [1, 0, 0, 0, 0, 0]
    for w in _VERBS[_lang].split():
        lex[w] = [0, 0, 1, 0, 0, 0]
    for w in _PRONOUNS[_lang].split():
        lex[w] = [0, 0, 0, 1, 0, 0]
    for w in _ADJ[_lang].split():
        lex[w] = [0, 0, 0, 0, 1, 0]
    for w in _FUNC[_lang].split():
        lex[w] = [0, 0, 0, 0, 0, 1]
    LEXICON[_lang] = lex

VERB_ENDINGS["tr"] = ("dı", "di", "du", "dü", "tı", "ti", "tu", "tü", "mış", "miş", "muş", "müş", "yor", "ecek", "acak")
VERB_ENDINGS["en"] = ("ed",)


def lower(text: str, lang: str) -> str:
    """Lower case; in Turkish and Azerbaijani dotted and dotless I stay apart (İ → i, I → ı)."""
    if lang in ("tr", "az"):
        text = text.replace("İ", "i").replace("I", "ı")
    return text.lower().replace("i\u0307", "i")


def features(word: str, lang: str) -> tuple[list[float], bool]:
    """Embedding of a word and whether it was guessed (word not in the small lexicon)."""
    lex = LEXICON.get(lang, LEXICON["en"])
    if word in lex:
        return list(lex[word]), False
    ends = VERB_ENDINGS.get(lang, ())
    if ends and word.endswith(ends):
        return [0, 0, 1, 0, 0, 0], True
    return [1, 0, 0, 0, 0, 0], True


def embed(sentence: str, lang: str):
    """Words of a sentence (lower case; German keeps its capital nouns on screen), their
    embeddings and which of them were guessed."""
    keep_case = lang == "de"
    text = sentence if keep_case else lower(sentence, lang)
    words = [w for w in re.split(r"\s+", re.sub(PUNCT, " ", text)) if w][:12]
    rows, guessed = [], []
    for w in words:
        f, g = features(lower(w, lang) if keep_case else w, lang)
        rows.append(f)
        guessed.append(g)
    E = np.c_[np.array(rows, dtype=float).reshape(len(words), 6), positions(len(words))]
    return words, E, guessed


PUNCT = r"[.,;:!?\"'()\[\]{}…“”‘’«»„،؛؟。，、！？]"


# Position: two extra dimensions (cos, sin of position·θ). W_Q turns a word's own
# position half a step forward, so q·k for position is cos((j − i − ½)·θ): largest
# for the word itself and the next one, and falling with distance. Of two equally
# good candidates a word prefers the nearer one, and on a tie the one after it
# ("small" → "dog", not "ball"; "dog" → "small", not "big").
THETA = 3.141592653589793 / 8
PHI = THETA / 2
POS_WEIGHT = 1.15


def positions(n: int) -> np.ndarray:
    k = np.arange(n) * THETA
    return np.c_[np.cos(k), np.sin(k)]


# query channel j asks a question, key channel j answers it
#   0  "who is doing it?"           pronoun, verb      →  living things
#   1  "what is it done to?"        verb               →  nouns
#   2  "which noun do I belong to?" adjective, article →  nouns
#   3  "what describes me?"         noun               →  adjectives, articles
#   4, 5  "how near?"               every word         →  position
_P = POS_WEIGHT
_C, _S = _P * np.cos(PHI), _P * np.sin(PHI)
WQ = np.array([
    # who   what  belong described  near.cos near.sin
    [0.0, 0.0, 0.0, 2.6, 0.0, 0.0],   # noun
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # living
    [2.0, 2.6, 0.0, 0.0, 0.0, 0.0],   # verb
    [4.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # pronoun
    [0.0, 0.0, 3.6, 0.0, 0.0, 0.0],   # adjective
    [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],   # function
    [0.0, 0.0, 0.0, 0.0, _C, _S],     # position cos  (turned by ½θ)
    [0.0, 0.0, 0.0, 0.0, -_S, _C],    # position sin
])
WK = np.array([
    [0.0, 2.0, 2.4, 0.0, 0.0, 0.0],   # noun
    [2.4, 0.0, 0.0, 0.0, 0.0, 0.0],   # living
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # verb
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # pronoun
    [0.0, 0.0, 0.0, 2.4, 0.0, 0.0],   # adjective
    [0.0, 0.0, 0.0, 0.8, 0.0, 0.0],   # function
    [0.0, 0.0, 0.0, 0.0, _P, 0.0],    # position cos
    [0.0, 0.0, 0.0, 0.0, 0.0, _P],    # position sin
])
# values: what a word passes on when someone attends to it
WV = np.array([
    [1.0, 0.0, 0.0, 0.0],   # noun      → "a thing"
    [0.0, 1.0, 0.0, 0.0],   # living    → "alive"
    [0.0, 0.0, 1.0, 0.0],   # verb      → "an action"
    [0.0, 0.0, 0.0, 0.0],   # pronoun   → nothing of its own
    [0.0, 0.0, 0.0, 1.0],   # adjective → "a quality"
    [0.0, 0.0, 0.0, 0.0],   # function  → nothing
    [0.0, 0.0, 0.0, 0.0],   # position
    [0.0, 0.0, 0.0, 0.0],
])
QK_CHANNELS = {"tr": ["kim?", "neyi?", "ait?", "nasıl?", "yakın·c", "yakın·s"],
               "en": ["who?", "what?", "belongs?", "how?", "near·c", "near·s"]}
V_CHANNELS = {"tr": ["şey", "canlı", "eylem", "nitelik"], "en": ["thing", "alive", "action", "quality"]}
QK_CHANNELS.update(QK_MORE)
V_CHANNELS.update(V_MORE)

PRESETS = {
    "tr": ["kedi sütü içti çünkü o acıkmıştı", "küçük köpek büyük topu getirdi", "öğrenci yeni kitabı okudu",
           "model veriden öğrenir"],
    "en": ["the cat drank the milk because it was hungry", "the small dog brought the big ball",
           "the student read a new book", "the model learns from data"],
}

# ---------------------------------------------------------------- bigram corpus (written for mindz)
CORPUS = {
    "tr": (
        "kedi süt içer . köpek top oynar . kedi top oynar . çocuk kitap okur . çocuk top oynar . "
        "kız kitap okur . kız resim çizer . çocuk resim çizer . kedi uyur . köpek uyur . köpek kemik yer . "
        "kedi balık yer . çocuk elma yer . kız elma yer . model veri ister . model çok veri ister . "
        "model veri ile öğrenir . model çok hızlı öğrenir . veri çok önemli . çocuk çok hızlı koşar . "
        "köpek çok hızlı koşar . kedi yavaş yürür . güneş doğar . güneş batar . yağmur yağar . kar yağar . "
        "çocuk okula gider . kız okula gider . öğretmen ders anlatır . öğretmen kitap okur . "
        "öğretmen çok güzel anlatır . kız çok güzel çizer . köpek top getirir . kedi süt ister ."
    ),
    "en": (
        "the cat drinks milk . the dog plays with the ball . the cat plays with the ball . the child reads a book . "
        "the girl reads a book . the girl draws a picture . the child draws a picture . the cat sleeps . "
        "the dog sleeps . the dog eats a bone . the cat eats a fish . the child eats an apple . "
        "the girl eats an apple . the model needs data . the model needs a lot of data . the model learns from data . "
        "the model learns very fast . data is very important . the child runs very fast . the dog runs very fast . "
        "the cat walks slowly . the sun rises . the sun sets . the rain falls . the snow falls . "
        "the child goes to school . the girl goes to school . the teacher explains the lesson . "
        "the teacher reads a book . the teacher explains very well . the girl draws very well . "
        "the dog brings the ball . the cat wants milk ."
    ),
}
BEAM_STARTS = {"tr": ["kız", "kedi", "çocuk", "köpek", "model", "öğretmen"],
               "en": ["teacher", "child", "dog", "model", "girl", "cat"]}
STARTS = {
    "tr": ["kedi", "köpek", "çocuk", "kız", "model", "öğretmen", "güneş", "veri"],
    "en": ["the", "a", "data"],
}

PRESETS.update(PRESETS_MORE)
CORPUS.update(CORPUS_MORE)
STARTS.update(STARTS_MORE)
BEAM_STARTS.update(BEAM_STARTS_MORE)

# word-vector lesson: the word whose neighbours are shown first
EMBED_WORD = {"tr": "kedi", "en": "cat", "az": "pişik", "de": "Katze", "fr": "chat", "es": "gato", "ru": "кошка",
              "ar": "القطة", "fa": "گربه", "zh": "猫"}


def data_lang(lang: str) -> str:
    """The language whose word data a lesson uses: the lesson language when mindz has data for it."""
    return lang if lang in CORPUS else "en"
