"""
similarity.py - Similarity Scoring Module
==========================================
Computes n-gram Jaccard similarity, TF-IDF cosine similarity,
and blended plagiarism scores.
"""

import math
import re
from typing import List, Set, Dict, Tuple
from collections import Counter


# ─────────────────────────────────────────────────────
#  N-GRAM HELPERS
# ─────────────────────────────────────────────────────

def ngram_set(text: str, n: int = 4) -> Set[str]:
    """
    Create a set of n-grams from text.
    
    Args:
        text: Cleaned/normalized text
        n: n-gram size
        
    Returns:
        Set of n-gram strings
    """
    tokens = text.split()
    return {' '.join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """
    Compute Jaccard similarity between two sets.
    
    Jaccard(A, B) = |A ∩ B| / |A ∪ B|
    
    Args:
        set_a: First set
        set_b: Second set
        
    Returns:
        Jaccard similarity [0, 1]
    """
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def containment_similarity(set_sub: Set[str], set_ref: Set[str]) -> float:
    """
    Compute containment: fraction of submission n-grams found in reference.
    
    Containment(A, B) = |A ∩ B| / |A|
    Better than Jaccard for detecting when A is a subset of B.
    
    Args:
        set_sub: N-grams of submitted document
        set_ref: N-grams of reference document
        
    Returns:
        Containment similarity [0, 1]
    """
    if not set_sub:
        return 0.0
    return len(set_sub & set_ref) / len(set_sub)


# ─────────────────────────────────────────────────────
#  TF-IDF COSINE SIMILARITY
# ─────────────────────────────────────────────────────

class TFIDFVectorizer:
    """
    Simple TF-IDF vectorizer (no external dependencies).
    Computes term frequency-inverse document frequency vectors
    for cosine similarity calculation.
    """
    
    def __init__(self, ngram_range: Tuple[int, int] = (1, 2)):
        self.ngram_range = ngram_range
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self._fitted = False
    
    def _get_terms(self, text: str) -> List[str]:
        """Extract all terms (unigrams + bigrams) from text."""
        tokens = text.split()
        terms = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            terms.extend(' '.join(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
        return terms
    
    def fit(self, documents: List[str]) -> 'TFIDFVectorizer':
        """Fit on a collection of documents."""
        # Build vocabulary
        all_terms = set()
        for doc in documents:
            all_terms.update(self._get_terms(doc))
        
        self.vocabulary = {term: i for i, term in enumerate(sorted(all_terms))}
        
        # Compute IDF
        N = len(documents)
        for term in self.vocabulary:
            df = sum(1 for doc in documents if term in self._get_terms(doc))
            self.idf[term] = math.log((1 + N) / (1 + df)) + 1
        
        self._fitted = True
        return self
    
    def transform(self, text: str) -> Dict[str, float]:
        """Transform text to TF-IDF vector (as dict)."""
        terms = self._get_terms(text)
        term_counts = Counter(terms)
        total = max(len(terms), 1)
        
        vector = {}
        for term, count in term_counts.items():
            if term in self.idf:
                tf = count / total
                vector[term] = tf * self.idf[term]
        
        return vector


def cosine_similarity_dicts(vec_a: Dict[str, float],
                              vec_b: Dict[str, float]) -> float:
    """
    Compute cosine similarity between two TF-IDF vectors (as dicts).
    
    cos(A, B) = (A · B) / (|A| * |B|)
    
    Args:
        vec_a: TF-IDF vector A
        vec_b: TF-IDF vector B
        
    Returns:
        Cosine similarity [0, 1]
    """
    # Dot product (only shared terms matter)
    dot = sum(vec_a.get(k, 0) * vec_b.get(k, 0) for k in vec_a)
    
    # Magnitudes
    mag_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    mag_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))
    
    if mag_a == 0 or mag_b == 0:
        return 0.0
    
    return dot / (mag_a * mag_b)


def tfidf_cosine(text_a: str, text_b: str) -> float:
    """
    Compute TF-IDF cosine similarity between two texts.
    
    Args:
        text_a: First document text
        text_b: Second document text
        
    Returns:
        Cosine similarity [0, 1]
    """
    vectorizer = TFIDFVectorizer(ngram_range=(1, 2))
    vectorizer.fit([text_a, text_b])
    
    vec_a = vectorizer.transform(text_a)
    vec_b = vectorizer.transform(text_b)
    
    return cosine_similarity_dicts(vec_a, vec_b)


# ─────────────────────────────────────────────────────
#  SENTENCE-LEVEL SIMILARITY
# ─────────────────────────────────────────────────────

def sentence_similarity_matrix(sents_sub: List[str],
                                 sents_ref: List[str]) -> List[dict]:
    """
    Compute pairwise similarity between submission and reference sentences.
    
    Args:
        sents_sub: Sentences from submitted document
        sents_ref: Sentences from reference document
        
    Returns:
        List of high-similarity matches
    """
    from src.preprocess import clean_text
    
    matches = []
    
    for i, sub_sent in enumerate(sents_sub):
        sub_clean = clean_text(sub_sent)
        sub_ngrams = ngram_set(sub_clean, n=3)
        
        best_score = 0.0
        best_match = None
        
        for j, ref_sent in enumerate(sents_ref):
            ref_clean = clean_text(ref_sent)
            ref_ngrams = ngram_set(ref_clean, n=3)
            
            # Compute similarity
            jac = jaccard_similarity(sub_ngrams, ref_ngrams)
            cont = containment_similarity(sub_ngrams, ref_ngrams)
            tfidf = tfidf_cosine(sub_clean, ref_clean)
            
            score = 0.4 * cont + 0.3 * tfidf + 0.3 * jac
            
            if score > best_score:
                best_score = score
                best_match = {
                    'sub_index': i,
                    'ref_index': j,
                    'sub_sentence': sub_sent,
                    'ref_sentence': ref_sent,
                    'jaccard': jac,
                    'containment': cont,
                    'tfidf': tfidf,
                    'combined_score': score
                }
        
        if best_match and best_score > 0.3:
            matches.append(best_match)
    
    return matches


# ─────────────────────────────────────────────────────
#  BLENDED SCORE
# ─────────────────────────────────────────────────────

def blended_score(exact_coverage: float, winnow_similarity: float,
                   tfidf: float, jaccard: float) -> int:
    """
    Combine multiple similarity signals into a 0-100 plagiarism score.
    
    Weights:
        - Exact coverage: 0.40 (strongest signal)
        - Winnowing: 0.30
        - TF-IDF cosine: 0.20
        - Jaccard n-gram: 0.10
    
    Args:
        exact_coverage: Fraction of submission covered by exact matches [0,1]
        winnow_similarity: Winnowing containment similarity [0,1]
        tfidf: TF-IDF cosine similarity [0,1]
        jaccard: n-gram Jaccard similarity [0,1]
        
    Returns:
        Integer score 0-100
    """
    w1, w2, w3, w4 = 0.40, 0.30, 0.20, 0.10
    score = w1 * exact_coverage + w2 * winnow_similarity + w3 * tfidf + w4 * jaccard
    return min(100, int(score * 100))


def coverage_from_matches(matches: List[dict], text_len: int) -> float:
    """
    Compute what fraction of the submitted text is covered by exact matches.
    
    Args:
        matches: List of match dicts with 'text_char_start' and 'length'
        text_len: Total length of submitted text
        
    Returns:
        Coverage fraction [0, 1]
    """
    if not matches or text_len == 0:
        return 0.0
    
    covered = [0] * text_len
    for m in matches:
        start = m.get('text_char_start', 0)
        length = m.get('length', 0)
        for i in range(start, min(start + length, text_len)):
            covered[i] = 1
    
    return sum(covered) / text_len
