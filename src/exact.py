"""
exact.py - Exact String Matching Algorithms
============================================
Implements KMP (Knuth-Morris-Pratt) and Rabin-Karp
algorithms for exact substring matching.
"""

from typing import List, Tuple


# ─────────────────────────────────────────────────────
#  KMP ALGORITHM
# ─────────────────────────────────────────────────────

def build_lps(pattern: str) -> List[int]:
    """
    Build the Longest Prefix Suffix (LPS) array for KMP.
    
    LPS[i] = length of longest proper prefix of pattern[0..i]
             that is also a suffix.
    
    Time Complexity: O(m) where m = len(pattern)
    
    Args:
        pattern: The pattern string
        
    Returns:
        LPS array of integers
    """
    m = len(pattern)
    lps = [0] * m
    length = 0  # length of previous longest prefix suffix
    i = 1
    
    while i < m:
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        else:
            if length != 0:
                # Fall back using the LPS array (key insight of KMP)
                length = lps[length - 1]
            else:
                lps[i] = 0
                i += 1
    
    return lps


def kmp_search(text: str, pattern: str) -> List[int]:
    """
    KMP pattern search: find all occurrences of pattern in text.
    
    Time Complexity: O(n + m)
    Space Complexity: O(m)
    
    Args:
        text: The text to search in
        pattern: The pattern to search for
        
    Returns:
        List of starting indices where pattern is found in text
    """
    if not pattern or not text:
        return []
    if len(pattern) > len(text):
        return []
    
    n, m = len(text), len(pattern)
    lps = build_lps(pattern)
    
    results = []
    i = 0  # index for text
    j = 0  # index for pattern
    
    while i < n:
        if text[i] == pattern[j]:
            i += 1
            j += 1
        
        if j == m:
            # Pattern found at index i - j
            results.append(i - j)
            j = lps[j - 1]
        elif i < n and text[i] != pattern[j]:
            if j != 0:
                j = lps[j - 1]
            else:
                i += 1
    
    return results


def kmp_find_long_matches(text: str, reference: str,
                           min_length: int = 20) -> List[Tuple[int, int, int]]:
    """
    Find all matching substrings of minimum length using KMP.
    Slides a window over the reference and checks each phrase in text.
    
    Args:
        text: Submitted document text
        reference: Reference document text
        min_length: Minimum match length to report
        
    Returns:
        List of (text_start, ref_start, length) tuples
    """
    matches = []
    ref_words = reference.split()
    text_words = text.split()
    
    # Try patterns of decreasing size from reference
    max_window = min(len(ref_words), len(text_words), 30)
    
    found_spans = set()
    
    for win in range(max_window, 3, -1):
        for r_start in range(len(ref_words) - win + 1):
            pattern = ' '.join(ref_words[r_start:r_start + win])
            
            if len(pattern) < min_length:
                continue
            
            positions = kmp_search(text, pattern)
            for t_pos in positions:
                # Avoid overlapping/duplicate matches
                span_key = (t_pos, t_pos + len(pattern))
                if span_key not in found_spans:
                    found_spans.add(span_key)
                    # Map back to word position in text
                    t_word_start = len(text[:t_pos].split())
                    matches.append({
                        'text_char_start': t_pos,
                        'ref_word_start': r_start,
                        'length': len(pattern),
                        'matched_text': pattern,
                        'word_count': win
                    })
    
    return matches


# ─────────────────────────────────────────────────────
#  RABIN-KARP ALGORITHM
# ─────────────────────────────────────────────────────

def rabin_karp_search(text: str, pattern: str,
                       base: int = 256, mod: int = 10**9 + 7) -> List[int]:
    """
    Rabin-Karp pattern search using polynomial rolling hash.
    
    Time Complexity: O(n + m) average, O(nm) worst case
    Space Complexity: O(1)
    
    Args:
        text: The text to search in
        pattern: The pattern to search for
        base: Hash base (character set size)
        mod: Large prime for modular arithmetic
        
    Returns:
        List of starting indices where pattern is found
    """
    if not pattern or not text:
        return []
    
    n, m = len(text), len(pattern)
    if m > n:
        return []
    
    results = []
    
    # h = base^(m-1) % mod
    h = pow(base, m - 1, mod)
    
    # Compute hash of pattern and first window of text
    pattern_hash = 0
    text_hash = 0
    
    for i in range(m):
        pattern_hash = (base * pattern_hash + ord(pattern[i])) % mod
        text_hash = (base * text_hash + ord(text[i])) % mod
    
    # Slide pattern over text
    for i in range(n - m + 1):
        # Check if hashes match
        if pattern_hash == text_hash:
            # Hash collision check: verify character by character
            if text[i:i + m] == pattern:
                results.append(i)
        
        # Compute rolling hash for next window
        if i < n - m:
            text_hash = (base * (text_hash - ord(text[i]) * h) + ord(text[i + m])) % mod
            # Handle negative hash
            if text_hash < 0:
                text_hash += mod
    
    return results


def rabin_karp_windows(text: str, ref: str, window_size: int = 50,
                        base: int = 256, mod: int = 10**9 + 7) -> List[Tuple[int, int]]:
    """
    Use Rabin-Karp to find all matching windows of fixed size
    between text and reference.
    
    Args:
        text: Submitted document
        ref: Reference document
        window_size: Character window size for matching
        base: Hash base
        mod: Modulus for rolling hash
        
    Returns:
        List of (text_start, ref_start) pairs for matching windows
    """
    if len(text) < window_size or len(ref) < window_size:
        return []
    
    h = pow(base, window_size - 1, mod)
    
    # Build hash table of all reference windows
    ref_hashes: dict = {}
    ref_hash = 0
    
    # Hash first window
    for i in range(window_size):
        ref_hash = (base * ref_hash + ord(ref[i])) % mod
    ref_hashes.setdefault(ref_hash, []).append(0)
    
    # Roll through reference
    for i in range(window_size, len(ref)):
        ref_hash = (base * (ref_hash - ord(ref[i - window_size]) * h) + ord(ref[i])) % mod
        if ref_hash < 0:
            ref_hash += mod
        ref_hashes.setdefault(ref_hash, []).append(i - window_size + 1)
    
    # Now scan text and check against reference hash table
    matches = []
    text_hash = 0
    
    for i in range(window_size):
        text_hash = (base * text_hash + ord(text[i])) % mod
    
    def verify(t_start, r_start):
        return text[t_start:t_start + window_size] == ref[r_start:r_start + window_size]
    
    if text_hash in ref_hashes:
        for r_start in ref_hashes[text_hash]:
            if verify(0, r_start):
                matches.append((0, r_start))
    
    for i in range(window_size, len(text)):
        text_hash = (base * (text_hash - ord(text[i - window_size]) * h) + ord(text[i])) % mod
        if text_hash < 0:
            text_hash += mod
        
        t_start = i - window_size + 1
        if text_hash in ref_hashes:
            for r_start in ref_hashes[text_hash]:
                if verify(t_start, r_start):
                    matches.append((t_start, r_start))
    
    return matches


def rabin_karp_sentence_match(sentences_sub: List[str],
                               sentences_ref: List[str]) -> List[dict]:
    """
    Match sentences from submitted doc against reference sentences
    using Rabin-Karp hashing for fast comparison.
    
    Args:
        sentences_sub: Sentences from submitted document
        sentences_ref: Sentences from reference document
        
    Returns:
        List of match dictionaries
    """
    from src.preprocess import clean_text
    
    matches = []
    
    # Build hash table of cleaned reference sentences
    ref_hash_map = {}
    for i, sent in enumerate(sentences_ref):
        cleaned = clean_text(sent)
        # Simple hash for sentence
        h = hash(cleaned)
        ref_hash_map.setdefault(h, []).append((i, sent, cleaned))
    
    for i, sub_sent in enumerate(sentences_sub):
        cleaned_sub = clean_text(sub_sent)
        h = hash(cleaned_sub)
        
        if h in ref_hash_map:
            for j, ref_sent, cleaned_ref in ref_hash_map[h]:
                if cleaned_sub == cleaned_ref and len(cleaned_sub) > 15:
                    matches.append({
                        'sub_index': i,
                        'ref_index': j,
                        'sub_sentence': sub_sent,
                        'ref_sentence': ref_sent,
                        'similarity': 1.0,
                        'type': 'exact'
                    })
    
    return matches
