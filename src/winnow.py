"""
winnow.py - Shingling and Winnowing Fingerprinting
===================================================
Implements k-shingling and the Winnowing algorithm
for near-duplicate detection, robust to small edits.
"""

import hashlib
from collections import defaultdict
from typing import List, Tuple, Dict, Generator


def shingle_tokens(text: str, k: int = 5) -> Generator[Tuple[int, str], None, None]:
    """
    Generate k-word shingles (n-grams) from tokenized text.
    
    Args:
        text: Normalized/cleaned text
        k: Shingle size (number of words per shingle)
        
    Yields:
        (start_position, shingle_string) tuples
    """
    tokens = text.split()
    for i in range(len(tokens) - k + 1):
        yield i, ' '.join(tokens[i:i + k])


def hash_shingle(s: str) -> int:
    """
    Hash a shingle string using BLAKE2b for uniformity.
    
    Args:
        s: Shingle string
        
    Returns:
        Integer hash value
    """
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def winnow_fingerprints(text: str, k: int = 5, t: int = 9) -> List[Tuple[int, int]]:
    """
    Apply Winnowing algorithm to extract document fingerprints.
    
    The Winnowing algorithm selects minimum hashes within a sliding
    window to produce a robust set of fingerprints. Any shared
    fingerprint between two docs indicates a potential match.
    
    Window size w = t - k + 1 (from the guarantee threshold t)
    
    Args:
        text: Normalized text
        k: Shingle size in words
        t: Guarantee threshold (any match of t chars will be detected)
        
    Returns:
        List of (start_token_index, hash_value) tuples (fingerprints)
    """
    w = max(1, t - k + 1)  # window size
    
    # Compute all shingle hashes
    hash_list = []
    for pos, sh in shingle_tokens(text, k):
        hash_list.append((pos, hash_shingle(sh)))
    
    if len(hash_list) < w:
        return hash_list  # return all if too short
    
    # Sliding window minimum selection
    fingerprints = []
    last_min = None
    
    for i in range(len(hash_list) - w + 1):
        window = hash_list[i:i + w]
        # Select minimum hash in window (rightmost if tie)
        min_item = min(window, key=lambda x: x[1])
        mpos, mval = min_item
        
        if (mpos, mval) != last_min:
            fingerprints.append((mpos, mval))
            last_min = (mpos, mval)
    
    return fingerprints


def build_fingerprint_index(texts: Dict[str, str],
                              k: int = 5, t: int = 9) -> Dict[int, List[Tuple[str, int]]]:
    """
    Build an inverted index: hash -> list of (doc_id, position).
    
    Args:
        texts: Dictionary of {doc_id: normalized_text}
        k: Shingle size
        t: Guarantee threshold
        
    Returns:
        Inverted index mapping hash values to doc positions
    """
    inv_index = defaultdict(list)
    
    for doc_id, text in texts.items():
        fps = winnow_fingerprints(text, k=k, t=t)
        for pos, h in fps:
            inv_index[h].append((doc_id, pos))
    
    return dict(inv_index)


def winnow_similarity(text_a: str, text_b: str,
                       k: int = 5, t: int = 9) -> dict:
    """
    Compute winnowing-based similarity between two documents.
    
    Args:
        text_a: First document (normalized)
        text_b: Second document (normalized)
        k: Shingle size
        t: Guarantee threshold
        
    Returns:
        Dictionary with similarity score and match details
    """
    fps_a = set(h for _, h in winnow_fingerprints(text_a, k=k, t=t))
    fps_b = set(h for _, h in winnow_fingerprints(text_b, k=k, t=t))
    
    if not fps_a or not fps_b:
        return {'similarity': 0.0, 'shared': 0, 'total_a': 0, 'total_b': 0}
    
    shared = len(fps_a & fps_b)
    union = len(fps_a | fps_b)
    
    # Containment similarity (what fraction of A is in B)
    containment = shared / len(fps_a) if fps_a else 0.0
    # Jaccard similarity
    jaccard = shared / union if union > 0 else 0.0
    
    return {
        'similarity': containment,
        'jaccard': jaccard,
        'shared': shared,
        'total_a': len(fps_a),
        'total_b': len(fps_b)
    }
