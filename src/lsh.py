"""
lsh.py - MinHash and Locality Sensitive Hashing (LSH)
======================================================
Scales similarity search to large corpora using MinHash
signatures and LSH band-based bucketing.
"""

import random
import struct
import hashlib
from typing import List, Set, Dict


def _mmh3_simple(token: str, seed: int) -> int:
    """Simple hash function without external dependency."""
    h = hashlib.md5((str(seed) + token).encode()).digest()
    return struct.unpack('<Q', h[:8])[0]


class MinHasher:
    """
    MinHash signature generator.
    
    Creates a compact signature (array of min-hash values)
    for a set of tokens. Two sets with high Jaccard similarity
    will have similar MinHash signatures with high probability.
    """
    
    def __init__(self, n: int = 100, seed: int = 42):
        """
        Initialize MinHasher with n hash functions.
        
        Args:
            n: Number of hash functions (larger = more accurate)
            seed: Random seed for reproducibility
        """
        self.n = n
        random.seed(seed)
        self.seeds = [random.randint(1, 1 << 31) for _ in range(n)]
    
    def signature(self, tokens: Set[str]) -> List[int]:
        """
        Compute MinHash signature for a set of tokens.
        
        Args:
            tokens: Set of token strings (shingles)
            
        Returns:
            List of n minimum hash values
        """
        if not tokens:
            return [2**32 - 1] * self.n
        
        sig = []
        for s in self.seeds:
            min_hash = min(_mmh3_simple(t, s) for t in tokens)
            sig.append(min_hash)
        
        return sig
    
    def jaccard_estimate(self, sig_a: List[int], sig_b: List[int]) -> float:
        """
        Estimate Jaccard similarity from two MinHash signatures.
        
        Args:
            sig_a: MinHash signature of document A
            sig_b: MinHash signature of document B
            
        Returns:
            Estimated Jaccard similarity [0, 1]
        """
        if len(sig_a) != len(sig_b):
            return 0.0
        matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
        return matches / len(sig_a)


class LSH:
    """
    Locality Sensitive Hashing for near-duplicate candidate retrieval.
    
    Splits MinHash signature into bands. Documents sharing a bucket
    in any band are candidates for similarity comparison.
    
    Higher similarity threshold → more bands, fewer rows.
    Lower threshold → fewer bands, more rows.
    """
    
    def __init__(self, bands: int = 20, rows: int = 5):
        """
        Initialize LSH index.
        
        Args:
            bands: Number of bands (b)
            rows: Rows per band (r)
            Note: signature length = bands * rows
        """
        self.bands = bands
        self.rows = rows
        self.tables: List[Dict[bytes, List[str]]] = [{} for _ in range(bands)]
    
    def add(self, doc_id: str, sig: List[int]) -> None:
        """
        Add a document signature to the LSH index.
        
        Args:
            doc_id: Document identifier
            sig: MinHash signature
        """
        for b in range(self.bands):
            band_slice = sig[b * self.rows:(b + 1) * self.rows]
            bucket_key = struct.pack('Q' * len(band_slice), *band_slice)
            self.tables[b].setdefault(bucket_key, []).append(doc_id)
    
    def query(self, sig: List[int]) -> List[str]:
        """
        Find candidate similar documents for a query signature.
        
        Args:
            sig: MinHash signature of query document
            
        Returns:
            List of candidate document IDs
        """
        candidates = set()
        for b in range(self.bands):
            band_slice = sig[b * self.rows:(b + 1) * self.rows]
            bucket_key = struct.pack('Q' * len(band_slice), *band_slice)
            candidates.update(self.tables[b].get(bucket_key, []))
        return list(candidates)
    
    def threshold(self) -> float:
        """
        Approximate similarity threshold for this band/row configuration.
        
        Returns:
            Approximate Jaccard threshold
        """
        return (1 / self.bands) ** (1 / self.rows)
