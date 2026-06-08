"""
preprocess.py - Text Preprocessing Module
=========================================
Handles text normalization, cleaning, tokenization,
and sentence splitting for plagiarism detection.
"""

import re
import unicodedata
from typing import Tuple, List


def normalize(text: str) -> Tuple[str, List[int]]:
    """
    Normalize text and return an index map for span highlighting.
    
    Args:
        text: Raw input text
        
    Returns:
        Tuple of (normalized_text, index_map)
        index_map[i] = original character position for normalized position i
    """
    idx_map = []
    out = []
    
    for i, ch in enumerate(text):
        # Normalize unicode characters
        ch = unicodedata.normalize("NFKC", ch)
        # Keep alphanumerics and spaces
        if re.match(r"[A-Za-z0-9]", ch):
            out.append(ch.lower())
            idx_map.append(i)
        elif ch.isspace():
            if out and out[-1] != ' ':
                out.append(' ')
                idx_map.append(i)
    
    # Collapse multiple spaces
    normalized = re.sub(r'\s+', ' ', ''.join(out)).strip()
    return normalized, idx_map


def clean_text(text: str) -> str:
    """
    Clean text for comparison: lowercase, remove punctuation,
    collapse whitespace.
    
    Args:
        text: Raw input text
        
    Returns:
        Cleaned text string
    """
    # Lowercase
    text = text.lower()
    # Remove special characters, keep alphanumeric and spaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def split_sentences(text: str) -> List[str]:
    """
    Split text into sentences using punctuation-based rules.
    
    Args:
        text: Input text
        
    Returns:
        List of sentence strings
    """
    # Split on sentence-ending punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    # Filter empty sentences
    return [s.strip() for s in sentences if s.strip()]


def tokenize(text: str) -> List[str]:
    """
    Tokenize text into individual words.
    
    Args:
        text: Input text
        
    Returns:
        List of word tokens
    """
    return clean_text(text).split()


def get_ngrams(text: str, n: int = 3) -> List[str]:
    """
    Generate n-grams from text.
    
    Args:
        text: Input text
        n: n-gram size
        
    Returns:
        List of n-gram strings
    """
    tokens = tokenize(text)
    return [' '.join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def read_file(filepath: str) -> str:
    """
    Read a text file and return its contents.
    
    Args:
        filepath: Path to the file
        
    Returns:
        File contents as string
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {filepath}")
    except Exception as e:
        raise Exception(f"Error reading file {filepath}: {e}")


def preprocess_document(text: str) -> dict:
    """
    Full preprocessing pipeline for a document.
    
    Args:
        text: Raw document text
        
    Returns:
        Dictionary with all preprocessed forms
    """
    sentences = split_sentences(text)
    tokens = tokenize(text)
    cleaned = clean_text(text)
    normalized, idx_map = normalize(text)
    
    return {
        'original': text,
        'cleaned': cleaned,
        'normalized': normalized,
        'sentences': sentences,
        'tokens': tokens,
        'idx_map': idx_map,
        'word_count': len(tokens),
        'sentence_count': len(sentences)
    }
