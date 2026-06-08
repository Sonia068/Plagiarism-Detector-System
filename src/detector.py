"""
detector.py - Main Plagiarism Detection Orchestrator
======================================================
Coordinates all stages: preprocessing → exact matching
→ shingling/winnowing → LSH → similarity scoring → report.
"""

import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import preprocess_document, read_file
from src.exact import kmp_find_long_matches, rabin_karp_sentence_match
from src.winnow import winnow_similarity
from src.lsh import MinHasher, LSH
from src.similarity import (
    ngram_set, jaccard_similarity, containment_similarity,
    tfidf_cosine, sentence_similarity_matrix,
    blended_score, coverage_from_matches
)
from src.report import generate_text_report, generate_json_report, get_verdict


def run_detection(original_text: str, submitted_text: str,
                   original_file: str = "original.txt",
                   submitted_file: str = "submitted.txt",
                   min_match_length: int = 20,
                   verbose: bool = True) -> dict:
    """
    Full plagiarism detection pipeline.
    
    Stages:
        1. Text Preprocessing (normalize, tokenize, sentence split)
        2. Exact Matching (KMP, Rabin-Karp)
        3. Winnowing Fingerprints
        4. MinHash + LSH similarity
        5. N-gram Jaccard + TF-IDF Cosine
        6. Sentence-level similarity matrix
        7. Blended score calculation
        8. Verdict assignment
    
    Args:
        original_text: Reference document text
        submitted_text: Submitted document text
        original_file: Display name for original file
        submitted_file: Display name for submitted file
        min_match_length: Minimum char length for exact matches
        verbose: Print stage progress
        
    Returns:
        Complete results dictionary
    """
    
    def log(msg):
        if verbose:
            print(f"  {msg}")
    
    if verbose:
        print("\n" + "="*60)
        print("  PLAGIARISM DETECTOR — RUNNING PIPELINE")
        print("="*60)
    
    # ── STAGE 1: PREPROCESSING ──────────────────────────────────
    log("Stage 1/6: Preprocessing documents...")
    orig_data = preprocess_document(original_text)
    sub_data = preprocess_document(submitted_text)
    
    log(f"  Original: {orig_data['word_count']} words, "
        f"{orig_data['sentence_count']} sentences")
    log(f"  Submitted: {sub_data['word_count']} words, "
        f"{sub_data['sentence_count']} sentences")
    
    # ── STAGE 2: EXACT MATCHING ──────────────────────────────────
    log("Stage 2/6: Running KMP exact matching...")
    exact_matches = kmp_find_long_matches(
        sub_data['cleaned'],
        orig_data['cleaned'],
        min_length=min_match_length
    )
    log(f"  Found {len(exact_matches)} exact matches")
    
    # Sentence-level exact matching via Rabin-Karp hashing
    log("Stage 2b: Rabin-Karp sentence hashing...")
    rk_matches = rabin_karp_sentence_match(
        sub_data['sentences'],
        orig_data['sentences']
    )
    log(f"  Rabin-Karp: {len(rk_matches)} exact sentence matches")
    
    # ── STAGE 3: WINNOWING ───────────────────────────────────────
    log("Stage 3/6: Computing Winnowing fingerprints...")
    winn_result = winnow_similarity(
        sub_data['normalized'],
        orig_data['normalized'],
        k=5, t=9
    )
    log(f"  Winnowing similarity: {winn_result['similarity']:.3f} "
        f"(Jaccard: {winn_result['jaccard']:.3f})")
    
    # ── STAGE 4: MINHASH + LSH ───────────────────────────────────
    log("Stage 4/6: MinHash + LSH similarity...")
    hasher = MinHasher(n=100)
    lsh = LSH(bands=20, rows=5)
    
    orig_tokens = set(orig_data['normalized'].split())
    sub_tokens = set(sub_data['normalized'].split())
    
    orig_sig = hasher.signature(orig_tokens)
    sub_sig = hasher.signature(sub_tokens)
    
    lsh.add("original", orig_sig)
    candidates = lsh.query(sub_sig)
    minhash_jaccard = hasher.jaccard_estimate(sub_sig, orig_sig)
    
    is_candidate = "original" in candidates
    log(f"  MinHash Jaccard estimate: {minhash_jaccard:.3f}")
    log(f"  LSH candidate detected: {is_candidate}")
    
    # ── STAGE 5: N-GRAM JACCARD + TF-IDF ────────────────────────
    log("Stage 5/6: Computing n-gram Jaccard and TF-IDF cosine...")
    sub_ngrams = ngram_set(sub_data['cleaned'], n=4)
    orig_ngrams = ngram_set(orig_data['cleaned'], n=4)
    
    jaccard = jaccard_similarity(sub_ngrams, orig_ngrams)
    containment = containment_similarity(sub_ngrams, orig_ngrams)
    tfidf = tfidf_cosine(sub_data['cleaned'], orig_data['cleaned'])
    
    log(f"  4-gram Jaccard: {jaccard:.3f}")
    log(f"  4-gram Containment: {containment:.3f}")
    log(f"  TF-IDF Cosine: {tfidf:.3f}")
    
    # ── STAGE 6: SENTENCE SIMILARITY MATRIX ─────────────────────
    log("Stage 6/6: Building sentence similarity matrix...")
    sent_matches = sentence_similarity_matrix(
        sub_data['sentences'],
        orig_data['sentences']
    )
    log(f"  Found {len(sent_matches)} sentence pairs above threshold")
    
    # ── SCORING ──────────────────────────────────────────────────
    exact_coverage = coverage_from_matches(
        exact_matches, len(sub_data['cleaned'])
    )
    
    overall = blended_score(
        exact_coverage,
        winn_result['similarity'],
        tfidf,
        jaccard
    )
    
    verdict_label, verdict_explanation = get_verdict(overall)
    
    # ── BUILD RESULTS ─────────────────────────────────────────────
    results = {
        'submitted_file': submitted_file,
        'original_file': original_file,
        'submitted_words': sub_data['word_count'],
        'original_words': orig_data['word_count'],
        'overall_score': overall,
        'verdict': verdict_label,
        'verdict_explanation': verdict_explanation,
        
        # Individual scores
        'exact_coverage': exact_coverage,
        'winnow_similarity': winn_result['similarity'],
        'winnow_jaccard': winn_result['jaccard'],
        'tfidf_score': tfidf,
        'jaccard_score': jaccard,
        'containment_score': containment,
        'minhash_jaccard': minhash_jaccard,
        'lsh_candidate': is_candidate,
        
        # Matches
        'exact_matches': exact_matches,
        'rabin_karp_matches': rk_matches,
        'sentence_matches': sent_matches,
        
        # Stats
        'exact_match_count': len(exact_matches),
        'sentence_match_count': len(sent_matches),
        'sentences_submitted': sub_data['sentence_count'],
        'sentences_original': orig_data['sentence_count'],
    }
    
    if verbose:
        print("\n" + "─"*60)
        print(f"  OVERALL PLAGIARISM SCORE: {overall}%")
        print(f"  VERDICT: {verdict_label}")
        print("─"*60 + "\n")
    
    return results


def detect_from_files(original_path: str, submitted_path: str,
                       output_dir: str = "outputs",
                       verbose: bool = True) -> dict:
    """
    Run plagiarism detection on two files and save reports.
    
    Args:
        original_path: Path to original/reference document
        submitted_path: Path to submitted document
        output_dir: Directory to save output reports
        verbose: Print progress
        
    Returns:
        Complete results dictionary
    """
    original_text = read_file(original_path)
    submitted_text = read_file(submitted_path)
    
    results = run_detection(
        original_text, submitted_text,
        original_file=os.path.basename(original_path),
        submitted_file=os.path.basename(submitted_path),
        verbose=verbose
    )
    
    # Save reports
    os.makedirs(output_dir, exist_ok=True)
    timestamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
    
    text_report_path = os.path.join(output_dir, f"report_{timestamp}.txt")
    json_report_path = os.path.join(output_dir, f"report_{timestamp}.json")
    
    generate_text_report(results, text_report_path)
    generate_json_report(results, json_report_path)
    
    if verbose:
        print(f"  Reports saved:")
        print(f"    Text : {text_report_path}")
        print(f"    JSON : {json_report_path}")
    
    return results
