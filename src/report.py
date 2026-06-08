"""
report.py - Report Generation Module
======================================
Generates plagiarism detection reports in text,
JSON, and HTML formats.
"""

import json
import os
from datetime import datetime
from typing import List, Dict, Any


def generate_text_report(results: dict, output_path: str = None) -> str:
    """
    Generate a detailed plain-text plagiarism report.
    
    Args:
        results: Detection results dictionary
        output_path: Optional path to save the report
        
    Returns:
        Report as a string
    """
    sep = "=" * 70
    thin = "-" * 70
    
    lines = [
        sep,
        "         PLAGIARISM DETECTION REPORT",
        f"         Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        sep,
        "",
        "SUMMARY",
        thin,
        f"  Submitted Document : {results.get('submitted_file', 'N/A')}",
        f"  Reference Document : {results.get('original_file', 'N/A')}",
        f"  Submitted Words    : {results.get('submitted_words', 0)}",
        f"  Reference Words    : {results.get('original_words', 0)}",
        "",
        f"  ┌──────────────────────────────────────┐",
        f"  │  PLAGIARISM SCORE: {results.get('overall_score', 0):>3d}%              │",
        f"  │  Verdict: {results.get('verdict', 'UNKNOWN'):<29s}│",
        f"  └──────────────────────────────────────┘",
        "",
        "ALGORITHM SCORES",
        thin,
        f"  Exact Match Coverage   : {results.get('exact_coverage', 0)*100:.1f}%",
        f"  Winnowing Similarity   : {results.get('winnow_similarity', 0)*100:.1f}%",
        f"  TF-IDF Cosine          : {results.get('tfidf_score', 0)*100:.1f}%",
        f"  N-gram Jaccard         : {results.get('jaccard_score', 0)*100:.1f}%",
        "",
        "EXACT MATCHES FOUND (KMP / Rabin-Karp)",
        thin,
    ]
    
    exact_matches = results.get('exact_matches', [])
    if exact_matches:
        for i, m in enumerate(exact_matches[:15], 1):
            lines.append(f"  [{i:02d}] Words: {m.get('word_count', 0)} | "
                         f"Chars: {m.get('length', 0)}")
            text = m.get('matched_text', '')
            if len(text) > 80:
                text = text[:77] + '...'
            lines.append(f"       \"{text}\"")
            lines.append("")
    else:
        lines.append("  No exact matches found.")
        lines.append("")
    
    lines += [
        "SENTENCE-LEVEL SIMILARITY",
        thin,
    ]
    
    sent_matches = results.get('sentence_matches', [])
    if sent_matches:
        for i, m in enumerate(sent_matches[:10], 1):
            score_pct = int(m.get('combined_score', 0) * 100)
            lines.append(f"  [{i:02d}] Similarity: {score_pct}%")
            
            sub = m.get('sub_sentence', '')
            ref = m.get('ref_sentence', '')
            if len(sub) > 75: sub = sub[:72] + '...'
            if len(ref) > 75: ref = ref[:72] + '...'
            
            lines.append(f"       SUBMITTED : {sub}")
            lines.append(f"       REFERENCE : {ref}")
            lines.append(f"       Jaccard={m.get('jaccard',0):.2f}  "
                         f"TF-IDF={m.get('tfidf',0):.2f}  "
                         f"Containment={m.get('containment',0):.2f}")
            lines.append("")
    else:
        lines.append("  No significant sentence matches found.")
        lines.append("")
    
    lines += [
        "VERDICT EXPLANATION",
        thin,
        f"  {results.get('verdict_explanation', '')}",
        "",
        sep,
        "  END OF REPORT",
        sep,
    ]
    
    report = '\n'.join(lines)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
    
    return report


def generate_json_report(results: dict, output_path: str = None) -> str:
    """
    Generate a structured JSON report for programmatic use.
    
    Args:
        results: Detection results dictionary
        output_path: Optional path to save the JSON
        
    Returns:
        JSON string
    """
    report_data = {
        'metadata': {
            'generated_at': datetime.now().isoformat(),
            'submitted_file': results.get('submitted_file', ''),
            'original_file': results.get('original_file', '')
        },
        'scores': {
            'overall': results.get('overall_score', 0),
            'exact_coverage': round(results.get('exact_coverage', 0), 4),
            'winnow_similarity': round(results.get('winnow_similarity', 0), 4),
            'tfidf_cosine': round(results.get('tfidf_score', 0), 4),
            'ngram_jaccard': round(results.get('jaccard_score', 0), 4)
        },
        'verdict': results.get('verdict', 'UNKNOWN'),
        'verdict_explanation': results.get('verdict_explanation', ''),
        'stats': {
            'submitted_words': results.get('submitted_words', 0),
            'original_words': results.get('original_words', 0),
            'exact_match_count': len(results.get('exact_matches', [])),
            'sentence_match_count': len(results.get('sentence_matches', []))
        },
        'exact_matches': results.get('exact_matches', [])[:20],
        'sentence_matches': [
            {k: v for k, v in m.items() if k != 'sub_index'}
            for m in results.get('sentence_matches', [])[:20]
        ]
    }
    
    json_str = json.dumps(report_data, indent=2, ensure_ascii=False)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(json_str)
    
    return json_str


def get_verdict(score: int) -> tuple:
    """
    Determine verdict and explanation from plagiarism score.
    
    Args:
        score: Plagiarism score 0-100
        
    Returns:
        (verdict_label, explanation) tuple
    """
    if score < 15:
        return (
            "✅ ORIGINAL",
            "The document appears to be original. "
            "Similarity is within acceptable limits (citations, common phrases)."
        )
    elif score < 35:
        return (
            "⚠️  LOW SIMILARITY",
            "Some matching content detected. "
            "Review the highlighted sections. May include common phrases or acceptable paraphrasing."
        )
    elif score < 60:
        return (
            "🔶 MODERATE PLAGIARISM",
            "Significant matching content found. "
            "Multiple sentences or phrases match the reference document. "
            "Further review required."
        )
    elif score < 80:
        return (
            "🔴 HIGH PLAGIARISM",
            "Large portions of the submitted document match the reference. "
            "This indicates substantial copying with possible minor rewording."
        )
    else:
        return (
            "❌ SEVERE PLAGIARISM",
            "The document is nearly identical to the reference. "
            "Most content is directly copied or minimally altered."
        )
