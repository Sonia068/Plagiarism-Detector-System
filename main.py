#!/usr/bin/env python3
"""
main.py - Plagiarism Detector Command Line Interface
=====================================================
Entry point for the Plagiarism Detector.

Usage:
    python main.py                          # Interactive mode
    python main.py -o original.txt -s submitted.txt
    python main.py --help
    
    # Launch web dashboard:
    python main.py --web
"""

import argparse
import os
import sys
import json


def print_banner():
    """Print the application banner."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║         PLAGIARISM DETECTOR — String Matching Algorithms     ║
║         KMP · Rabin-Karp · Winnowing · MinHash · LSH         ║
╚══════════════════════════════════════════════════════════════╝
""")


def print_score_bar(score: int) -> str:
    """Print a visual score bar."""
    filled = int(score / 5)
    bar = "█" * filled + "░" * (20 - filled)
    
    if score < 15:
        color = "\033[92m"  # Green
    elif score < 35:
        color = "\033[93m"  # Yellow
    elif score < 60:
        color = "\033[33m"  # Orange
    else:
        color = "\033[91m"  # Red
    
    reset = "\033[0m"
    return f"  {color}[{bar}] {score}%{reset}"


def cli_detect(original_path: str, submitted_path: str,
               output_dir: str = "outputs", verbose: bool = True) -> dict:
    """Run detection from CLI."""
    from src.detector import detect_from_files
    
    if not os.path.exists(original_path):
        print(f"  ✗ Original file not found: {original_path}")
        sys.exit(1)
    if not os.path.exists(submitted_path):
        print(f"  ✗ Submitted file not found: {submitted_path}")
        sys.exit(1)
    
    print(f"  Original  : {original_path}")
    print(f"  Submitted : {submitted_path}")
    print()
    
    results = detect_from_files(
        original_path, submitted_path,
        output_dir=output_dir,
        verbose=verbose
    )
    
    # Print visual summary
    print("\n" + "═"*62)
    print("  DETECTION SUMMARY")
    print("═"*62)
    print(f"\n  Plagiarism Score:")
    print(print_score_bar(results['overall_score']))
    print(f"\n  Verdict: {results['verdict']}")
    print(f"\n  Algorithm Breakdown:")
    print(f"    Exact Coverage   : {results['exact_coverage']*100:.1f}%")
    print(f"    Winnowing        : {results['winnow_similarity']*100:.1f}%")
    print(f"    TF-IDF Cosine    : {results['tfidf_score']*100:.1f}%")
    print(f"    N-gram Jaccard   : {results['jaccard_score']*100:.1f}%")
    print(f"\n  Matches Found:")
    print(f"    Exact phrases    : {results['exact_match_count']}")
    print(f"    Similar sentences: {results['sentence_match_count']}")
    
    if results['sentence_matches']:
        print("\n  Top Matching Sentences:")
        for m in results['sentence_matches'][:3]:
            score = int(m['combined_score'] * 100)
            print(f"\n    [{score}%] SUBMITTED : {m['sub_sentence'][:70]}...")
            print(f"           REFERENCE : {m['ref_sentence'][:70]}...")
    
    print("\n" + "═"*62)
    
    return results


def interactive_mode():
    """Run interactive CLI mode."""
    print_banner()
    print("  Interactive Mode — Enter file paths below\n")
    
    # List available documents
    docs_dir = "documents"
    if os.path.exists(docs_dir):
        files = [f for f in os.listdir(docs_dir) if f.endswith('.txt')]
        if files:
            print(f"  Available documents in '{docs_dir}/':")
            for f in files:
                print(f"    • {f}")
            print()
    
    original = input("  Enter path to ORIGINAL document [documents/original.txt]: ").strip()
    if not original:
        original = "documents/original.txt"
    
    submitted = input("  Enter path to SUBMITTED document [documents/submitted.txt]: ").strip()
    if not submitted:
        submitted = "documents/submitted.txt"
    
    output_dir = input("  Output directory [outputs]: ").strip()
    if not output_dir:
        output_dir = "outputs"
    
    print()
    cli_detect(original, submitted, output_dir)


def launch_web():
    """Launch the web dashboard."""
    try:
        import flask
    except ImportError:
        print("  Installing Flask for web dashboard...")
        os.system(f"{sys.executable} -m pip install flask --quiet")
    
    from web_app import app
    print("\n  🌐 Starting Web Dashboard at http://localhost:5000")
    print("  Press Ctrl+C to stop\n")
    app.run(debug=False, port=5000)


def main():
    parser = argparse.ArgumentParser(
        description="Plagiarism Detector using String Matching Algorithms",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                     # Interactive mode
  python main.py -o documents/original.txt -s documents/submitted.txt
  python main.py -o orig.txt -s sub.txt -d reports  # Custom output dir
  python main.py --web                               # Launch dashboard
        """
    )
    
    parser.add_argument('-o', '--original', help='Path to original/reference document')
    parser.add_argument('-s', '--submitted', help='Path to submitted document')
    parser.add_argument('-d', '--output-dir', default='outputs', help='Output directory (default: outputs)')
    parser.add_argument('--web', action='store_true', help='Launch web dashboard')
    parser.add_argument('-q', '--quiet', action='store_true', help='Suppress progress output')
    
    args = parser.parse_args()
    
    print_banner()
    
    if args.web:
        launch_web()
    elif args.original and args.submitted:
        cli_detect(args.original, args.submitted,
                   output_dir=args.output_dir,
                   verbose=not args.quiet)
    else:
        interactive_mode()


if __name__ == '__main__':
    main()
