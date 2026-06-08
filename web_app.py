"""
web_app.py - Flask Web Dashboard Backend
=========================================
Provides REST API endpoints for the plagiarism detection
web dashboard.
"""

import os
import sys
import json
import tempfile

# Ensure src is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, send_from_directory

from src.detector import run_detection
from src.report import generate_text_report, generate_json_report

app = Flask(__name__, static_folder='static', static_url_path='')


@app.route('/')
def index():
    """Serve the main dashboard page."""
    return send_from_directory('static', 'index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    Analyze two documents for plagiarism.
    
    Request body (JSON):
        {
            "original_text": "...",
            "submitted_text": "...",
            "original_name": "original.txt",    (optional)
            "submitted_name": "submitted.txt"   (optional)
        }
    
    OR multipart form with files:
        original_file: <file>
        submitted_file: <file>
    
    Returns:
        JSON with full detection results
    """
    try:
        # Handle JSON body
        if request.is_json:
            data = request.get_json()
            original_text = data.get('original_text', '').strip()
            submitted_text = data.get('submitted_text', '').strip()
            original_name = data.get('original_name', 'original.txt')
            submitted_name = data.get('submitted_name', 'submitted.txt')
        
        # Handle file upload
        elif 'original_file' in request.files:
            orig_file = request.files['original_file']
            sub_file = request.files['submitted_file']
            original_text = orig_file.read().decode('utf-8', errors='ignore')
            submitted_text = sub_file.read().decode('utf-8', errors='ignore')
            original_name = orig_file.filename
            submitted_name = sub_file.filename
        
        else:
            return jsonify({'error': 'No document data provided'}), 400
        
        if not original_text or not submitted_text:
            return jsonify({'error': 'Both documents must have content'}), 400
        
        if len(original_text) < 20 or len(submitted_text) < 20:
            return jsonify({'error': 'Documents must be at least 20 characters'}), 400
        
        # Run detection
        results = run_detection(
            original_text, submitted_text,
            original_file=original_name,
            submitted_file=submitted_name,
            verbose=False
        )
        
        # Convert to JSON-serializable format
        serializable = {
            'original_file': results['original_file'],
            'submitted_file': results['submitted_file'],
            'overall_score': results['overall_score'],
            'verdict': results['verdict'],
            'verdict_explanation': results['verdict_explanation'],
            'scores': {
                'exact_coverage': round(results['exact_coverage'] * 100, 1),
                'winnow_similarity': round(results['winnow_similarity'] * 100, 1),
                'tfidf_cosine': round(results['tfidf_score'] * 100, 1),
                'ngram_jaccard': round(results['jaccard_score'] * 100, 1),
                'minhash_jaccard': round(results['minhash_jaccard'] * 100, 1),
            },
            'stats': {
                'submitted_words': results['submitted_words'],
                'original_words': results['original_words'],
                'exact_matches': results['exact_match_count'],
                'sentence_matches': results['sentence_match_count'],
            },
            'exact_matches': [
                {
                    'text': m.get('matched_text', '')[:200],
                    'word_count': m.get('word_count', 0),
                    'length': m.get('length', 0),
                }
                for m in results['exact_matches'][:15]
            ],
            'sentence_matches': [
                {
                    'sub_sentence': m.get('sub_sentence', ''),
                    'ref_sentence': m.get('ref_sentence', ''),
                    'similarity': round(m.get('combined_score', 0) * 100, 1),
                    'jaccard': round(m.get('jaccard', 0), 3),
                    'tfidf': round(m.get('tfidf', 0), 3),
                    'containment': round(m.get('containment', 0), 3),
                }
                for m in sorted(
                    results['sentence_matches'],
                    key=lambda x: x.get('combined_score', 0),
                    reverse=True
                )[:15]
            ]
        }
        
        return jsonify(serializable)
    
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/api/sample', methods=['GET'])
def get_sample():
    """Return sample documents for demo purposes."""
    original = open('documents/original.txt').read() if os.path.exists('documents/original.txt') else ""
    submitted = open('documents/submitted.txt').read() if os.path.exists('documents/submitted.txt') else ""
    return jsonify({'original': original, 'submitted': submitted})


@app.route('/api/report', methods=['POST'])
def download_report():
    """Generate and return a text report."""
    try:
        data = request.get_json()
        results = data.get('results', {})
        report = generate_text_report(results)
        
        from flask import Response
        return Response(
            report,
            mimetype='text/plain',
            headers={'Content-Disposition': 'attachment; filename=plagiarism_report.txt'}
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
