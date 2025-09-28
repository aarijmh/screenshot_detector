import os
import sys
from flask import Flask, render_template, request, jsonify
import pytesseract
from PIL import Image
import numpy as np
import cv2
import json

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)

# Point to the bundled Tesseract executable
# This assumes a 'tesseract' folder is in the same directory as the executable
# On Windows, this would be 'tesseract/tesseract.exe'
tesseract_cmd = resource_path(os.path.join('tesseract', 'tesseract.exe'))
if os.path.exists(tesseract_cmd):
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

# Point to the correct templates folder
template_folder = resource_path('templates')
app = Flask(__name__, template_folder=template_folder)

# Simple keyword-based error detection
ERROR_KEYWORDS = ['error', 'failed', 'exception', 'warning', 'traceback', 'denied', 'refused']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health')
def health_check():
    return jsonify({'status': 'ok', 'message': 'Service is running'})

@app.route('/analyze', methods=['POST'])
def analyze_full():
    return process_image(full_analysis=True)

@app.route('/analyze/errors-only', methods=['POST'])
def analyze_errors_only():
    return process_image(full_analysis=False)

def process_image(full_analysis):
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'No image file provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No image selected'}), 400

    try:
        img = Image.open(file.stream)
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        # Use Pytesseract to get detailed data
        data = pytesseract.image_to_data(img_cv, output_type=pytesseract.Output.DICT)
        
        errors_found = []
        num_words = len(data['text'])
        total_conf = 0
        word_count = 0

        for i in range(num_words):
            text = data['text'][i].strip()
            conf = int(data['conf'][i])

            if conf > 0: # Consider only words with some confidence
                total_conf += conf
                word_count += 1

            if text.lower() in ERROR_KEYWORDS and conf > 40: # Arbitrary confidence threshold
                (x, y, w, h) = (data['left'][i], data['top'][i], data['width'][i], data['height'][i])
                errors_found.append({
                    'id': len(errors_found) + 1,
                    'text': text,
                    'position': {'x': x, 'y': y, 'width': w, 'height': h},
                    'confidence': conf,
                    'detection_method': 'Keyword Match'
                })

        avg_confidence = (total_conf / word_count) if word_count > 0 else 0
        
        results = {
            'total_errors_detected': len(errors_found),
            'has_errors': len(errors_found) > 0,
            'errors': errors_found
        }

        if full_analysis:
            full_text = pytesseract.image_to_string(img_cv)
            results['ocr_confidence'] = {
                'average': avg_confidence,
                'total_words': word_count
            }
            results['full_text_preview'] = full_text[:500]

        return jsonify({'success': True, 'results': results})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
