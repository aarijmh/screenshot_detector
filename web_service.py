from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import os
import json
import uuid
from datetime import datetime
import traceback
from ocr_screenshot import BankingFormAnalyzer

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'webp'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize the OCR analyzer
analyzer = BankingFormAnalyzer()

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'OCR Error Detection Service',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/analyze', methods=['POST'])
def analyze_image():
    """
    Analyze an uploaded image for error messages
    
    Returns:
        JSON response with error detection results
    """
    try:
        # Check if file is present in request
        if 'image' not in request.files:
            return jsonify({
                'error': 'No image file provided',
                'success': False
            }), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({
                'error': 'No file selected',
                'success': False
            }), 400
        
        # Check if file type is allowed
        if not allowed_file(file.filename):
            return jsonify({
                'error': f'File type not allowed. Supported types: {", ".join(ALLOWED_EXTENSIONS)}',
                'success': False
            }), 400
        
        # Generate unique filename
        file_extension = file.filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{uuid.uuid4()}.{file_extension}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save the uploaded file
        file.save(file_path)
        
        try:
            # Analyze the image using the OCR analyzer
            results = analyzer.analyze_form(file_path)
            
            # Format the response
            response = {
                'success': True,
                'analysis_id': str(uuid.uuid4()),
                'timestamp': datetime.now().isoformat(),
                'filename': secure_filename(file.filename),
                'results': {
                    'total_errors_detected': results['total_errors_detected'],
                    'has_errors': results['has_errors'],
                    'errors': results['error_details'],
                    'ocr_confidence': results['ocr_results'].get('confidence_scores', {}),
                    'full_text_preview': results['ocr_results'].get('full_text', '')[:500] if results['ocr_results'].get('full_text') else ''
                }
            }
            
            return jsonify(response)
            
        except Exception as analysis_error:
            return jsonify({
                'error': f'Analysis failed: {str(analysis_error)}',
                'success': False,
                'details': traceback.format_exc()
            }), 500
            
        finally:
            # Clean up uploaded file
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
            except Exception as cleanup_error:
                print(f"Warning: Could not clean up file {file_path}: {cleanup_error}")
    
    except Exception as e:
        return jsonify({
            'error': f'Request processing failed: {str(e)}',
            'success': False
        }), 500

@app.route('/analyze/errors-only', methods=['POST'])
def analyze_errors_only():
    """
    Analyze an uploaded image for error messages only (faster endpoint)
    
    Returns:
        JSON response with only error detection results
    """
    try:
        # Check if file is present in request
        if 'image' not in request.files:
            return jsonify({
                'error': 'No image file provided',
                'success': False
            }), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({
                'error': 'No file selected',
                'success': False
            }), 400
        
        # Check if file type is allowed
        if not allowed_file(file.filename):
            return jsonify({
                'error': f'File type not allowed. Supported types: {", ".join(ALLOWED_EXTENSIONS)}',
                'success': False
            }), 400
        
        # Generate unique filename
        file_extension = file.filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{uuid.uuid4()}.{file_extension}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save the uploaded file
        file.save(file_path)
        
        try:
            # Detect errors only (faster than full analysis)
            errors = analyzer.detect_error_messages(file_path)
            
            # Format the response
            response = {
                'success': True,
                'analysis_id': str(uuid.uuid4()),
                'timestamp': datetime.now().isoformat(),
                'filename': secure_filename(file.filename),
                'results': {
                    'total_errors_detected': len(errors),
                    'has_errors': len(errors) > 0,
                    'errors': errors
                }
            }
            
            return jsonify(response)
            
        except Exception as analysis_error:
            return jsonify({
                'error': f'Error detection failed: {str(analysis_error)}',
                'success': False,
                'details': traceback.format_exc()
            }), 500
            
        finally:
            # Clean up uploaded file
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
            except Exception as cleanup_error:
                print(f"Warning: Could not clean up file {file_path}: {cleanup_error}")
    
    except Exception as e:
        return jsonify({
            'error': f'Request processing failed: {str(e)}',
            'success': False
        }), 500

@app.route('/api/docs')
def api_docs():
    """API documentation endpoint"""
    docs = {
        'service': 'OCR Error Detection Web Service',
        'version': '1.0.0',
        'endpoints': {
            '/': {
                'method': 'GET',
                'description': 'Main page with web interface'
            },
            '/health': {
                'method': 'GET',
                'description': 'Health check endpoint',
                'response': {
                    'status': 'string',
                    'service': 'string',
                    'timestamp': 'string (ISO format)'
                }
            },
            '/analyze': {
                'method': 'POST',
                'description': 'Full analysis of uploaded image including OCR and error detection',
                'parameters': {
                    'image': 'file (required) - Image file to analyze'
                },
                'supported_formats': list(ALLOWED_EXTENSIONS),
                'max_file_size': '16MB',
                'response': {
                    'success': 'boolean',
                    'analysis_id': 'string',
                    'timestamp': 'string (ISO format)',
                    'filename': 'string',
                    'results': {
                        'total_errors_detected': 'integer',
                        'has_errors': 'boolean',
                        'errors': 'array of error objects',
                        'ocr_confidence': 'object with confidence statistics',
                        'full_text_preview': 'string (first 500 chars of OCR text)'
                    }
                }
            },
            '/analyze/errors-only': {
                'method': 'POST',
                'description': 'Fast error detection only (no full OCR)',
                'parameters': {
                    'image': 'file (required) - Image file to analyze'
                },
                'supported_formats': list(ALLOWED_EXTENSIONS),
                'max_file_size': '16MB',
                'response': {
                    'success': 'boolean',
                    'analysis_id': 'string',
                    'timestamp': 'string (ISO format)',
                    'filename': 'string',
                    'results': {
                        'total_errors_detected': 'integer',
                        'has_errors': 'boolean',
                        'errors': 'array of error objects'
                    }
                }
            }
        },
        'error_object_structure': {
            'id': 'string or integer - Unique identifier for the error',
            'text': 'string - Detected error message text',
            'position': {
                'x': 'integer - X coordinate',
                'y': 'integer - Y coordinate', 
                'width': 'integer - Width of error region',
                'height': 'integer - Height of error region'
            },
            'confidence': 'integer - Confidence score (0-100)',
            'detection_method': 'string - Method used to detect the error'
        }
    }
    
    return jsonify(docs)

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({
        'error': 'File too large. Maximum size is 16MB.',
        'success': False
    }), 413

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Endpoint not found',
        'success': False,
        'available_endpoints': ['/health', '/analyze', '/analyze/errors-only', '/api/docs']
    }), 404

@app.errorhandler(500)
def internal_error(e):
    """Handle internal server errors"""
    return jsonify({
        'error': 'Internal server error',
        'success': False
    }), 500

if __name__ == '__main__':
    print("Starting OCR Error Detection Web Service...")
    print("Available endpoints:")
    print("  GET  /           - Web interface")
    print("  GET  /health     - Health check")
    print("  POST /analyze    - Full image analysis")
    print("  POST /analyze/errors-only - Fast error detection")
    print("  GET  /api/docs   - API documentation")
    print("\nService will be available at: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
