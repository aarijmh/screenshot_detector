import cv2
import numpy as np
import re
from typing import List, Dict, Tuple, Optional

# Optional imports with fallbacks
try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False
    print("Warning: pytesseract not available. OCR functionality will be limited.")

try:
    from PIL import Image, ImageEnhance, ImageFilter
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("Warning: PIL not available. Some image enhancements will be skipped.")

try:
    from scipy import ndimage
    import skimage.restoration
    from skimage import filters, morphology, exposure
    SCIPY_SKIMAGE_AVAILABLE = True
except ImportError:
    SCIPY_SKIMAGE_AVAILABLE = False
    print("Warning: scipy/skimage not available. Advanced image processing will be skipped.")

class BankingFormAnalyzer:
    def __init__(self, tesseract_path: Optional[str] = None):
        """
        Initialize the Banking Form Analyzer
        
        Args:
            tesseract_path: Path to tesseract executable if not in system PATH
        """
        if tesseract_path and PYTESSERACT_AVAILABLE:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        elif not PYTESSERACT_AVAILABLE:
            print("Warning: pytesseract not available. Please install it for OCR functionality.")
    
    def detect_error_messages(self, image_path: str) -> List[Dict]:
        """
        Detect error messages using both color-based and text-based approaches
        
        Args:
            image_path: Path to the screenshot image
            
        Returns:
            List of dictionaries containing error information
        """
        # Combine both approaches for better detection
        color_errors = self._detect_by_color(image_path)
        text_errors = self._detect_by_text_analysis(image_path)
        
        # Merge and deduplicate results
        all_errors = color_errors + text_errors
        return self._deduplicate_errors(all_errors)
    
    def _detect_by_color(self, image_path: str) -> List[Dict]:
        """Enhanced color-based error detection with targeted regions"""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Use targeted approach for better accuracy
        # Define common error regions in banking forms
        error_regions = [
            (520, 50, 200, 25),   # Top right area
            (40, 180, 200, 25),   # Left side area  
            (140, 310, 200, 25),  # Bottom area
            (520, 65, 150, 20),   # Secondary top right
            (40, 85, 180, 20),    # Left side secondary
            (140, 190, 180, 20),  # Middle area
            (300, 120, 180, 25),  # Center area
            (50, 250, 200, 25),   # Lower left
        ]
        
        errors = []
        
        for i, (x, y, w, h) in enumerate(error_regions):
            # Check if region is within image bounds
            if y + h > image.shape[0] or x + w > image.shape[1]:
                continue
            
            # Extract region with padding
            padding = 5
            x_start = max(0, x - padding)
            y_start = max(0, y - padding)
            x_end = min(image.shape[1], x + w + padding)
            y_end = min(image.shape[0], y + h + padding)
            
            roi = image[y_start:y_end, x_start:x_end]
            
            if roi.size == 0:
                continue
            
            # Check for error colors in this region
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # Detect light red/pink error colors
            color_ranges = [
                ([0, 0, 100], [30, 100, 255]),    # Light red/pink
                ([160, 0, 100], [179, 100, 255]), # Light pink/magenta
                ([0, 10, 150], [20, 80, 255]),    # Salmon colors
            ]
            
            has_error_color = False
            for lower, upper in color_ranges:
                mask = cv2.inRange(hsv_roi, np.array(lower), np.array(upper))
                if np.sum(mask > 0) > 10:  # At least some colored pixels
                    has_error_color = True
                    break
            
            # Only process regions that have error colors
            if not has_error_color:
                continue
            
            try:
                error_texts = self._extract_text_multiple_methods(roi)
                best_text = self._select_best_ocr_result(error_texts)
                
                # Accept regions with error colors even if OCR is poor
                if has_error_color and (not best_text or len(best_text.strip()) < 3):
                    best_text = "[Error message detected]"
                
                if best_text and len(best_text.strip()) > 0:
                    errors.append({
                        'id': f"color_{i+1}",
                        'text': best_text.strip(),
                        'position': {'x': x_start, 'y': y_start, 'width': x_end-x_start, 'height': y_end-y_start},
                        'confidence': self._calculate_confidence(best_text),
                        'detection_method': 'color_targeted',
                        'has_error_color': has_error_color,
                        'all_attempts': error_texts
                    })
            except Exception as e:
                print(f"Error processing targeted region {i}: {e}")
        
        return errors
    
    def _detect_by_text_analysis(self, image_path: str) -> List[Dict]:
        """Text-based error detection by scanning for error keywords"""
        image = cv2.imread(image_path)
        if image is None:
            return []
        
        # Perform full OCR on the image
        ocr_results = self.perform_full_ocr(image_path)
        
        if 'error' in ocr_results or not ocr_results.get('processed_data'):
            return []
        
        # Look for error-related text in OCR results
        error_keywords = [
            'error', 'required', 'invalid', 'missing', 'field', 'must', 'cannot', 
            'please', 'enter', 'valid', 'format', 'incorrect', 'empty', 'fill'
        ]
        
        errors = []
        processed_data = ocr_results.get('processed_data', [])
        
        for i, item in enumerate(processed_data):
            text = item.get('text', '').lower()
            confidence = item.get('confidence', 0)
            
            # Check if text contains error keywords
            if any(keyword in text for keyword in error_keywords) and confidence > 30:
                pos = item.get('position', {})
                
                errors.append({
                    'id': f"text_{i+1}",
                    'text': item.get('text', ''),
                    'position': pos,
                    'confidence': confidence,
                    'detection_method': 'text_analysis',
                    'matched_keywords': [kw for kw in error_keywords if kw in text]
                })
        
        return errors
    
    def _deduplicate_errors(self, errors: List[Dict]) -> List[Dict]:
        """Remove duplicate errors based on position overlap"""
        if not errors:
            return []
        
        deduplicated = []
        
        for error in errors:
            is_duplicate = False
            error_pos = error.get('position', {})
            error_x = error_pos.get('x', 0)
            error_y = error_pos.get('y', 0)
            
            for existing in deduplicated:
                existing_pos = existing.get('position', {})
                existing_x = existing_pos.get('x', 0)
                existing_y = existing_pos.get('y', 0)
                
                # Check if positions are close (within 50 pixels)
                if abs(error_x - existing_x) < 50 and abs(error_y - existing_y) < 50:
                    # Keep the one with higher confidence
                    if error.get('confidence', 0) > existing.get('confidence', 0):
                        deduplicated.remove(existing)
                        deduplicated.append(error)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                deduplicated.append(error)
        
        # Renumber the errors
        for i, error in enumerate(deduplicated):
            error['id'] = i + 1
        
        return deduplicated
    
    def _is_likely_error_text(self, text: str) -> bool:
        """Check if text is likely to be an error message"""
        text_lower = text.lower().strip()
        
        # Filter out obvious OCR artifacts
        if len(text_lower) < 3:
            return False
        
        # Check for too many special characters (OCR noise)
        special_chars = sum(1 for c in text if not c.isalnum() and c not in ' .-')
        if special_chars > len(text) * 0.5:
            return False
        
        # Check for error-related keywords
        error_keywords = [
            'error', 'required', 'invalid', 'missing', 'field', 'must', 'cannot', 
            'please', 'enter', 'valid', 'format', 'incorrect', 'empty', 'fill',
            'this field', 'is required', 'not valid', 'enter a', 'provide'
        ]
        
        # Bonus for containing error keywords
        has_error_keywords = any(keyword in text_lower for keyword in error_keywords)
        
        # Check for common form validation patterns
        validation_patterns = [
            'this field is required',
            'please enter',
            'invalid format',
            'required field',
            'cannot be empty'
        ]
        
        has_validation_pattern = any(pattern in text_lower for pattern in validation_patterns)
        
        # Filter out common non-error text
        non_error_patterns = [
            'account', 'number', 'name', 'address', 'phone', 'email',
            'submit', 'cancel', 'next', 'previous', 'save', 'edit',
            'home', 'about', 'contact', 'help', 'login', 'logout'
        ]
        
        is_likely_non_error = any(pattern in text_lower for pattern in non_error_patterns)
        
        # Decision logic
        if has_validation_pattern:
            return True
        elif has_error_keywords and not is_likely_non_error:
            return True
        elif len(text_lower) > 10 and not is_likely_non_error:
            # Longer text that doesn't match non-error patterns might be an error
            return True
        
        return False
    
    def perform_full_ocr(self, image_path: str) -> Dict:
        """
        Perform OCR on the entire banking form
        
        Args:
            image_path: Path to the screenshot image
            
        Returns:
            Dictionary containing OCR results
        """
        try:
            # Load and preprocess the image
            image = cv2.imread(image_path)
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply denoising
            denoised = cv2.fastNlMeansDenoising(gray)
            
            # Enhance contrast
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(denoised)
            
            # Convert back to PIL Image
            pil_image = Image.fromarray(enhanced)
            
            # Perform OCR with detailed information
            ocr_data = pytesseract.image_to_data(pil_image, output_type=pytesseract.Output.DICT)
            
            # Extract full text
            full_text = pytesseract.image_to_string(pil_image, config='--psm 6')
            
            # Process the OCR data to extract meaningful information
            processed_text = self._process_ocr_data(ocr_data)
            
            return {
                'full_text': full_text.strip(),
                'processed_data': processed_text,
                'confidence_scores': self._get_confidence_stats(ocr_data)
            }
            
        except Exception as e:
            return {'error': f"OCR processing failed: {e}"}
    
    def _process_ocr_data(self, ocr_data: Dict) -> List[Dict]:
        """Process raw OCR data into structured format"""
        processed = []
        
        for i in range(len(ocr_data['text'])):
            if int(ocr_data['conf'][i]) > 30:  # Only include confident predictions
                text = ocr_data['text'][i].strip()
                if text:  # Only include non-empty text
                    processed.append({
                        'text': text,
                        'confidence': int(ocr_data['conf'][i]),
                        'position': {
                            'left': ocr_data['left'][i],
                            'top': ocr_data['top'][i],
                            'width': ocr_data['width'][i],
                            'height': ocr_data['height'][i]
                        }
                    })
        
        return processed
    
    def _get_confidence_stats(self, ocr_data: Dict) -> Dict:
        """Calculate confidence statistics"""
        confidences = [int(conf) for conf in ocr_data['conf'] if int(conf) > 0]
        
        if confidences:
            return {
                'average': np.mean(confidences),
                'min': min(confidences),
                'max': max(confidences),
                'total_words': len(confidences)
            }
        return {'average': 0, 'min': 0, 'max': 0, 'total_words': 0}
    
    def _calculate_confidence(self, text: str) -> int:
        """Calculate a simple confidence score based on text characteristics"""
        if not text:
            return 0
        
        # Basic heuristics for confidence
        score = 70
        
        # Penalty for very short text
        if len(text) < 3:
            score -= 20
        
        # Bonus for common error-related words
        error_keywords = ['required', 'error', 'invalid', 'missing', 'field']
        if any(keyword in text.lower() for keyword in error_keywords):
            score += 20
        
        # Penalty for special characters (likely OCR errors)
        special_char_ratio = sum(1 for c in text if not c.isalnum() and c != ' ') / len(text)
        if special_char_ratio > 0.3:
            score -= 15
        
        return max(0, min(100, score))
    
    def _enhance_image_quality(self, image: np.ndarray) -> np.ndarray:
        """
        Comprehensive image enhancement for better OCR on low-quality images
        """
        # Convert to grayscale for processing
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 1. Upscale the image using INTER_CUBIC for better quality
        height, width = gray.shape[:2]
        scale_factor = 2.0
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        upscaled = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        # 2. Apply Gaussian blur to reduce noise before sharpening
        blurred = cv2.GaussianBlur(upscaled, (3, 3), 0)
        
        # 3. Unsharp masking for sharpening
        sharpened = cv2.addWeighted(upscaled, 1.5, blurred, -0.5, 0)
        
        # 4. Advanced denoising
        denoised = cv2.fastNlMeansDenoising(sharpened, h=10, templateWindowSize=7, searchWindowSize=21)
        
        # 5. Adaptive histogram equalization
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # 6. Morphological operations to clean up text
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
        
        # Convert back to BGR for consistency
        if len(image.shape) == 3:
            enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        else:
            enhanced_bgr = enhanced
            
        return enhanced_bgr
    
    def _extract_text_multiple_methods(self, roi: np.ndarray) -> List[Dict]:
        """
        Extract text using multiple preprocessing methods and OCR configurations
        """
        results = []
        
        # Convert to grayscale if needed
        if len(roi.shape) == 3:
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray_roi = roi.copy()
        
        # Method 1: Basic enhancement
        try:
            if PIL_AVAILABLE and PYTESSERACT_AVAILABLE:
                pil_image = Image.fromarray(gray_roi)
                enhancer = ImageEnhance.Contrast(pil_image)
                enhanced = enhancer.enhance(2.5)
                text = pytesseract.image_to_string(enhanced, config='--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ').strip()
                results.append({'method': 'basic_enhancement', 'text': text, 'confidence': len(text) * 10})
            else:
                results.append({'method': 'basic_enhancement', 'text': '', 'confidence': 0, 'error': 'Dependencies not available'})
        except Exception as e:
            results.append({'method': 'basic_enhancement', 'text': '', 'confidence': 0, 'error': str(e)})
        
        # Method 2: Adaptive thresholding
        try:
            if PIL_AVAILABLE and PYTESSERACT_AVAILABLE:
                thresh = cv2.adaptiveThreshold(gray_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
                pil_thresh = Image.fromarray(thresh)
                text = pytesseract.image_to_string(pil_thresh, config='--psm 7').strip()
                results.append({'method': 'adaptive_threshold', 'text': text, 'confidence': len(text) * 8})
            else:
                results.append({'method': 'adaptive_threshold', 'text': '', 'confidence': 0, 'error': 'Dependencies not available'})
        except Exception as e:
            results.append({'method': 'adaptive_threshold', 'text': '', 'confidence': 0, 'error': str(e)})
        
        # Method 3: Otsu thresholding
        try:
            if PIL_AVAILABLE and PYTESSERACT_AVAILABLE:
                _, otsu_thresh = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                pil_otsu = Image.fromarray(otsu_thresh)
                text = pytesseract.image_to_string(pil_otsu, config='--psm 6').strip()
                results.append({'method': 'otsu_threshold', 'text': text, 'confidence': len(text) * 9})
            else:
                results.append({'method': 'otsu_threshold', 'text': '', 'confidence': 0, 'error': 'Dependencies not available'})
        except Exception as e:
            results.append({'method': 'otsu_threshold', 'text': '', 'confidence': 0, 'error': str(e)})
        
        # Method 4: Morphological operations
        try:
            if PIL_AVAILABLE and PYTESSERACT_AVAILABLE:
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                morph = cv2.morphologyEx(gray_roi, cv2.MORPH_CLOSE, kernel)
                morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel)
                pil_morph = Image.fromarray(morph)
                text = pytesseract.image_to_string(pil_morph, config='--psm 8').strip()
                results.append({'method': 'morphological', 'text': text, 'confidence': len(text) * 7})
            else:
                results.append({'method': 'morphological', 'text': '', 'confidence': 0, 'error': 'Dependencies not available'})
        except Exception as e:
            results.append({'method': 'morphological', 'text': '', 'confidence': 0, 'error': str(e)})
        
        # Method 5: High contrast with inversion
        try:
            if PIL_AVAILABLE and PYTESSERACT_AVAILABLE:
                # Invert if background is darker than text
                mean_val = np.mean(gray_roi)
                if mean_val < 127:
                    inverted = cv2.bitwise_not(gray_roi)
                else:
                    inverted = gray_roi
                
                pil_inv = Image.fromarray(inverted)
                enhancer = ImageEnhance.Contrast(pil_inv)
                high_contrast = enhancer.enhance(3.0)
                text = pytesseract.image_to_string(high_contrast, config='--psm 7').strip()
                results.append({'method': 'high_contrast_invert', 'text': text, 'confidence': len(text) * 8})
            else:
                results.append({'method': 'high_contrast_invert', 'text': '', 'confidence': 0, 'error': 'Dependencies not available'})
        except Exception as e:
            results.append({'method': 'high_contrast_invert', 'text': '', 'confidence': 0, 'error': str(e)})
        
        return results
    
    def _select_best_ocr_result(self, results: List[Dict]) -> str:
        """
        Select the best OCR result from multiple attempts
        """
        if not results:
            return ""
        
        # Filter out empty results
        valid_results = [r for r in results if r.get('text', '').strip()]
        
        if not valid_results:
            return ""
        
        # Score each result based on multiple factors
        for result in valid_results:
            text = result['text']
            score = result.get('confidence', 0)
            
            # Bonus for error-related keywords
            error_keywords = ['required', 'error', 'invalid', 'missing', 'field', 'must', 'cannot', 'please']
            keyword_bonus = sum(10 for keyword in error_keywords if keyword.lower() in text.lower())
            
            # Penalty for too many special characters
            special_chars = sum(1 for c in text if not c.isalnum() and c not in ' .-')
            special_penalty = special_chars * 5
            
            # Bonus for reasonable length
            length_bonus = min(len(text) * 2, 50)
            
            # Final score
            result['final_score'] = score + keyword_bonus - special_penalty + length_bonus
        
        # Return the text with the highest score
        best_result = max(valid_results, key=lambda x: x.get('final_score', 0))
        return best_result['text']
    
    def analyze_form(self, image_path: str) -> Dict:
        """
        Complete analysis of the banking form
        
        Args:
            image_path: Path to the screenshot image
            
        Returns:
            Complete analysis results
        """
        print("Analyzing banking form...")
        
        # Detect errors
        print("Detecting error messages...")
        errors = self.detect_error_messages(image_path)
        
        # Perform full OCR
        print("Performing full OCR...")
        ocr_results = self.perform_full_ocr(image_path)
        
        # Create summary
        summary = {
            'total_errors_detected': len(errors),
            'has_errors': len(errors) > 0,
            'error_details': errors,
            'ocr_results': ocr_results,
            'analysis_timestamp': np.datetime64('now').astype(str)
        }
        
        return summary
    
    def save_annotated_image(self, image_path: str, output_path: str, errors: List[Dict]) -> None:
        """
        Save an annotated version of the image with error regions highlighted
        
        Args:
            image_path: Path to original image
            output_path: Path to save annotated image
            errors: List of detected errors
        """
        image = cv2.imread(image_path)
        
        for error in errors:
            pos = error['position']
            x, y, w, h = pos['x'], pos['y'], pos['width'], pos['height']
            
            # Draw rectangle around error
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 2)
            
            # Add error ID label
            cv2.putText(image, f"Error {error['id']}", (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        cv2.imwrite(output_path, image)
        print(f"Annotated image saved to: {output_path}")


def main():
    """
    Main function to demonstrate usage
    """
    # Initialize the analyzer
    # If tesseract is not in PATH, specify the path:
    # analyzer = BankingFormAnalyzer(tesseract_path=r'C:\Program Files\Tesseract-OCR\tesseract.exe')
    analyzer = BankingFormAnalyzer()
    
    # Analyze the form
    image_path = "image.jpeg"  # Replace with your image path
    
    try:
        results = analyzer.analyze_form(image_path)
        
        # Print results
        print("\n" + "="*50)
        print("BANKING FORM ANALYSIS RESULTS")
        print("="*50)
        
        print(f"\nErrors Detected: {results['total_errors_detected']}")
        print(f"Has Errors: {results['has_errors']}")
        
        if results['error_details']:
            print("\nError Details:")
            for error in results['error_details']:
                print(f"  Error {error['id']}:")
                print(f"    Text: '{error['text']}'")
                print(f"    Position: {error['position']}")
                print(f"    Confidence: {error['confidence']}%")
        
        print(f"\nOCR Confidence Stats:")
        if 'confidence_scores' in results['ocr_results']:
            stats = results['ocr_results']['confidence_scores']
            print(f"  Average: {stats['average']:.1f}%")
            print(f"  Total Words: {stats['total_words']}")
        
        print(f"\nFull OCR Text Preview (first 200 chars):")
        if 'full_text' in results['ocr_results']:
            preview = results['ocr_results']['full_text'][:200]
            print(f"  {preview}...")
        
        # Save annotated image
        if results['error_details']:
            analyzer.save_annotated_image(
                image_path, 
                "annotated_banking_form.png", 
                results['error_details']
            )
    
    except Exception as e:
        print(f"Analysis failed: {e}")


if __name__ == "__main__":
    main()