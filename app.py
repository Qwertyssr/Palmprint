"""
Palmprint Recognition Web Application
Flask-based UI for uploading palm images, extracting ROI, and matching against a database.
"""

import os
import cv2
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify
from roi_extractor import extract_palm_roi, preprocess_for_matching
from matcher import PalmprintMatcher

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_PATH = os.path.join(BASE_DIR, "Palmprint", "training")

# Initialize matcher (loads database on startup)
print("Initializing Palmprint Matcher...")
matcher = PalmprintMatcher(training_path=TRAINING_PATH)
print("Matcher ready!")


@app.route('/')
def index():
    """Render the main UI page."""
    stats = matcher.get_database_stats()
    return render_template('index.html', stats=stats)


@app.route('/match', methods=['POST'])
def match_palm():
    """Handle palm image upload, extract ROI, and return matches."""
    if 'palm_image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['palm_image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({'error': 'Could not read image file'}), 400

        h, w = image.shape[:2]
        is_small_roi = (h <= 200 and w <= 200)

        if is_small_roi:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            roi_gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
            roi_color = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
            annotated = image.copy()
        else:
            roi_gray, roi_color, annotated = extract_palm_roi(image, target_size=(128, 128))

        _, roi_buf = cv2.imencode('.png', roi_color)
        roi_b64 = base64.b64encode(roi_buf).decode('utf-8')

        ann_h, ann_w = annotated.shape[:2]
        if ann_w > 500:
            scale = 500 / ann_w
            annotated = cv2.resize(annotated, (500, int(ann_h * scale)))
        _, ann_buf = cv2.imencode('.png', annotated)
        ann_b64 = base64.b64encode(ann_buf).decode('utf-8')

        top_k = int(request.form.get('top_k', 5))
        ratio = float(request.form.get('ratio', 0.70))
        results = matcher.match(roi_gray, top_k=top_k, ratio=ratio)

        return jsonify({
            'success': True,
            'roi_image': roi_b64,
            'annotated_image': ann_b64,
            'is_small_roi': is_small_roi,
            'original_size': {'width': w, 'height': h},
            'matches': results
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ---------------------------------------------------------------------------
# Registration endpoints
# ---------------------------------------------------------------------------

@app.route('/preview_roi', methods=['POST'])
def preview_roi():
    """
    Preview the extracted ROI for an uploaded image (no save).
    Used by the register UI to show what will be stored.
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    file = request.files['image']
    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({'error': 'Cannot decode image'}), 400

        h, w = image.shape[:2]
        is_small = h <= 200 and w <= 200
        if is_small:
            roi_color = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
            annotated = image.copy()
        else:
            _, roi_color, annotated = extract_palm_roi(image, target_size=(128, 128))

        _, roi_buf = cv2.imencode('.png', roi_color)
        roi_b64 = base64.b64encode(roi_buf).decode('utf-8')

        ann_h, ann_w = annotated.shape[:2]
        if ann_w > 400:
            scale = 400 / ann_w
            annotated = cv2.resize(annotated, (400, int(ann_h * scale)))
        _, ann_buf = cv2.imencode('.png', annotated)
        ann_b64 = base64.b64encode(ann_buf).decode('utf-8')

        return jsonify({'roi': roi_b64, 'annotated': ann_b64})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/register', methods=['POST'])
def register_person():
    """
    Register a new person into the database.
    Accepts:
      - person_id  : form field (e.g. "100"), auto-assigned if blank
      - image_1..3 : up to 3 file uploads (full palm photos)
    Saves ROI crops as BMP into Palmprint/training/ and re-indexes them.
    """
    person_id = request.form.get('person_id', '').strip()

    # Auto-assign next available ID if not provided
    if not person_id:
        person_id = matcher.next_person_id()
    else:
        # Normalise: zero-pad to 3 digits
        if person_id.isdigit():
            person_id = person_id.zfill(3)
        else:
            return jsonify({'error': 'Person ID must be numeric (e.g. 1, 100)'}), 400

    # Count how many images this person already has in training
    existing_imgs = [
        f for f in os.listdir(TRAINING_PATH)
        if f.startswith(person_id + '-') and f.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg'))
    ]
    slots_used = len(existing_imgs)
    if slots_used >= 3:
        return jsonify({
            'error': f'Person {person_id} already has 3 images in the database. '
                     f'Remove existing images first or use a different ID.'
        }), 400

    saved = []
    errors = []
    for i in range(1, 4):
        key = f'image_{i}'
        if key not in request.files:
            continue
        file = request.files[key]
        if file.filename == '':
            continue

        slot_number = slots_used + len(saved) + 1
        if slot_number > 3:
            errors.append(f'Slot {i}: person already has enough images (max 3).')
            continue

        try:
            file_bytes = np.frombuffer(file.read(), np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if image is None:
                errors.append(f'Slot {i}: could not decode image.')
                continue

            h, w = image.shape[:2]
            is_small = h <= 200 and w <= 200
            if is_small:
                roi_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                roi_gray = cv2.resize(roi_gray, (128, 128), interpolation=cv2.INTER_AREA)
            else:
                roi_gray, _, _ = extract_palm_roi(image, target_size=(128, 128))

            # Save as BMP in training folder
            out_filename = f'{person_id}-{slot_number}.bmp'
            out_path = os.path.join(TRAINING_PATH, out_filename)
            cv2.imwrite(out_path, roi_gray)

            # Index immediately (no full reload needed)
            ok = matcher.add_single_image(person_id, out_path)
            if ok:
                saved.append(out_filename)
            else:
                errors.append(f'Slot {i}: saved file but could not extract SIFT features.')

        except Exception as e:
            import traceback
            traceback.print_exc()
            errors.append(f'Slot {i}: {str(e)}')

    if not saved:
        return jsonify({'error': 'No images were saved. ' + ' | '.join(errors)}), 400

    stats = matcher.get_database_stats()
    return jsonify({
        'success': True,
        'person_id': person_id,
        'saved_files': saved,
        'errors': errors,
        'db_stats': stats
    })


@app.route('/list_persons')
def list_persons():
    """Return all persons with image counts and thumbnail base64 images."""
    stats = matcher.get_database_stats()
    persons_detail = []
    seen = set()
    for entry in sorted(matcher.database, key=lambda x: x['person_id']):
        pid = entry['person_id']
        if pid in seen:
            continue
        seen.add(pid)
        images = matcher.get_person_images(pid)
        persons_detail.append({'person_id': pid, 'image_count': len(images), 'images': images})
    return jsonify({'persons': persons_detail, 'stats': stats})


@app.route('/next_id')
def next_id():
    """Return the next auto-assignable person ID."""
    return jsonify({'next_id': matcher.next_person_id()})


@app.route('/stats')
def stats():
    """Return database statistics."""
    return jsonify(matcher.get_database_stats())


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5055)

