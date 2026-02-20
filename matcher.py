"""
Palmprint Matching Engine
Uses SIFT features + BFMatcher for palmprint identification.
Adapted from SIFT_DIP.py for the web application.
"""

import cv2
import numpy as np
import os
import base64


class PalmprintMatcher:
    """
    Loads training palmprint images, extracts SIFT features,
    and matches query images against the database.
    """

    def __init__(self, training_path="./Palmprint/training"):
        self.training_path = training_path
        self.sift = cv2.SIFT_create()
        self.bf = cv2.BFMatcher()
        self.database = []  # list of (person_id, img_name, descriptors, img_path)
        self._load_database()

    def _load_database(self):
        """Load all training images and extract SIFT features."""
        if not os.path.exists(self.training_path):
            raise FileNotFoundError(f"Training path not found: {self.training_path}")

        img_files = sorted([
            f for f in os.listdir(self.training_path)
            if f.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg'))
        ])

        print(f"Loading {len(img_files)} training images...")
        for img_file in img_files:
            img_path = os.path.join(self.training_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            equalized = cv2.equalizeHist(gray)
            kp, des = self.sift.detectAndCompute(equalized, None)

            if des is not None:
                # Extract person ID from filename (e.g., "001-1.bmp" -> "001")
                person_id = img_file.split('-')[0]
                self.database.append({
                    'person_id': person_id,
                    'filename': img_file,
                    'descriptors': des,
                    'path': img_path,
                    'keypoints': len(kp)
                })

        print(f"Loaded {len(self.database)} images with SIFT features.")

    def match(self, query_gray, top_k=10, ratio=0.70):
        """
        Match a query palm image against the database.

        Args:
            query_gray: grayscale query image (already preprocessed ROI)
            top_k: number of top matches to return
            ratio: Lowe's ratio test threshold

        Returns:
            list of dicts with keys: person_id, filename, score, match_count, img_base64
        """
        # Extract features from query
        equalized = cv2.equalizeHist(query_gray)
        kp_query, des_query = self.sift.detectAndCompute(equalized, None)

        if des_query is None or len(des_query) < 2:
            return []

        # Match against each image in the database
        results = []
        for entry in self.database:
            des_train = entry['descriptors']
            if des_train is None or len(des_train) < 2:
                continue

            try:
                matches = self.bf.knnMatch(des_query, des_train, k=2)
                good_matches = 0
                total_matches = len(matches)

                for m_pair in matches:
                    if len(m_pair) == 2:
                        first, second = m_pair
                        if first.distance < ratio * second.distance:
                            good_matches += 1

                # Compute score as percentage of good matches
                if total_matches > 0:
                    score = good_matches / total_matches * 100
                else:
                    score = 0

                results.append({
                    'person_id': entry['person_id'],
                    'filename': entry['filename'],
                    'score': round(score, 2),
                    'match_count': good_matches,
                    'total_checked': total_matches,
                    'path': entry['path']
                })

            except Exception as e:
                print(f"Error matching {entry['filename']}: {e}")
                continue

        # Sort by match_count descending (more good matches = better match)
        results.sort(key=lambda x: x['match_count'], reverse=True)

        # Aggregate by person: sum match counts for all images of same person
        person_scores = {}
        for r in results:
            pid = r['person_id']
            if pid not in person_scores:
                person_scores[pid] = {
                    'person_id': pid,
                    'total_match_count': 0,
                    'total_score': 0.0,
                    'image_count': 0,
                    'best_image': r,
                    'images': []
                }
            person_scores[pid]['total_match_count'] += r['match_count']
            person_scores[pid]['total_score'] += r['score']
            person_scores[pid]['image_count'] += 1
            person_scores[pid]['images'].append(r)

        # Sort persons by total match count
        sorted_persons = sorted(
            person_scores.values(),
            key=lambda x: x['total_match_count'],
            reverse=True
        )

        # Build top-k results with image data
        top_results = []
        for person in sorted_persons[:top_k]:
            # Load the best matching image for display
            best_img_path = person['best_image']['path']
            img = cv2.imread(best_img_path)
            if img is not None:
                _, buffer = cv2.imencode('.png', img)
                img_b64 = base64.b64encode(buffer).decode('utf-8')
            else:
                img_b64 = ""

            # Also load all images for this person
            person_images = []
            for img_info in person['images']:
                pimg = cv2.imread(img_info['path'])
                if pimg is not None:
                    _, pbuf = cv2.imencode('.png', pimg)
                    pimg_b64 = base64.b64encode(pbuf).decode('utf-8')
                else:
                    pimg_b64 = ""
                person_images.append({
                    'filename': img_info['filename'],
                    'match_count': img_info['match_count'],
                    'score': img_info['score'],
                    'img_base64': pimg_b64
                })

            avg_score = person['total_score'] / person['image_count'] if person['image_count'] > 0 else 0

            top_results.append({
                'person_id': person['person_id'],
                'total_match_count': person['total_match_count'],
                'avg_score': round(avg_score, 2),
                'best_image_b64': img_b64,
                'images': person_images
            })

        return top_results

    def add_single_image(self, person_id, img_path):
        """
        Index a newly saved image without reloading the whole database.
        Returns True if features were extracted successfully.
        """
        img = cv2.imread(img_path)
        if img is None:
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        kp, des = self.sift.detectAndCompute(equalized, None)
        if des is None:
            return False
        filename = os.path.basename(img_path)
        self.database.append({
            'person_id': person_id,
            'filename': filename,
            'descriptors': des,
            'path': img_path,
            'keypoints': len(kp)
        })
        return True

    def reload_database(self):
        """Wipe and re-index the full training directory."""
        self.database = []
        self._load_database()

    def get_person_images(self, person_id):
        """Return info about all indexed images for a person."""
        entries = [e for e in self.database if e['person_id'] == person_id]
        results = []
        for e in sorted(entries, key=lambda x: x['filename']):
            img = cv2.imread(e['path'])
            if img is not None:
                _, buf = cv2.imencode('.png', img)
                b64 = base64.b64encode(buf).decode('utf-8')
            else:
                b64 = ""
            results.append({
                'filename': e['filename'],
                'keypoints': e['keypoints'],
                'img_base64': b64
            })
        return results

    def next_person_id(self):
        """Return the next unused zero-padded person ID string (e.g. '100')."""
        existing = set(e['person_id'] for e in self.database)
        # Also scan training folder for any files not yet indexed
        try:
            for f in os.listdir(self.training_path):
                pid = f.split('-')[0]
                if pid.isdigit():
                    existing.add(pid)
        except Exception:
            pass
        for i in range(1, 1000):
            candidate = str(i).zfill(3)
            if candidate not in existing:
                return candidate
        return '999'

    def get_database_stats(self):
        """Return statistics about the loaded database."""
        persons = set(e['person_id'] for e in self.database)
        return {
            'total_images': len(self.database),
            'total_persons': len(persons),
            'persons': sorted(list(persons))
        }
