"""Test script to verify the palmprint matching API works."""
import requests
import os
import sys

test_img = r'c:\Users\spanditi\Desktop\Projects\Palmprint_Recognition\Palmprint\valid\001\001-4.bmp'
if not os.path.exists(test_img):
    print('Test image not found!')
    sys.exit(1)

print(f'Testing with: {test_img}')
with open(test_img, 'rb') as f:
    resp = requests.post('http://localhost:5055/match',
                         files={'palm_image': ('001-4.bmp', f, 'image/bmp')},
                         data={'top_k': '5', 'ratio': '0.70'})

print(f'Status: {resp.status_code}')
data = resp.json()
if 'error' in data:
    print(f"Error: {data['error']}")
else:
    print(f"Success: {data['success']}")
    print(f"ROI size: {data['original_size']}")
    print(f"Is small ROI: {data['is_small_roi']}")
    print(f"Number of matches: {len(data['matches'])}")
    for m in data['matches']:
        pid = m['person_id']
        tc = m['total_match_count']
        avg = m['avg_score']
        print(f"  Person {pid}: {tc} matches, avg_score={avg}%")
    
    # Check if person 001 is the top match
    if data['matches'] and data['matches'][0]['person_id'] == '001':
        print("\nCORRECT: Person 001 identified as top match!")
    else:
        top = data['matches'][0]['person_id'] if data['matches'] else 'none'
        print(f"\nWRONG: Expected person 001, got person {top}")
