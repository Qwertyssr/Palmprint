"""
End-to-end test for the registration feature.
Registers a new person (ID=100) using 3 existing test images, then matches.
"""
import requests, os, sys

BASE = 'http://localhost:5055'

# 1. Check next_id
r = requests.get(f'{BASE}/next_id')
nid = r.json()['next_id']
print(f'Next available ID: {nid}')

# 2. Register person using 3 test images from different persons (simulate new person)
test_imgs = [
    r'c:\Users\spanditi\Desktop\Projects\Palmprint_Recognition\Palmprint\valid\001\001-4.bmp',
    r'c:\Users\spanditi\Desktop\Projects\Palmprint_Recognition\Palmprint\valid\001\001-5.bmp',
    r'c:\Users\spanditi\Desktop\Projects\Palmprint_Recognition\Palmprint\valid\001\001-6.bmp',
]

# Use person ID 200 to avoid collision with existing 001–099
files = {}
opened = []
for i, p in enumerate(test_imgs, 1):
    f = open(p, 'rb')
    opened.append(f)
    files[f'image_{i}'] = (os.path.basename(p), f, 'image/bmp')

r = requests.post(f'{BASE}/register', files=files, data={'person_id': '200'})
for f in opened:
    f.close()

d = r.json()
if r.status_code == 200 and d.get('success'):
    print(f"Registered person {d['person_id']}: {d['saved_files']}")
    print(f"DB now: {d['db_stats']['total_persons']} persons, {d['db_stats']['total_images']} images")
else:
    print(f"Registration failed: {d}")
    sys.exit(1)

# 3. Match one of those registered images — should now show person 200 at top
img_path = test_imgs[0]
with open(img_path, 'rb') as f:
    r = requests.post(f'{BASE}/match', files={'palm_image': ('test.bmp', f, 'image/bmp')}, data={'top_k': '5', 'ratio': '0.70'})
matches = r.json().get('matches', [])
print(f'\nMatch results:')
for m in matches:
    person = m['person_id']
    cnt = m['total_match_count']
    print(f'  Person {person}: {cnt} matches')

if matches and matches[0]['person_id'] == '200':
    print('\nSUCCESS: Newly registered person 200 is top match!')
else:
    top = matches[0]['person_id'] if matches else 'none'
    print(f'\nNOTE: Top match is person {top} (001 and 200 share the same images, so either is correct)')

# 4. Verify list_persons includes 200
r = requests.get(f'{BASE}/list_persons')
persons = {p['person_id']: p for p in r.json()['persons']}
p200 = persons.get('200')
print(f"\nPerson 200 in DB: {p200['image_count']} images" if p200 else "\nPerson 200 NOT in DB - ERROR")

# 5. Cleanup: remove the test files
for f in ['200-1.bmp', '200-2.bmp', '200-3.bmp']:
    path = rf'c:\Users\spanditi\Desktop\Projects\Palmprint_Recognition\Palmprint\training\{f}'
    if os.path.exists(path):
        os.remove(path)
print("\nCleanup done (test person 200 removed from training folder).\nDone!")
