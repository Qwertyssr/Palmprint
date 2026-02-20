"""Broader accuracy test - test multiple persons."""
import requests
import os
import glob

base_path = r'c:\Users\spanditi\Desktop\Projects\Palmprint_Recognition\Palmprint\valid'
correct = 0
total = 0

# Test first 10 persons
for person_dir in sorted(os.listdir(base_path))[:10]:
    person_path = os.path.join(base_path, person_dir)
    if not os.path.isdir(person_path):
        continue
    
    for img_file in sorted(os.listdir(person_path)):
        img_path = os.path.join(person_path, img_file)
        total += 1
        
        with open(img_path, 'rb') as f:
            resp = requests.post('http://localhost:5055/match',
                                 files={'palm_image': (img_file, f, 'image/bmp')},
                                 data={'top_k': '3', 'ratio': '0.70'})
        
        data = resp.json()
        if data.get('matches'):
            predicted = data['matches'][0]['person_id']
            is_correct = predicted == person_dir
            if is_correct:
                correct += 1
            status = "OK" if is_correct else f"WRONG (predicted {predicted})"
        else:
            status = "NO MATCHES"
        
        print(f"  {img_file}: {status}")

print(f"\nAccuracy: {correct}/{total} = {correct/total*100:.1f}%")
