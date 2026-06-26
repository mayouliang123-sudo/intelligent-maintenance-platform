"""下载 NASA C-MAPSS FD002 数据文件"""
import urllib.request
import os
import time

dst_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cmapss")
os.makedirs(dst_dir, exist_ok=True)

files = ['train_FD002.txt', 'test_FD002.txt', 'RUL_FD002.txt']
mirrors = [
    'https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData',
    'https://raw.githubusercontent.com/LahiruJayasinghe/RUL-Net/master/CMAPSSData',
]
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

for fname in files:
    dst = os.path.join(dst_dir, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        print('[skip] {} already exists ({} KB)'.format(fname, os.path.getsize(dst) // 1024))
        continue

    success = False
    for mirror in mirrors:
        url = mirror + '/' + fname
        mirror_name = mirror.split('/')[3]
        try:
            print('[try] {} from {} ...'.format(fname, mirror_name))
            req = urllib.request.Request(url, headers=headers)
            data = urllib.request.urlopen(req, timeout=30).read()
            if len(data) > 1024:
                with open(dst, 'wb') as f:
                    f.write(data)
                print('[OK] {} ({} KB) from {}'.format(fname, len(data) // 1024, mirror_name))
                success = True
                break
        except Exception as e:
            print('[warn] {}: {}'.format(mirror_name, type(e).__name__))
        time.sleep(1)

    if not success:
        print('[FAIL] {} - all mirrors failed'.format(fname))

print('\nDone. Check data/cmapss/ for FD002 files.')
print('''
========================================
If download failed (GFW blocks GitHub):

Manual download steps:
1. Enable VPN/proxy
2. Download these 3 files:
   https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/train_FD002.txt
   https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/test_FD002.txt
   https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/RUL_FD002.txt
3. Place them in: data/cmapss/
4. Run: python models/train_cmapss.py --dataset FD002
========================================
''')
