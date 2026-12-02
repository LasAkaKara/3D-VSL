"""Download the three pose models into web/data/checkpoints and verify their SHA-256.

YOLOX-M and RTMW-X come from OpenMMLab (Apache-2.0); RTMW3D-X from its Hugging Face mirror. About 700 MB.
Usage: python web/download_models.py
"""
import hashlib
import io
from pathlib import Path
import sys
import urllib.request
import zipfile

TARGET = Path(__file__).resolve().parent / 'data/checkpoints'
MODELS = {  # file name: (URL, SHA-256 of the .onnx file)
    'yolox_m_8xb8-300e_humanart-c2c7a14a.onnx': (
        'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip',
        '3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23'),
    'rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx': (
        'https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip',
        'bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054'),
    'rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx': (
        'https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx',
        '4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd'),
}


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in MODELS.items():
        path = TARGET / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            print(f'ok      {name}')
            continue
        print(f'fetch   {name} …', flush=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if url.endswith('.zip'):  # OpenMMLab SDK zips hold the model as <folder>/end2end.onnx
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                data = archive.read(next(n for n in archive.namelist() if n.endswith('.onnx')))
        if hashlib.sha256(data).hexdigest() != expected:
            sys.exit(f'SHA-256 mismatch for {name}; the download differs from the tested model.')
        temporary = path.with_suffix('.partial')
        temporary.write_bytes(data)
        temporary.replace(path)
        print(f'saved   {name}')
    print(f'All models in {TARGET}')


if __name__ == '__main__':
    main()
