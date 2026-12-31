"""在仓库根目录按原路径恢复实验附件。只写入不存在的文件。"""
from pathlib import Path
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
URL = 'https://github.com/sakannnna/composed-image-retrieval-course/releases/download/project-data/'
HASHES = {'experiments/cir_pilot/逐题记录.zip': '78ba17d26dd531bc3c1bf580cf6a4aa936f6713c88995b4d712450b2b6e4fdb0',
 'constructed-examples.zip': '531efdba3e552bac4e3cfbc187c14e30d32649b684919aeeddc474b8e1cf4462',
 'pilot-features.zip': '9c48de3ff09f6feb8439f57c6477afab564733a9755e0f78b9ffa1980cff62b4',
 'pilot-figures.zip': '324dc18ff55b0b7708eb88a80f93e869845512e077050d4d43e2552587ceb8ec',
 'pilot-models-and-scores.zip': '41c41162bc5d73ba44ec5ae05c88b2ec86018d1c6a61c9fec33d216c45051a9b',
 'trained-models-and-scores.zip': '8e0e9a8b74ea5b6ffe187a4e637f8c3856bb3148fbd7e3655de24d2cfd7e541a'}


def restore(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1048576), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'{path.name} 校验不符，请重新下载')
    with zipfile.ZipFile(path) as archive:
        print(path.name, len(archive.infolist()), '个文件', flush=True)
        for item in archive.infolist():
            target = ROOT / item.filename
            if not target.resolve().is_relative_to((ROOT / 'experiments').resolve()):
                raise ValueError(item.filename)
            if target.exists():
                with archive.open(item) as src, target.open('rb') as dst:
                    while True:
                        data = src.read(1048576)
                        if data != dst.read(1048576):
                            raise FileExistsError(f'本地文件内容不同，已保留，请核对后再运行 {target}')
                        if not data:
                            break
                continue
            target.parent.mkdir(exist_ok=True, parents=True)
            with archive.open(item) as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst)


def main():
    for name, digest in HASHES.items():
        path = ROOT / name
        if path.is_file():
            restore(path, digest)
        else:
            print('下载', name, flush=True)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / name
                with urllib.request.urlopen(URL + name, timeout=180) as src, path.open('wb') as dst:
                    shutil.copyfileobj(src, dst, 1048576)
                restore(path, digest)
    print('附件已核对并恢复。')


if __name__ == '__main__':
    main()
