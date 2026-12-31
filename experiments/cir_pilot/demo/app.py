"""Local, full-gallery composed image retrieval. Start with the project's .venv."""
import argparse
import base64
import binascii
import errno
import io
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unicodedata
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from urllib.request import urlopen

from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data/circo"
sys.path.insert(0, str(ROOT / "scripts"))
MAX_UPLOAD = 12 * 1024 * 1024
MAX_BODY = (MAX_UPLOAD * 4 // 3) + 8192


class BadQuery(ValueError):
    pass


def read_json(path):
    return json.loads(path.read_bytes())


class Gallery:
    def __init__(self):
        metadata = read_json(DATA / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")
        self.ids = [im["id"] for im in metadata["images"]]
        self.names = {im["id"]: im["file_name"] for im in metadata["images"]}
        self.index = {image_id: i for i, image_id in enumerate(self.ids)}
        self.archive = zipfile.ZipFile(DATA / "unlabeled2017.zip")

    def photo(self, image_id):
        return self.archive.read("unlabeled2017/" + self.names[image_id])


class Ranking:
    def __init__(self, gallery):
        import importlib.util
        import numpy as np
        import torch
        from torch.nn import functional as F
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer
        from run_pilot import extract_functions

        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError("本机检索需要可用的 NVIDIA 显卡。")
        config = read_json(ROOT / "results/circo/run.json")
        cache = ROOT / "cache" / ("circo_" + config["cache_key"])
        self.raw = np.load(cache / "features.npy", mmap_mode="r")
        if (read_json(cache / "progress.json")["completed"] != len(gallery.ids)
                or self.raw.shape != (len(gallery.ids), 768)):
            raise RuntimeError("图库索引尚未完整建立。")
        self.gallery = gallery
        self.vectors = F.normalize(torch.from_numpy(np.array(self.raw)), dim=-1).cuda()
        clip_path = ROOT / "weights/clip-vit-large-patch14"
        self.clip = CLIPModel.from_pretrained(clip_path, local_files_only=True, torch_dtype=torch.float16).eval().cuda()
        self.processor = CLIPImageProcessor.from_pretrained(clip_path, local_files_only=True)
        self.tokenizer = CLIPTokenizer.from_pretrained(clip_path, local_files_only=True)
        upstream = ROOT / "vendor/lincir"
        spec = importlib.util.spec_from_file_location("lincir_phi", upstream / "models.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.phi = module.Phi(768, 3072, 768, dropout=0.0).eval()
        weights = torch.load(ROOT / "weights/lincir/lincir_large.pt", map_location="cpu", weights_only=True)
        self.phi.load_state_dict(weights["Phi"])
        self.phi.cuda().half()
        self.encode = extract_functions(upstream / "encode_with_pseudo_tokens.py",
            ["_make_causal_mask", "encode_with_pseudo_tokens_HF"])["encode_with_pseudo_tokens_HF"]

    def candidates(self, instruction, reference_id, image):
        import numpy as np
        import torch
        from torch.nn import functional as F

        tokens = self.tokenizer(["a photo of $ that " + instruction], return_tensors="pt").input_ids
        if tokens.shape[1] > 77:
            raise BadQuery("这条指令超出了模型的 77 个词元，请缩短后再试。")
        with torch.inference_mode():
            if reference_id is None:
                pixels = self.processor(images=image, return_tensors="pt").pixel_values.cuda().half()
                ref = self.clip.get_image_features(pixel_values=pixels)
            else:
                ref = torch.from_numpy(self.raw[[self.gallery.index[reference_id]]]).cuda().half()
            tokens = F.pad(tokens, (0, 77 - tokens.shape[1]), value=self.tokenizer.pad_token_id).cuda()
            query = F.normalize(self.encode(self.clip, tokens, self.phi(ref)).float(), dim=-1)
            scores = (query @ self.vectors.T)[0].cpu().numpy()
        if not np.isfinite(scores).all():
            raise RuntimeError("初检得分无效，请重试。")
        return [self.gallery.ids[i] for i in np.argsort(-scores, kind="stable")[:10]]


def upload_image(value):
    if not isinstance(value, str) or len(value) > MAX_UPLOAD * 4 // 3:
        raise BadQuery("请选择小于 12 MB 的 JPG、PNG 或 WebP 图片。")
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as source:
            if source.width * source.height > 25_000_000:
                raise BadQuery("图片超过 2500 万像素，请先缩小。")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise BadQuery("图片无法读取，请选择有效的 JPG、PNG 或 WebP。") from exc


def verify(instruction, reference_path, candidate_ids, gallery, directory):
    for image_id in candidate_ids:
        (directory / f"{image_id}.jpg").write_bytes(gallery.photo(image_id))
    job = {"instruction": instruction, "reference": reference_path.name, "candidates": candidate_ids}
    (directory / "input.json").write_text(json.dumps(job), encoding="utf-8")
    runtime = ROOT / ".vlm-venv/Scripts/python.exe"
    result = subprocess.run([str(runtime), str(HERE / "verify.py"), str(directory)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=180,
        env={**os.environ, "PYTHONUTF8": "1"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        print(result.stderr[-4000:], file=sys.stderr, flush=True)
        raise RuntimeError("前十张已检索到，但双图复核未完成。请查看启动窗口后重试。")
    return read_json(directory / "order.json")


class Demo(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.gallery = Gallery()
        self.ranking = None
        self.lock = threading.Lock()

    def search(self, form):
        instruction = form.get("instruction")
        if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 500:
            raise BadQuery("请输入一条简短的英文修改要求。")
        instruction = unicodedata.normalize("NFKC", instruction.strip()).translate(
            str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
        if "$" in instruction or not instruction.isascii() or not any(c.isalpha() for c in instruction):
            raise BadQuery("请使用英文描述修改要求，使用普通英文标点。")
        image_id = form.get("reference_id")
        upload = form.get("upload")
        if (image_id is None) == (upload is None):
            raise BadQuery("请选择一张图库参考图或上传一张图片。")
        image = None
        if upload is not None:
            image = upload_image(upload)
        elif type(image_id) is not int or image_id not in self.gallery.index:
            raise BadQuery("图库中找不到这张参考图。")
        start = time.perf_counter()
        if self.ranking is None:
            self.ranking = Ranking(self.gallery)
        candidates = self.ranking.candidates(instruction, image_id, image)
        with tempfile.TemporaryDirectory(prefix="cir_live_") as name:
            directory = Path(name)
            if image is not None:
                # PNG avoids a second lossy compression before the visual check.
                reference = directory / "reference.png"
                image.save(reference)
                image.close()
            else:
                reference = directory / "reference.jpg"
                reference.write_bytes(self.gallery.photo(image_id))
            order = verify(instruction, reference, candidates, self.gallery, directory)
        if sorted(candidates) != sorted(order) or len(set(order)) != 10:
            raise RuntimeError("复核结果与原候选不一致，请重试。")
        return {"original": candidates, "verified": order, "gallery_size": len(self.gallery.ids),
                "seconds": round(time.perf_counter() - start, 1)}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, max-age=86400" if mime == "image/jpeg" else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            return self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/info":
            return self.reply(200, {"app": "cir-live", "count": len(self.server.gallery.ids)})
        if path == "/api/random":
            return self.reply(200, {"id": secrets.choice(self.server.gallery.ids)})
        if path.startswith("/image/"):
            image_id = path.removeprefix("/image/")
            if image_id.isascii() and image_id.isdigit() and len(image_id) <= 8:
                image_id = int(image_id)
                if image_id in self.server.gallery.index:
                    return self.reply(200, self.server.gallery.photo(image_id), "image/jpeg")
        return self.reply(404, {"error": "找不到该资源。"})

    def do_POST(self):
        if self.path != "/api/search":
            return self.reply(404, {"error": "找不到该资源。"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "需要 JSON 请求。"})
        if not self.server.lock.acquire(blocking=False):
            return self.reply(409, {"error": "显卡正在处理上一条检索，请稍后重试。"})
        try:
            declared = self.headers.get("Content-Length", "")
            if not declared.isdecimal() or len(declared) > 12:
                return self.reply(400, {"error": "请求长度无效。"})
            length = int(declared)
            if not 0 < length <= MAX_BODY:
                return self.reply(413, {"error": "图片过大或请求为空。"})
            form = json.loads(self.rfile.read(length))
            if not isinstance(form, dict):
                raise BadQuery("检索内容无效。")
            result = self.server.search(form)
            self.reply(200, result)
        except (BadQuery, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self.reply(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            traceback.print_exc()
            self.reply(500, {"error": str(exc) if isinstance(exc, RuntimeError) else "检索未完成，详情请查看启动日志。"})
        finally:
            self.server.lock.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    try:
        server = Demo(args.port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE and getattr(exc, "winerror", None) != 10048:
            raise
        with urlopen(url + "api/info", timeout=4) as response:
            if json.load(response).get("app") != "cir-live":
                raise
        if args.open:
            webbrowser.open(url)
        sys.exit(0)
    print(f"组合图像检索已启动 {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.gallery.archive.close()
        server.server_close()
