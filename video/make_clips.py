"""60 test clips from FastWan 1.3B on Modal.
  modal run video/make_clips.py::prepare     CPU only: download the model
  modal run video/make_clips.py::generate    one H100, stops itself after 12 minutes, hard limit 15"""
import modal

MODEL = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"
app = modal.App("neko-video-test")
vol = modal.Volume.from_name("neko-video-test", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg", "libgl1", "libglib2.0-0", "git")
         .pip_install("uv").run_commands("UV_TORCH_BACKEND=cu126 uv pip install --system fastvideo==0.2.5")
         .env({"FASTVIDEO_ATTENTION_BACKEND": "VIDEO_SPARSE_ATTN", "TOKENIZERS_PARALLELISM": "false"}))

@app.function(image=image, volumes={"/data": vol}, cpu=4, memory=16384, timeout=1200, max_containers=1)
def prepare():
    import time
    from huggingface_hub import snapshot_download
    t = time.time()
    snapshot_download(MODEL, local_dir="/data/model", max_workers=8); vol.commit()
    print(f"downloaded in {time.time() - t:.0f}s")


@app.function(image=image.add_local_file("video/worker.py", "/root/worker.py"), gpu="H100", volumes={"/data": vol}, cpu=8, memory=65536,
              timeout=900, startup_timeout=300, max_containers=1, retries=0)
def generate(run: str = "ab", budget: int = 330):
    import subprocess
    try:
        subprocess.run(["python", "-u", "/root/worker.py", run, str(budget)], check=True, timeout=min(840, budget + 60))
    finally:
        vol.commit()
