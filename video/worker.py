"""Runs inside the Modal container. See make_clips.py."""
import json, os, sys, time

CATS = ["an orange tabby cat", "a black cat", "a white cat", "a grey cat", "a calico cat"]
DOGS = ["a golden retriever dog", "a black labrador dog", "a white samoyed dog", "a brown dachshund dog", "a beagle dog"]
ACTS = {"walk": "walking steadily in place from left to right, seen exactly from the side, legs moving in a clear regular walking cycle, the camera tracks alongside so the animal stays in the centre",
        "sit": "sitting on the floor facing right, seen from the side, wagging its tail slowly and turning its head a little, static camera"}


GAIT = {"walk": ["walking slowly to the left in a steady rhythm, strict side profile, all four legs visible", "strolling to the left, strict side profile, legs stepping one after another"],
        "sit": ["sitting still in side profile facing left, tail swishing slowly", "sitting calmly in side profile facing left, turning its head and wagging its tail"]}


def jobs(run):
    """run "ab": 48 clips comparing 2 prompts x 2 frame shapes. run "more:<prompt>:<width>:<count>": the winner."""
    out = []
    def add(tag, p, w, i):
        for kind, looks in (("cat", CATS), ("dog", DOGS)):
            for act in ("walk", "sit"):
                g = GAIT[act][i % 2]
                text = (f"Extreme wide shot from far away. One single small {looks[i % 5][2:].strip()} {g}. The animal is tiny in the centre of the frame, with a lot of "
                        "empty space above, below and on both sides. Seamless plain cyan backdrop and cyan floor, soft even light, locked-off camera, nothing else in the scene."
                        ) if p == "far" else (f"Nature documentary footage of {looks[i % 5]} {g}. It is alone. The camera is far back and level with the animal, so its whole body, from ears to "
                        "paws to tail, fits in the middle third of the picture. Background is one flat cyan colour.")
                out.append((f"{kind}_{act}_{tag}{i:02d}", text, 5000 + i, w))
    if run == "ab":
        for i in range(3):
            for p in ("far", "doc"):
                for w in (832, 576): add(f"{p}{w}_", p, w, i)
    else:
        _, p, w, c = run.split(":")
        for i in range(3, 3 + int(c) // 4): add(f"{p}{w}_", p, int(w), i)
    return out


if __name__ == "__main__":
    t0, run, budget = time.time(), sys.argv[1], int(sys.argv[2])
    ID = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"
    os.makedirs("/tmp/FastVideo", exist_ok=True); MODEL = "/tmp/" + ID
    if not os.path.exists(MODEL):
        os.symlink("/data/model", MODEL)
    from fastvideo import VideoGenerator
    from fastvideo.api.sampling_param import SamplingParam
    sp = SamplingParam.from_pretrained(MODEL)
    print("steps", sp.num_inference_steps, "guidance", sp.guidance_scale, flush=True)
    assert sp.num_inference_steps == 3, "FastWan preset not found"
    gen = VideoGenerator.from_pretrained(MODEL, num_gpus=1, use_fsdp_inference=False, text_encoder_cpu_offload=False,
                                         dit_cpu_offload=False, vae_cpu_offload=False, VSA_sparsity=0.8)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    os.makedirs("/data/clips2", exist_ok=True); log = []
    for name, prompt, seed, width in jobs(run):
        path = f"/data/clips2/{name}.mp4"
        if os.path.exists(path):
            continue
        if time.time() - t0 > budget:
            print("time limit reached, stopping"); break
        p = SamplingParam.from_pretrained(MODEL)
        p.num_frames, p.height, p.width, p.seed, p.fps = 61, 448, width, seed, 16
        t = time.time()
        gen.generate_video(prompt, sampling_param=p, output_path=path, save_video=True)
        log.append((name, round(time.time() - t, 2), os.path.exists(path))); print("CLIP", log[-1], flush=True)
        assert log[-1][2], os.listdir("/data/clips2")
        json.dump(log, open("/data/clips2/log.json", "w"))
    print(f"DONE {len(log)} clips, total {time.time() - t0:.0f}s", flush=True)
    gen.shutdown()
