"""Time an exported model on a GPU through runtimes stemflow doesn't use yet, to choose
one for GPUs that aren't NVIDIA. Prints the seconds per window and how far the output is
from ONNX Runtime's CPU output, on a synthetic chord with noise (fp16 trouble can still
show on real music only). Each runtime has its own packages, so with uv:

  uv run --no-project --python 3.12 --with onnxruntime-directml tools/bench_gpu.py directml MODEL
  uv run --no-project --python 3.12 --with onnxruntime --with onnxruntime-ep-webgpu tools/bench_gpu.py webgpu MODEL
  uv run --no-project --python 3.12 --with onnxruntime --with openvino tools/bench_gpu.py openvino MODEL

MODEL is bsrofo_sw_*.onnx or htdemucs_ft_*.onnx. `--device N` picks the GPU (they're listed
where the runtime can; otherwise watch Task Manager), `--window S` BS-RoFormer's window.
WebGPU ignores the device; `--low-power` moves it to the integrated GPU.

Windows 11, seconds per window (stemflow needs under 1 at the default hop):

                     Iris Xe                       RTX 4060 laptop
              Demucs      BS-RoFormer       Demucs      BS-RoFormer
  openvino    0.81        2.58
  webgpu      1.51        doesn't load      0.32        doesn't load
  directml    wrong       wrong             wrong       wrong
  cuda (stemflow itself)                    0.24        0.50

OpenVINO's default precision on a GPU, fp16, gives NaN for both models, so this asks for
fp32. WebGPU stops at BS-RoFormer's band split: 17 storage buffers, and it allows 16.
DirectML's output is far off for both; without graph optimizations BS-RoFormer is right on
the Iris Xe, but takes 5.3 s.
"""
import argparse
import time

import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("runtime", choices=["cpu", "directml", "webgpu", "openvino"])
ap.add_argument("model")
ap.add_argument("--device", type=int, default=0)
ap.add_argument("--low-power", action="store_true", help="webgpu: the integrated GPU")
ap.add_argument("--window", type=float, default=3.0)
ap.add_argument("--runs", type=int, default=10)
a = ap.parse_args()

RATE = 44100
frames = 1 + round(a.window * RATE) // 512


def options():
    o = ort.SessionOptions()
    o.add_free_dimension_override_by_name("frames", frames)
    return o


def spectrogram(x, bins, n):
    """[1, 4, bins, n]: L re, L im, R re, R im, close enough to the real one for this."""
    size = bins // 2 * 4  # demucs drops the top bin of its 4096-point STFT
    hop = size // 4
    x = np.pad(x, ((0, 0), (size, 2 * size)))
    f = np.stack([x[:, i * hop : i * hop + size] for i in range(n)], 1) * np.hanning(size)
    s = np.fft.rfft(f)[:, :, :bins].transpose(0, 2, 1)
    return np.stack([s[0].real, s[0].imag, s[1].real, s[1].imag])[None].astype(np.float32)


cpu = ort.InferenceSession(a.model, options(), providers=["CPUExecutionProvider"])
shapes = {i.name: i.shape for i in cpu.get_inputs()}
print("inputs", shapes)
n = shapes["mix"][2] if "mix" in shapes else (frames - 1) * 512
t = np.arange(n + 512 * 8) / RATE
rng = np.random.default_rng(0)
x = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (55, 220, 277, 330)) + 0.02 * rng.standard_normal((2, len(t)))
feed = {}
for name, s in shapes.items():
    if name == "mix":
        feed[name] = x[None, :, :n].astype(np.float32)
    else:
        feed[name] = spectrogram(x, s[2], s[3])
        if name == "mag":
            feed[name] /= np.sqrt(4096)  # demucs' STFT is normalized


def timed(run):
    t0 = time.perf_counter()
    first = run()
    print(f"first run {time.perf_counter() - t0:.2f} s")
    run()
    took = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        out = run()
        took.append(time.perf_counter() - t0)
    print(f"{a.runs} runs: median {np.median(took):.3f} s, worst {max(took):.3f} s")
    return first, out


if a.runtime == "openvino":
    import openvino as ov

    core = ov.Core()
    for d in core.available_devices:
        print(d, core.get_property(d, "FULL_DEVICE_NAME"))
    m = core.read_model(a.model)
    m.reshape({k: v.shape for k, v in feed.items()})
    t0 = time.perf_counter()
    c = core.compile_model(m, f"GPU.{a.device}", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"})
    print(f"loaded in {time.perf_counter() - t0:.1f} s, precision {c.get_property('INFERENCE_PRECISION_HINT')}")
    req = c.create_infer_request()
    run = lambda: [np.array(v) for v in req.infer(feed).values()]
else:
    o = options()
    t0 = time.perf_counter()
    if a.runtime == "webgpu":
        import onnxruntime_ep_webgpu as wg

        ort.register_execution_provider_library("webgpu", wg.get_library_path())
        devs = [d for d in ort.get_ep_devices() if d.ep_name == wg.get_ep_name()]
        for i, d in enumerate(devs):
            print(i, d.device.vendor, d.device.type, dict(d.device.metadata))
        o.add_provider_for_devices([devs[a.device]], {"powerPreference": "low-power"} if a.low_power else {})
        s = ort.InferenceSession(a.model, o)
    elif a.runtime == "directml":
        o.enable_mem_pattern = False
        s = ort.InferenceSession(a.model, o, providers=[("DmlExecutionProvider", {"device_id": a.device})])
    else:
        s = cpu
    print(f"loaded in {time.perf_counter() - t0:.1f} s, providers {s.get_providers()}")
    run = lambda: s.run(None, feed)

_, out = timed(run)
if a.runtime != "cpu":
    for r, y in zip(cpu.run(None, feed), out):
        err = np.square(r - y, dtype=np.float64).sum()
        print(f"output {r.shape}: {10 * np.log10(np.square(r, dtype=np.float64).sum() / max(err, 1e-30)):.1f} dB from the CPU's")
