"""Export BS-Roformer SW (6-stem, one head: bass by default) to ONNX, with the STFT/iSTFT
moved out (Rust does them), the same split as export_scnet.py.

The graph takes the complex-as-channels spectrogram of the chunk,
[1, 4 (L re, L im, R re, R im), 1025, T], and returns the masked
spectrogram of that stem in the same layout (DC bin zeroed, as the model's zero_dc does).
The STFT is torch.stft: n_fft 2048, hop 512, periodic Hann window, *not*
normalized, center=True, reflect padding; T = 1 + samples / 512.

T is a dynamic axis: the transformers use rotary position embeddings, so the
graph runs on any chunk length (trained at 588800 samples = 13.35 s).

Needs the MSST source checkout (tools/third_party/msst) for the model class and
models/ext/bsrofo/{config.yaml,model.ckpt} (enerjazzer/BS-ROFO-SW-Fixed).
Usage: .venv/bin/python -I export_bsrofo.py ../models/ext/bsrofo ../models [stem] [--finetune PT]...
stem is one of the checkpoint's instruments (bass, drums, other, vocals, guitar,
piano); it writes bsrofo_sw_<stem>.onnx and reference vectors to ref_bsrofo
(bass) or ref_bsrofo_<stem>.

Several stems, comma-separated (e.g. bass,vocals), share one pass through the
trunk: the graph then returns [1, 4 * stems, 1025, T], each stem's 4 channels in
the order given, and is named bsrofo_sw_<stem>+<stem>.onnx.

--finetune PT adds a fine-tune's stems (out/scripts/pianolr_train*.py checkpoints: one trained head
grown from one of SW's, with SW's last layers retrained): for the guitar one, lead_guitar (the
lead) and rhythm_guitar (the whole guitar minus the lead); for the piano one, lead_piano and
comp_piano (the chords). The trained head is the lead, or the comp when the checkpoint says
comp_primary; the other stem is the whole instrument minus it. The whole is the fine-tune's own
whole head when it has one ("whole"), else SW's stock head on SW's own last layers. They mix
freely with SW's own (e.g. bass,lead_guitar): the trunk branches after SW's shared layers, so a
fine-tune's stems cost its retrained layers, not a second model. Give --finetune once per
fine-tune (one for the guitar, one for the piano) to have both in one graph, each its own branch.
""" 
import copy
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / "third_party" / "msst"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from einops import pack, rearrange, unpack  # noqa: E402
from models.bs_roformer.bs_roformer import BSRoformer  # noqa: E402

N_FFT, HOP = 2048, 512


class Loader(yaml.SafeLoader):
    pass


Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))


# A fine-tune of SW (stemflow out/scripts/pianolr_train*.py) adds two stems: the lead and the rest
# of one of SW's instruments, named here lead_<instrument> and rhythm_<instrument> (guitar) or
# comp_<instrument> (piano). Its checkpoint holds the trained head ("piano_lead", whatever the
# instrument; "piano_comp" when comp_primary), the whole-instrument head when "whole" ("piano_comp",
# or "piano_whole" when comp_primary), and SW's last `unfreeze` transformer layers + final norm as
# it retrained them ("tail"). With "comp_primary" the trained head is the rest (the comp) and the
# lead is the whole minus it; otherwise the trained head is the lead and the rest is the whole minus
# it. Without a whole head the whole is SW's stock head of that instrument, on SW's own last layers
# (a second branch of the trunk: on the phone that costs ~30% more per run).
REST = {"guitar": "rhythm", "piano": "comp"}


def finetune_stems(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    inst = sd.get("stem", "piano")
    return {f"lead_{inst}": "lead", f"{REST.get(inst, 'rest')}_{inst}": "rest"}, sd


def finetunes(m, inst, ckpts):
    """The fine-tunes in `ckpts` on top of SW `m`: their parts (`finetune_spec`), and what each
    stem they add is, {name: ("ft", which one, "lead" or "rest")}."""
    fts, names = [], {}
    for path in ckpts:
        new, sd = finetune_stems(path)
        if clash := names.keys() & new.keys():
            raise SystemExit(f"two fine-tunes for {sorted(clash)}: give one per instrument")
        names |= {s: ("ft", len(fts), part) for s, part in new.items()}
        fts.append(finetune_spec(m, inst, sd))
    return fts, names


def outputs(stems, inst, names):
    """What each of `stems` is: ("sw", head index) for SW's own, else its entry in `names`."""
    outs = []
    for s in stems:
        if s in names:
            outs.append(names[s])
        elif s in inst:
            outs.append(("sw", inst.index(s)))
        else:
            raise SystemExit(f"no stem {s!r}: SW has {inst}" + (f", the fine-tunes {list(names)}" if names else ""))
    return outs


def load(src_dir, stems, ckpts=()):
    """The checkpoint's BSRoformer and what to take from it. `ckpts`: fine-tunes' .pt files.
    Returns (m, spec), spec a dict: outs (`outputs`, one per stem), fts (`finetunes`)."""
    cfg = yaml.load((src_dir / "config.yaml").read_text(), Loader=Loader)
    mcfg = dict(cfg["model"], flash_attn=False)
    assert (mcfg["stft_n_fft"], mcfg["stft_hop_length"], mcfg.get("stft_normalized")) == (N_FFT, HOP, False)
    m = BSRoformer(**mcfg).eval()
    m.requires_grad_(False)  # no autograd state while tracing: the export took >12 GB of RAM without this
    state = torch.load(src_dir / "model.ckpt", map_location="cpu", weights_only=False)
    m.load_state_dict(state.get("state_dict", state))
    assert not m.skip_connection and m.zero_dc
    inst = cfg["training"]["instruments"]
    fts, names = finetunes(m, inst, ckpts)
    return m, dict(outs=outputs(stems, inst, names), fts=fts)


def finetune_spec(m, inst, sd):
    """A fine-tune checkpoint's parts on top of SW `m`: k (layers retrained), tail (those layers
    + final norm, or None), trained (its head), primary ("lead" or "rest": what that head is),
    whole (its own whole head, or None for SW's stock one, index `stock`, on SW's last layers)."""
    k = sd.get("unfreeze", 0)
    tail = copy.deepcopy(torch.nn.ModuleList([*m.layers[len(m.layers) - k:], m.final_norm])) if k else None
    if tail is not None:
        tail.load_state_dict(sd["tail"])
    idx = inst.index(sd.get("stem", "piano"))
    stock = m.mask_estimators[idx]
    trained = copy.deepcopy(stock)
    # comp_primary checkpoints (pianolr_train_comp.py --comp-primary) train the comp head slot,
    # "piano_comp", and keep a whole head of their own in "piano_whole"; their "piano_lead" is an
    # untrained leftover of the run they started from.
    cp = bool(sd.get("comp_primary"))
    trained.load_state_dict(sd["piano_comp" if cp else "piano_lead"])
    whole = None
    if sd.get("whole"):
        whole = copy.deepcopy(stock)
        whole.load_state_dict(sd["piano_whole" if cp else "piano_comp"])
        whole.requires_grad_(False)
    return dict(k=k, tail=tail, trained=trained.requires_grad_(False), whole=whole, stock=idx,
                primary="rest" if sd.get("comp_primary") else "lead")


def _layers(x, blocks):
    for block in blocks:
        if len(block) == 3:
            lin, time_t, freq_t = block
            x, ps = pack([x], "b * d")
            x = lin(x)
            (x,) = unpack(x, ps, "b * d")
        else:
            time_t, freq_t = block
        x = rearrange(x, "b t f d -> b f t d")
        x, ps = pack([x], "* t d")
        x = time_t(x)
        (x,) = unpack(x, ps, "* t d")
        x = rearrange(x, "b f t d -> b t f d")
        x, ps = pack([x], "* f d")
        x = freq_t(x)
        (x,) = unpack(x, ps, "* f d")
    return x


class Branch(torch.nn.Module):
    """One fine-tune's parts of the graph (`finetune_spec`)."""

    def __init__(self, ft, m):
        super().__init__()
        self.k, self.tail, self.trained, self.whole = ft["k"], ft["tail"], ft["trained"], ft["whole"]
        self.primary = ft["primary"]
        # without a whole head of its own: SW's stock one, which reads SW's own last layers
        self.stock = m.mask_estimators[ft["stock"]] if ft["whole"] is None else None


class Core(torch.nn.Module):
    """BSRoformer.forward between the STFT and the iSTFT, only the heads asked for.

    With fine-tunes that retrained SW's last layers, the trunk branches: the shared layers run
    once, SW's own last layers feed SW's heads, each fine-tune's retrained ones its heads (so bass
    and lead_guitar in one graph cost 4 more layers, not a second model)."""

    def __init__(self, m, spec):
        super().__init__()
        self.m, self.outs = m, spec["outs"]
        self.sw_heads = torch.nn.ModuleList(m.mask_estimators[o[1]] for o in self.outs if o[0] == "sw")
        used = sorted({o[1] for o in self.outs if o[0] == "ft"})
        self.fts = torch.nn.ModuleDict({str(j): Branch(spec["fts"][j], m) for j in used})
        self.need_sw = len(self.sw_heads) > 0 or any(b.stock is not None or b.tail is None for b in self.fts.values())

    def forward(self, spec_in):
        m = self.m
        _, _, F, T = spec_in.shape
        # [1, (s c), F, T] -> model layout [1, (F s), T, c]
        z = spec_in.reshape(1, 2, 2, F, T).permute(0, 3, 1, 4, 2).reshape(1, F * 2, T, 2)
        x = rearrange(z, "b f t c -> b t (f c)")
        x = m.band_split(x)
        # SW's layers as far as each branch shares them: {layers run: features}
        n = len(m.layers)
        at, done = {}, 0
        for stop in sorted({n - b.k for b in self.fts.values() if b.tail is not None} | ({n} if self.need_sw else set())):
            x = _layers(x, m.layers[done:stop])
            at[stop], done = x, stop
        xs = m.final_norm(at[n]) if self.need_sw else None
        dc = torch.ones(1, 1, F, 1)
        dc[:, :, 0] = 0

        def masked(head, feats):
            mask = rearrange(head(feats), "b t (f c) -> b f t c", c=2)  # [1, F*2, T, 2]
            re = z[..., 0] * mask[..., 0] - z[..., 1] * mask[..., 1]
            im = z[..., 0] * mask[..., 1] + z[..., 1] * mask[..., 0]
            return torch.stack([re, im], -1).reshape(1, F, 2, T, 2).permute(0, 2, 4, 1, 3).reshape(1, 4, F, T) * dc

        parts = {}
        for j, b in self.fts.items():
            xf = b.tail[-1](_layers(at[n - b.k], list(b.tail[:-1]))) if b.tail is not None else xs
            trained = masked(b.trained, xf)
            whole = masked(b.whole, xf) if b.whole is not None else masked(b.stock, xs)
            parts[int(j), b.primary] = trained
            parts[int(j), "rest" if b.primary == "lead" else "lead"] = whole - trained
        sw = iter(self.sw_heads)
        out = [masked(next(sw), xs) if o[0] == "sw" else parts[o[1], o[2]] for o in self.outs]
        return out[0] if len(out) == 1 else torch.cat(out, 1)


def stft(mix):
    w = torch.hann_window(N_FFT)
    z = torch.stft(mix.reshape(2, -1), N_FFT, HOP, N_FFT, window=w, center=True, return_complex=True)
    return torch.view_as_real(z).permute(0, 3, 1, 2).reshape(1, 4, z.shape[1], z.shape[2])


def istft(spec, n):
    """[1, 4 * stems, F, T] -> [stems, 2, n]"""
    if spec.shape[1] > 4:
        return torch.stack([istft(spec[:, i:i + 4], n) for i in range(0, spec.shape[1], 4)])
    s = spec.reshape(2, 2, spec.shape[2], spec.shape[3]).permute(0, 2, 3, 1).contiguous()
    w = torch.hann_window(N_FFT)
    return torch.istft(torch.view_as_complex(s), N_FFT, HOP, N_FFT, window=w, center=True, length=n)


def test_mix(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 44100
    notes = 55 * 2 ** (np.array([0, 3, 5, 7, 10, 7, 5, 3]) / 12)
    f0 = notes[(t * 2).astype(int) % len(notes)]
    bass = 0.4 * np.sin(2 * np.pi * np.cumsum(f0) / 44100)
    chords = sum(0.08 * np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0))
    hats = 0.05 * rng.standard_normal(n) * (np.sin(2 * np.pi * 4 * t) > 0.9)
    return torch.from_numpy(np.stack([bass + chords + hats, 0.8 * bass + chords - hats]).astype(np.float32))[None]


def take_finetunes(a):
    """Takes every --finetune PATH out of the arguments `a`: the paths."""
    ckpts = []
    while "--finetune" in a:
        i = a.index("--finetune")
        ckpts.append(Path(a[i + 1]))
        del a[i:i + 2]
    return ckpts


def args():
    """(src dir, out dir, stems, fine-tunes' .pt files, the rest) from argv."""
    a = sys.argv[1:]
    ckpts = take_finetunes(a)
    src_dir = Path(a[0] if a else "../models/ext/bsrofo")
    out_dir = Path(a[1] if len(a) > 1 else "../models")
    stems = (a[2] if len(a) > 2 else "bass").split(",")
    return src_dir, out_dir, stems, ckpts, a[3:]


def main():
    src_dir, out_dir, STEMS, FTS, _ = args()
    STEM = "+".join(STEMS)
    m, spec = load(src_dir, STEMS, FTS)
    core = Core(m, spec).eval()
    sw = [(k, o[1]) for k, o in enumerate(spec["outs"]) if o[0] == "sw"]
    EXPORT_N = 4 * 44100  # trace length; T stays dynamic
    with torch.no_grad():
        # The 13.35 s check takes ~20 GB of RAM on CPU; STEMFLOW_LONG_CHECK=0 skips it.
        for n in (EXPORT_N, 588800) if os.environ.get("STEMFLOW_LONG_CHECK", "1") != "0" else (EXPORT_N,):
            if not sw:
                break
            mix = test_mix(n)
            full = m(mix)[0, [h for _, h in sw]]
            y = istft(core(stft(mix)), n)
            y = y[None] if len(STEMS) == 1 else y
            y = y[[k for k, _ in sw]]
            print(f"n={n}: torch split vs stock forward (SW's stems), max abs err {float((y - full).abs().max()):.2e}")
        z = stft(test_mix(EXPORT_N))

    onnx_path = out_dir / f"bsrofo_sw_{STEM}.onnx"
    with torch.no_grad():
        torch.onnx.export(core, (z,), str(onnx_path), input_names=["spec_in"], output_names=["spec"],
                          dynamic_axes={"spec_in": {3: "frames"}, "spec": {3: "frames"}},
                          opset_version=17, do_constant_folding=True)
    print("wrote", onnx_path, f"{onnx_path.stat().st_size / 1e6:.1f} MB")

    import onnxruntime as ort  # noqa: E402

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ref = out_dir / ("ref_bsrofo" if STEM == "bass" else f"ref_bsrofo_{STEM}")
    ref.mkdir(exist_ok=True)
    with torch.no_grad():
        for n in (EXPORT_N, 3 * 44100 + 777):
            mix = test_mix(n, seed=1)
            z = stft(mix)
            out = core(z)
            (o,) = sess.run(None, {"spec_in": z.numpy()})
            print(f"n={n}: onnx vs torch spec max abs err {float(np.abs(o - out.numpy()).max()):.2e}, "
                  f"peak {float(out.abs().max()):.2f}")
        mix.numpy().tofile(ref / "mix.f32")
        # SW's stems from the stock forward (independent of the split above); a fine-tune's from
        # the split graph itself (it has no stock forward).
        full = m(mix)[0] if sw else None
        waves = istft(core(z), mix.shape[-1])
        waves = waves[None] if len(STEMS) == 1 else waves
        for k, (s, o) in enumerate(zip(STEMS, spec["outs"])):
            w = full[o[1]] if o[0] == "sw" else waves[k]
            w.numpy().astype(np.float32).tofile(ref / f"{s}.f32")
        z.numpy().tofile(ref / "spec_in.f32")
        print(f"wrote reference vectors ({mix.shape[-1]} samples) to", ref)


if __name__ == "__main__":
    main()
