# Copyright of the model and of the way it is fed: Ceva (DPDFNet)
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
#
# Changed: written anew and shorter from package/src/dpdfnet/{api,audio,onnx_backend}.py of
# https://github.com/ceva-ip/DPDFNet (commit 9bd9844a227bb6aa57e55588d8d0e961fcff1c46): numpy instead of librosa, both
# channels, and the last 20 ms kept, which the makers' own script gives back as silence.
"""DPDFNet-8 (48 kHz) for OVS's Remove noise (capability clean-sound), on the processor.

In: a WAV of 48 000 Hz, two channels, 32-bit float. Out: the same, as long to the sample, every sample in its place.
The network is made for one channel: left and right are cleaned each by itself, once when they are the same.
"""
import os
import struct
import time

import numpy as np

REPO = "Ceva-IP/DPDFNet"
FILE = "onnx/dpdfnet8_48khz_hr.onnx"
RATE = 48000
LATE = 4  # frames the network's answer is behind what it was given
_STATE = {}


def window(n):
    s = np.sin(np.pi * (np.arange(n) + 0.5) / n)
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


def frames_of(x, size):
    """The spectra of `x`, half a window apart, the first one around its first sample: [frames, size / 2 + 1]."""
    x = np.pad(x, size // 2, mode="reflect")
    at = np.lib.stride_tricks.sliding_window_view(x, size)[::size // 2]
    return np.fft.rfft(at * window(size), axis=1).astype(np.complex64)


def sound_of(spectra, size):
    """The sound of `spectra`, laid over each other: the squares of two windows half a window apart make one."""
    hop = size // 2
    parts = np.fft.irfft(spectra, size, axis=1).astype(np.float32) * window(size)
    y = np.zeros((len(parts) + 1) * hop, np.float32)
    for i, p in enumerate(parts):
        y[i * hop:i * hop + size] += p
    return y[hop:]


class Net:
    def __init__(self, session):
        self.run, (spec, state) = session.run, session.get_inputs()[:2]
        self.names = (spec.name, state.name)
        self.gives = [o.name for o in session.get_outputs()[:2]]
        self.size = (int(spec.shape[-2]) - 1) * 2
        m = session.get_modelmeta().custom_metadata_map
        first = [np.array([float(v) for v in m[k].split(",")], np.float32) for k in ("erb_norm_init", "spec_norm_init")]
        many = [int(m[k]) for k in ("erb_norm_state_size", "spec_norm_state_size")]
        if [len(f) for f in first] != many:
            raise ValueError("this is not the file this adapter is made for")
        self.state = np.zeros(int(m["state_size"]), np.float32)
        self.state[:sum(many)] = np.concatenate(first)


def isolate(net, x, step):
    """`x` [samples] without its noise, as long; `step()` after every second of it."""
    size, hop = net.size, net.size // 2
    # Silence behind it, so that the answer for its last sample still comes.
    given = frames_of(np.pad(x, (0, (LATE + 2) * hop + size)), size)
    made, state = np.empty_like(given), net.state.copy()
    for i, s in enumerate(given):
        one = np.stack((s.real, s.imag), -1).astype(np.float32)[None, None]
        one, state = net.run(net.gives, {net.names[0]: one, net.names[1]: state})
        made[i] = one[0, 0, :, 0] + 1j * one[0, 0, :, 1]
        if i % (RATE // hop) == 0:
            step(i / len(given))
    return sound_of(made[LATE:], size)[:len(x)]


def read_wav(path):
    """The samples of a 48 000 Hz, two channel, 32-bit float WAV: [2, samples]."""
    with open(path, "rb") as f:
        b = f.read()
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("the sound given is not a WAV file")
    at, shape = 12, None
    while at + 8 <= len(b):
        name, size = b[at:at + 4], struct.unpack("<I", b[at + 4:at + 8])[0]
        if name == b"fmt ":
            shape = (*struct.unpack("<HI", b[at + 10:at + 16]), *struct.unpack("<H", b[at + 22:at + 24]))
        elif name == b"data":
            if shape != (2, RATE, 32):
                raise ValueError("the sound given is %s, not 2 channels at %d Hz in 32-bit float" % (shape, RATE))
            many = min(size, len(b) - at - 8) // 8
            if many:
                return np.frombuffer(b, "<f4", 2 * many, at + 8).reshape(-1, 2).T.astype(np.float32)
        at += 8 + size + size % 2
    raise ValueError("the sound given has no samples")


def write_wav(path, x):
    data = np.ascontiguousarray(x.T).astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " +
                struct.pack("<IHHIIHH", 16, 3, 2, RATE, RATE * 8, 8, 32) + b"data" + struct.pack("<I", len(data)))
        f.write(data)


def load():
    if "net" not in _STATE:
        import onnxruntime as ort

        from ovs_engine.util import model_dir
        how = ort.SessionOptions()
        # As the makers run it: the steps are too small to share between processors.
        how.intra_op_num_threads = how.inter_op_num_threads = 1
        _STATE["net"] = Net(ort.InferenceSession(os.path.join(str(model_dir(REPO)), *FILE.split("/")), how,
                                                 providers=["CPUExecutionProvider"]))
    return _STATE["net"]


def generate(inputs, out, report):
    if (inputs.get("keep") or "everyone") != "everyone":
        raise ValueError("this model keeps everyone who talks; it cannot keep the main voice alone")
    given = read_wav(inputs["audio"]["path"])
    net, began = load(), time.time()
    sides = [given[0]] if np.array_equal(given[0], given[1]) else [given[0], given[1]]
    made = [isolate(net, s, lambda f, i=i: report.progress((i + f) / len(sides))) for i, s in enumerate(sides)]
    write_wav(os.path.join(out, "clean.wav"), np.stack((made[0], made[-1])))
    report.progress(1.0)
    print("[dpdfnet] %.1f s of sound in %.1f s" % (given.shape[1] / RATE, time.time() - began))
    return {"kind": "audio", "files": ["clean.wav"]}
