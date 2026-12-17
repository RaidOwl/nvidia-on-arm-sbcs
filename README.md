# NVIDIA GPUs on ARM SBCs

Running a desktop/datacenter NVIDIA GPU on an ARM single-board computer —
here, an RTX PRO 4000 Blackwell SFF on a Raspberry Pi 5 over OCuLink,
serving a 26 B LLM with llama.cpp.

> **Why this repo exists:** on x86 you install the native NVIDIA driver and you
> are done. On arm64 there is no such thing — you build the open kernel modules
> from source, and then you hit a stack of traps that nobody has written down.
> This is the worked example: what had to be fixed, in what order, and the
> measured result.

> **What this repo is:** the parts that are *not* obvious or *not* documented
> anywhere else: a 5-line kernel patch for 6.18, a systemd unit that survives
> reboots, and a benchmark script that doesn't lie to you.
> It is not a fork of llama.cpp. The build itself is stock upstream.

> **This is one card on one board.** Most of what follows is board-generic
> (`pci_resize_resource` affects every arm64 build on kernel 6.18), but the
> CUDA arch, driver version and VRAM budget are specific to this card — see
> [What transfers](#what-transfers). The version numbers below are a
> *worked example*, not a requirement.

---

## Hardware (worked example — substitute your own)

| | |
|---|---|
| Host | Raspberry Pi 5 Model B 1.0, aarch64 (Debian 13 trixie) |
| GPU | NVIDIA RTX PRO 4000 Blackwell SFF Edition, 24467 MiB |
| Driver | 580.95.05 (open GPU kernel modules, built from source) |
| CUDA | 13.0 (13.0.88), sm_120a |
| Link | M.2 → OCuLink → PCIe, **Gen2 x1** (`dtparam=pciex1_gen=2`) |
| llama.cpp | build 13220 (commit `0528f5a21`) |

### Measured (2026-12-14, single stream)

| metric | value |
|---|---|
| model | Inkling-2-Mini, IQ4_NL 4.5 bpw, 17.6 GB, 26.07 B params |
| context | **65,536** |
| prefill | **672 tok/s** (spread 2.8% over 3 reps) |
| decode | **47.3 tok/s** (spread 0.4%) |
| TTFT | 1.76 s (uncached, ~1185 tok prompt); 0.89 s warm-cached |
| VRAM | 19,813 / 24,467 MiB |
| boot→serving | ~285 s (17.6 GB reads over NFS) |

Method: 3 serial reps, discarded warm-up, medians with min/max + spread,
**prompt cache off**. Single-stream only — llama.cpp serves one request at a
time by default, so this is not aggregate throughput under concurrency.

---

## What works and what doesn't

**This will run on:**

| | |
|---|---|
| **CPU** | any **arm64/aarch64** board with a PCIe slot for a discrete card — Raspberry Pi 5 (verified), RK3588 boards with PCIe, Ampere Altra servers. *Not* Jetson: those use NVIDIA's own L4T/Tegra stack for the integrated GPU, a different path entirely |
| **GPU** | any **Turing or later** NVIDIA card — RTX 20-series and up, RTX A-series, RTX PRO, datacenter A100/H100/B200. The open kernel modules *require* Turing: [the module's own README](https://github.com/mariobalanica/open-gpu-kernel-modules) says "any Turing or later GPU", because they depend on the GSP firmware introduced in Turing |
| **OS** | any arm64 Linux that can build the open kernel modules — it needs **kernel headers**, not a specific distro. Verified on **Debian 13 trixie** (Raspberry Pi OS); Ubuntu arm64 and Fedora arm64 are the same procedure |
| **Kernel** | 6.18+ needs [our patch](01-kernel-6.18-pci-resize.patch) (a `pci_resize_resource` signature change). 6.x < 6.18 works unpatched. The driver is built against the running kernel's headers |
| **Engine** | **llama.cpp** — the OpenCUDA backend is the one that works here. See below for why not vLLM |

**This will not:**

- **NVIDIA cards before Turing** (GTX 9/10 series, Pascal, Volta). The proprietary driver supports them, but it does not build on arm64 — and the open modules cannot load on them: **no Turing ⇒ no GSP ⇒ no open modules**. There is no path for a pre-Turing card on arm64.
- **RISC-V, x86, other arches.** x86 doesn't need any of this — NVIDIA ships native packages. The open-module source builds for x86_64 too but you would just install the driver.
- **Distros whose kernels ship 16 KB pages without a 4 KB option** (on a Pi, `kernel=kernel8.img` gives you 4 KB — verify with `getconf PAGESIZE` → 4096). The NVIDIA module does not support 16 KB pages anywhere.
- **GPUs without Resizable BAR** — `nv_resize_pcie_bars` bails out cleanly, so it still works, just slower on large VRAM allocs; the patch is a no-op there (the function early-returns if `sizes == 0`).
- **vLLM / TGI / TensorRT-LLM as-is.** See the engine section.

**The honest caveat:** this is one card on one board. The `pci_resize_resource` patch is *universal* for arm64-on-6.18, the systemd/`RequiresMountsFor` pattern and the benchmark script are hardware-agnostic; the CUDA arch, driver version and VRAM→context are per-card. Detail in [What transfers](#what-transfers).

---

## Engine: llama.cpp, not vLLM

The obvious question a viewer asks: why not vLLM?

- **vLLM publishes no arm64 wheel.** On PyPI, `vllm` is `manylinux1_x86_64.whl` plus a source tarball. On a Pi you `pip install` the *sdist* and build it — which compiles CUDA extensions and pulls torch. That's a day of work, not an install.
- **Torch *does* have aarch64 CUDA wheels** (`torch+cu130 … aarch64`, 427 MB), so it isn't impossible. It's a second stack: torch + CUDA toolkit + vLLM source, all matching one driver version.
- **vLLM targets datacenter GPUs** (H100/B200) with flash-attention/paged-attention kernels tuned for them. An RTX PRO 4000 SFF over a Gen2 x1 link is not a tested target.
- **The win isn't there.** vLLM's advantage is continuous batching — many concurrent requests. Single-stream, one lane of PCIe, one user (the usual SBC job) — llama.cpp's 47 tok/s is the right fit, and its whole tree is 124 MB of `.so`s on top of a binary, no Python.

**What's engine-agnostic:** the `pci_resize_resource` patch (driver-level), 4 KB pages, the OCuLink/Gen2 link, the NFS layout, and the `RequiresMountsFor` + `TimeoutStartSec=0` unit pattern — that unit works for *any* server binary, `vllm serve` included, if you get vLLM built. The launcher flags (`-ngl 99 -c 65536 --jinja --no-warmup`) are llama.cpp's. `bench-inference.sh` hits OpenAI-compatible HTTP, so it would talk to vLLM too — but vLLM doesn't emit llama.cpp's `timings` block, so the prefill/decode split wouldn't work the same way.

---

## ⚠️ Start here: the reasons this takes a weekend

Every one of these cost real hours. Read this before booting a compiler.

**1. 16 KB pages break the NVIDIA driver. You need 4 KB pages.**
Raspberry Pi OS 6.6-era kernels default to 16 KB pages. The NVIDIA open
kernel module does not support them. Put in `/boot/firmware/config.txt`:

```
kernel=kernel8.img
```

`kernel8.img` is the 4 KB-page build. Nothing loads until you do this.

**2. `pci_resize_resource()` gained a parameter in kernel 6.18.**
This is the compile error everybody hits and nobody has published a fix for —
`too many arguments to function 'pci_resize_resource'`. The open kernel module
sources in the mariobalanica arm64 tree still have the old 3-argument call.
Apply [01-kernel-6.18-pci-resize.patch](01-kernel-6.18-pci-resize.patch) —
five lines, `#if LINUX_VERSION_CODE >= KERNEL_VERSION(6,18,0)`, pass `0` as the
new `exclude_bars` argument (legacy behaviour).

**3. Download the model on a different machine.**
The Pi's root filesystem (29 GB, ~11 GB free) cannot hold a 17.6 GB GGUF, and
the model does not belong on it. Fetch it on a box with space (here: on a DGX
Spark) onto an NFS share, then mount that on the Pi. `/mnt/network-models` here
is an NFS mount — **read-only with `nofail`**, so a dead NAS doesn't wedge boot.

**4. `/tmp` is a 3.9 GB tmpfs. The CUDA installer payload is 4 GB.**
It fills and fails in a confusing way. Point the installer at disk:
`TMPDIR=/var/tmp` (or wherever you have 4.5 GB).

**5. The CUDA installer needs a real TTY and dies with your SSH session.**
It refuses to run without `/dev/tty` (so `curl | sh`... no). And if you run it
eight minutes in over SSH and the connection drops, the install dies mid-flight.
Run it detached:

```bash
setsid ... > /var/log/cuda-install.log 2>&1 < /dev/null &
```

**6. Never pass `--driver` to the CUDA installer.**
The installer's bundled driver overwrites the patched modules you just built
(you'd then need to rebuild them). User-space only: `--silent --toolkit`.

**7. `RmInitAdapter failed` is not the card falling off the bus.**
We saw this three times in one session — once idle, once 8 min after reboot,
once during a bare `scp`. It clears on reboot, and `throttled=0x0` rules out
power. Suspects we did not fully isolate: the PCIe link, `pci=pcie_bus_safe`,
or the custom module. It looks like dead hardware and isn't. Worth knowing
before you RMA a card.

---

## Build order

```bash
# 1. 4 KB pages, then reboot. Verify with: getconf PAGESIZE   -> 4096
echo "kernel=kernel8.img" | sudo tee -a /boot/firmware/config.txt

# 2. Kernel headers for the running kernel
sudo apt install linux-headers-$(uname -r) build-essential dkms

# 3. The arm64 open kernel modules, plus our 6.18 patch
git clone https://github.com/mariobalanica/open-gpu-kernel-modules.git
cd open-gpu-kernel-modules
git apply /path/to/01-kernel-6.18-pci-resize.patch
make modules -j$(nproc)
sudo make modules_install

# 4. NVIDIA user space (ARM64/SBSA), user-space only, detached with a TTY
curl -LO https://download.nvidia.com/XFree86/Linux-aarch64/580.95.05/NVIDIA-Linux-aarch64-580.95.05.run
sudo setsid ./NVIDIA-Linux-aarch64-580.95.05.run --silent --toolkit \
     > /var/log/nvidia-install.log 2>&1 < /dev/tty

# 5. CUDA 13.0 toolkit (sm_120a)
#    TMPDIR matters — /tmp is a 3.9 GB tmpfs
TMPDIR=/var/tmp ... cuda_13.0.88_...run

# 6. llama.cpp for Blackwell (sm_120a)
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j$(nproc)
```

### PCIe link

```bash
# /boot/firmware/config.txt
dtparam=pciex1_gen=2
```

Gen 3 was tried and produced carrier/signal problems; Gen 2 x1 is stable.
A 26 B model does 47 tok/s over one lane because the weights live in VRAM —
this is compute-bound, not link-bound.

---

## Serving: give the model a systemd unit

`inkling.service` and `run-inkling-server.sh` are in this repo. The unit has
two non-obvious fields:

- `RequiresMountsFor=/mnt/network-models` — the GGUF is on NFS. Without this
  the service can start before the mount and serve nothing.
- **`TimeoutStartSec=0`** — the 17.6 GB cold read takes ~285 s (`state=D`
  while it reads — that is not a hang). The default start timeout kills the
  service mid-load.

```bash
sudo cp run-inkling-server.sh /usr/local/bin/ && sudo chmod 755 /usr/local/bin/run-inkling-server.sh
sudo cp inkling.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now inkling
```

> **One GPU, one port: exactly one unit enabled.**
> A model started as a bare `nohup` process is not a deployment. We lost a
> model exactly this way: `qwen4.service` was enabled, Inkling was a `nohup`
> process, the Pi rebooted, systemd started Qwen4, it claimed `:8080` and the
> GPU, and Inkling vanished with no error anywhere. The old unit was stopped
> and **disabled but kept on disk** as a rollback:
>
> ```bash
> sudo systemctl disable --now qwen4 && sudo systemctl enable --now inkling
> ```

---

## Benchmarking: `bench-inference.sh`

Hits the **already-running** server over HTTP. Does not load a second model,
does not touch the unit, does not stop anything — safe during real traffic.

```bash
./bench-inference.sh [REPS] [GEN_TOKENS] [PROMPT_TOKENS] [CACHED]
# defaults: 3 reps, 256 gen, ~500 prompt, cache OFF
```

### The two ways a benchmark lies (we hit both)

**1. Never derive prefill from wall-clock.**
`prompt_tokens / wall_clock` charges the prefill with the entire decode — it
reported ~500 tok/s where the truth was 674, and ~19 tok/s decode where the
truth was 47.5. Read llama.cpp's own `timings` block: `prompt_per_second` and
`predicted_per_second`.

**2. The KV prompt cache fakes the prefill number.**
Identical prompts are served from cache — 4 tokens processed instead of 1185.
Same server, same model, one flag apart:

| | prefill | decode | tokens processed |
|---|---|---|---|
| cache ON | **4 tok/s** | 47.5 tok/s | 4 new, 1181 cached |
| cache OFF | **674 tok/s** | 47.5 tok/s | 1185 new, 0 cached |

The script sends `"cache_prompt": false` by default and prints `new / cached`
per rep so you can see whether the measurement is honest. `CACHED=1` gives
realistic warm-context latency.

**Decode is insensitive to all of it** — 47.3–47.7 tok/s in every
configuration. That's the number to trust for steady-state throughput; prefill
is the one that lies.

---

## Is this as good as a "real" system?

The fair question: this is a $90 board with a single-lane PCIe link — how far
off is it actually? We replicated a published benchmark on the same model with
the same engine and the same test shape. The answer: **decode is a tie, and the
prompt phase is where it costs you.**

### The reference

[majorminor.xyz/research/cuda-recipes-008](https://majorminor.xyz/research/cuda-recipes-008)
— Inkling-2-Mini on an **RTX 3090 (24 GB)**, Ubuntu 24.04, llama.cpp built for
sm_86, `llama-bench` with a 512-token prompt and a 128-token generation,
3 reps, all layers on the GPU, Unsloth `UD-Q4_K_M` (16.6 GB):

| | RTX 3090 (published) |
|---|---:|
| Prompt (`pp512`) | 1,411 tok/s |
| Decode (`tg128`) | 56.8 tok/s |

### Our replication

Same test shape on piai — `llama-bench -p 512 -n 128 -r 5 -fa 1`, flash
attention on, all layers on the GPU, `IQ4_NL` (16.41 GiB / 17.6 GB):

| | RTX 3090 (published) | Pi 5 + RTX PRO 4000 SFF | |
|---|---:|---:|---|
| Decode (`tg128`) | 56.8 tok/s | **57.1 – 58.1 tok/s** | **same** (within 2%) |
| Prompt (`pp512`) | 1,411 tok/s | **637 – 769 tok/s** | **~half** |
| Model size | 16.6 GB | 16.41 GiB | ~equal |

**Decode is a tie.** That is the number that matters for a chat model, and it
is the one you would expect to be memory-bandwidth-bound — the GPU is the same
class of silicon doing the same work, and the PCIe link doesn't enter into it.
A Pi 5 with a 24 GB Blackwell card generates tokens at the same rate as a
desktop RTX 3090 running the same model.

**Prompt processing is about half — and the cause is *not* the link.** It is
tempting to blame PCIe, but with all layers on the GPU the weights are resident
in VRAM: prefill streams activations across the link, not the model. What the
numbers actually show is the **70 W power limit**. Prefill draws far more power
than decode; the card throttles unevenly during the prompt phase
(`SW Power Cap : Active`) and not during generation — which is exactly the
pattern in the error bars below: prefill ±23% across reps, decode ±0.2%.

So the honest reading is: *decode matches a desktop RTX 3090; prefill is
roughly half, and we cannot cleanly attribute that to the link or to a
kernel-level difference without a controlled test on a higher-power card.*
Treat it as "the prompt phase is where this setup costs you", not as a
diagnosed root cause.

### The error bars are real

| test | median | min – max | spread |
|---|---:|---|---:|
| `pp512` (5 reps) | 769 tok/s | 581 – 982 | **±23%** |
| `tg128` (5 reps) | 58.1 tok/s | 57.9 – 58.2 | **±0.2%** |

Decode is rock-steady; prefill is bimodal across reps. Cause, from
`nvidia-smi -q -d PERFORMANCE`: **`SW Power Cap : Active`** on a 70 W limit.
Prefill draws far more power than decode, so the card throttles unevenly
during the prompt phase and not during generation. That is the SFF card's
design point, not a fault — but it means a single prefill number from this
box would be a lie, which is why both the range and the cap are reported.

### What this does not claim

- **The quants are not identical.** The 3090 run used Unsloth `UD-Q4_K_M`
  (16.6 GB); piai has ggml-org `IQ4_NL` (16.41 GiB). Sizes are within ~1% but
  they are different quantisation families (K-quant vs imatrix IQ), so treat
  the decode tie as "same ballpark", not a single-variable controlled result.
- **Single-stream only.** Both numbers are one request at a time. Do not
  compare against a vLLM continuous-batching figure — different question.
- **Not a quality comparison.** This is speed only; nobody scored the output.
- **One 3090 run.** The reference is one card, one build. The H100/A100
  numbers in the same corpus (61/42 tok/s llama.cpp) are slower than the 3090
  because llama.cpp is kernel-bound on those cards, and the really fast
  Inkling numbers come from vLLM + speculative decoding — a different engine.

### Sources

- RTX 3090 reference: <https://majorminor.xyz/research/cuda-recipes-008>
- H100 / A100 / L4 / T4 llama.cpp baselines (61 / 42-44 / 35 / 25-26 tok/s):
  <https://instabox.sh/blog/inkling-2-mini-on-our-gpus>
- RTX 4090, 24 GB, llama.cpp + DSpark: <https://aayushgarg.dev/posts/2026-11-23-inkling2-mini-llamacpp/>
- RTX 3090 stock-vs-patched llama.cpp (50 → 110 tok/s decode, 800 → 2,000 prefill):
  <https://github.com/prototux/llamacpp-inkling2mini>

---

## What transfers

**Transfers to any arm64 build:**

- **The `pci_resize_resource` patch.** It is in the generic PCIe BAR-resize
  path (`nv_resize_pcie_bars`), not a card-specific codepath, and it's the only
  caller in the tree. On kernel 6.18, *any* NVIDIA open-module build for *any*
  GPU fails to compile without it. This is the one universal item here.
- **The systemd unit pattern**, `RequiresMountsFor` + `TimeoutStartSec=0`,
  and the "one unit per GPU/port" rule.
- **`bench-inference.sh`** — pure HTTP, knows nothing about the hardware.
- **4 KB pages on a Pi.** Board-specific but board-generic: any Pi 5 running
  a 16 KB-page kernel needs `kernel=kernel8.img` for the NVIDIA module.

**Change per GPU:**

| | |
|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | `120` is Blackwell. Ada 89, Hopper 90, Ampere 86, Turing 75. Multiple: `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"` |
| Driver / CUDA version | pinned here to 580.95.05 / 13.0 for Blackwell; older cards need older drivers, newer cards newer |
| VRAM → context size | 24 GB gave `-c 65536`; scale to your card |
| `pciex1_gen` | Pi 5 + OCuLink specific — Gen 3 was unstable, Gen 2 x1 is |
| `mariobalanica` fork | needed for arm64; on x86 you build upstream NVIDIA `open-gpu-kernel-modules` with the same patch |

**Don't need any of this:** on x86_64, NVIDIA ships native packages. The whole
exercise exists because arm64 has no equivalent.

---

## Running a different model — the service is a template

**Nothing in this repo is Inkling-specific.** llama.cpp serves the GGUF you
point it at. The `inkling.service` / `run-inkling-server.sh` pair is a
*template*: copy it, change the model path, alias and context, and give the new
unit its own name.

This box ran `qwen4-35b-a3b` before Inkling, using the identical unit with a
different launcher — same `RequiresMountsFor`, same `TimeoutStartSec=0`, same
`Restart=always`:

```bash
# run-qwen4-server.sh — the only differences are the model and --alias
M=/mnt/network-models/hf-archive/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q3_K_M.gguf
exec /home/raidowl/llama.cpp/build/bin/llama-server \
  -m "$M" -ngl 99 -c 16384 --host 0.0.0.0 --port 8080 \
  --alias qwen4-35b-a3b --no-warmup
```

### Two things that *are* model-dependent

**1. `-c` (context) is a VRAM budget, not a constant.** Inkling ran at 65,536;
Qwen4-35B at 16,384 on the same card. To size it: the KV cache is
`n_ctx × n_layers × n_kv_heads × head_dim × 2 (K+V) × bytes_per_elem`. Bigger
models leave less room for KV; a 35 B at 16k and a 26 B at 64k will not both
fit. Always leave ~1–2 GB headroom for CUDA/compute buffers.

**2. `--jinja` is needed when the model ships a chat template.** Inkling's
launcher passes it, Qwen4's does not. llama.cpp reads the GGUF's embedded
template with `--jinja`; without it (or with a model that has no template)
tool calls and chat roles may be wrong. Same for `--reasoning-budget` if the
model reasons — that's per-model, not universal.

### Switching models on a single-GPU box

```bash
sudo systemctl disable --now inkling && sudo systemctl enable --now qwen4
```

**Exactly one unit enabled per GPU/port** — two enabled units will race for
`:8080`, the loser claims the GPU and the winner silently dies (see the
`nohup`/`qwen4.service` story above). Keep the old unit on disk rather than
deleting it: that is the rollback.

---

## License

The patch and scripts are MIT. NVIDIA driver and CUDA are subject to NVIDIA's
own licenses; llama.cpp is MIT. No model weights are hosted here.
