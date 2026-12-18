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

> **This is one card on one board.** The driver patch was tested on this
> stack, not proven across every arm64 build. The CUDA arch, driver version
> and VRAM budget are card-specific. RK3588 and Ampere Altra are candidates,
> not verified hosts. See [What transfers](#what-transfers).

---

## Hardware (worked example — substitute your own)

| | |
|---|---|
| Host | Raspberry Pi 5 Model B 1.0, aarch64 (Debian 13 trixie) |
| GPU | NVIDIA RTX PRO 4000 Blackwell SFF Edition, 24467 MiB |
| Driver | 580.95.05 (open GPU kernel modules, built from source) |
| CUDA | 13.0 (13.0.88), sm_120a |
| Link | M.2 → OCuLink → PCIe, configured **Gen2 x1** (`dtparam=pciex1_gen=2`); live negotiated rate 2.5 GT/s (Gen1 x1) |
| llama.cpp | build 13220 (commit `0528f5a21`) |

### Measured: live server and standalone benchmark

**Server (2026-12-17, single stream).** This refreshes the earlier 14 December run, which read **672 tok/s prefill /
47.3 tok/s decode** with the same script.

| metric | value |
|---|---|
| model | Inkling-2-Mini, IQ4_NL 4.5 bpw, 17.6 GB, 26.07 B params |
| context | **65,536** |
| prefill | **676 tok/s** (min 673, max 679; 0.9% range / median) |
| decode | **47.8 tok/s** (min 47.8, max 47.9; 0.1%) |
| TTFT | **1.75 s** (1.75–1.76) for ~1,185 prompt tokens |
| VRAM | **19,779 / 24,467 MiB** (earlier reading 19,813) |
| boot→serving | ~285 s (17.6 GB reads over NFS in the observed boot case) |

Method: `bench-inference.sh 3 128 500` at 08:23 CST, medians of three counted
reps after one warm-up, **prompt cache off**. Range is max–min; the
comparison section below uses the same range definition. These are single-stream results, not aggregate throughput.

**Standalone `llama-bench` (2026-12-17).** On the same GPU, build and model,
`pp512` reached **1,727 tok/s** with `-lm none` (median of 25, 1,704–1,740;
94.7% of our x86 desktop). `tg128` reached **57.8 tok/s** with default loading
(median of five, 57.6–57.9). These were separate runs, not live chat rates.
[Run the terminal demo](#standalone-terminal-demo).

---

## What works and what doesn't

**Expected to run on (verified only on the Pi 5 above):**

| | |
|---|---|
| **CPU** | an **arm64/aarch64** board with a PCIe slot — Raspberry Pi 5 (verified). RK3588 and Ampere Altra are candidates, not tested here. *Not* Jetson: those use NVIDIA's own L4T/Tegra stack for the integrated GPU, a different path entirely |
| **GPU** | any **Turing or later** NVIDIA card — RTX 20-series and up, RTX A-series, RTX PRO, datacenter A100/H100/B200. The open kernel modules *require* Turing: [the module's own README](https://github.com/mariobalanica/open-gpu-kernel-modules) says "any Turing or later GPU", because they depend on the GSP firmware introduced in Turing |
| **OS** | an arm64 Linux able to build the open modules; kernel headers required. Verified on **Debian 13 trixie**. Ubuntu/Fedora arm64 are untested here. |
| **Kernel** | This 6.18 build needed [the patch](01-kernel-6.18-pci-resize.patch) for the `pci_resize_resource` signature change. Other kernels/trees untested |
| **Engine** | **llama.cpp / CUDA** — tested here. vLLM was not tested on this box |

**This will not:**

- **NVIDIA cards before Turing** (GTX 9/10 series, Pascal, Volta). The proprietary driver supports them, but it does not build on arm64 — and the open modules cannot load on them: **no Turing ⇒ no GSP ⇒ no open modules**. There is no path for a pre-Turing card on arm64.
- **RISC-V, x86, other arches.** x86 doesn't need any of this — NVIDIA ships native packages. The open-module source builds for x86_64 too but you would just install the driver.
- **Distros whose kernels ship 16 KB pages without a 4 KB option** (on a Pi, `kernel=kernel8.img` gives you 4 KB — verify with `getconf PAGESIZE` → 4096). The NVIDIA module does not support 16 KB pages anywhere.
- **GPUs without Resizable BAR** — `nv_resize_pcie_bars` bails out cleanly, so it still works, just slower on large VRAM allocs; the patch is a no-op there (the function early-returns if `sizes == 0`).
- **vLLM / TGI / TensorRT-LLM as-is.** See the engine section.

**The honest caveat:** this is one card on one board. The `pci_resize_resource` patch was tested against this driver tree. The systemd/`RequiresMountsFor` pattern and the benchmark script are less hardware-specific; the CUDA arch, driver version and VRAM→context are per-card. Detail in [What transfers](#what-transfers).

---

## Engine: llama.cpp, not vLLM

The obvious question a viewer asks: why not vLLM?

- **vLLM publishes no arm64 wheel.** On PyPI, `vllm` is `manylinux1_x86_64.whl` plus a source tarball. On a Pi you `pip install` the *sdist* and build it — which compiles CUDA extensions and pulls torch. That's a day of work, not an install.
- **Torch *does* have aarch64 CUDA wheels** (`torch+cu130 … aarch64`, 427 MB), so it isn't impossible. It's a second stack: torch + CUDA toolkit + vLLM source, all matching one driver version.
- **vLLM targets datacenter GPUs** (H100/B200) with flash-attention/paged-attention kernels tuned for them. An RTX PRO 4000 SFF over a Gen2 x1 link is not a tested target.
- **The win isn't there.** vLLM's advantage is continuous batching — many concurrent requests. Single-stream, one lane of PCIe, one user (the usual SBC job) — llama.cpp measured 47.8 tok/s here, and its whole tree is 124 MB of `.so`s on top of a binary, no Python.

**Less engine-specific:** the `pci_resize_resource` patch, 4 KB pages, the OCuLink/Gen2 link, the NFS layout, and the `RequiresMountsFor` + `TimeoutStartSec=0` unit pattern. That unit can launch another server binary, but `vllm serve` was not tested. The launcher flags (`-ngl 99 -c 65536 --jinja --no-warmup`) are llama.cpp's. `bench-inference.sh` hits OpenAI-compatible HTTP, so it would talk to vLLM too — but vLLM doesn't emit llama.cpp's `timings` block, so the prefill/decode split wouldn't work the same way.

---

## ⚠️ Start here: the reasons this takes a weekend

Every one of these cost real hours. Read this before booting a compiler.

**1. 16 KB pages may break the NVIDIA driver. Check your kernel option.**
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

We built the arm64 driver from **[mariobalanica/open-gpu-kernel-modules](https://github.com/mariobalanica/open-gpu-kernel-modules)**,
branch **`non-coherent-arm-fixes`**, with that patch applied. That fork is what
we tested on the Pi. The patch was not submitted upstream, and we did not test
NVIDIA’s upstream `open-gpu-kernel-modules` on arm64; other driver trees may
have different fixes or requirements.

**3. Download the model on a different machine.**
The Pi's root filesystem (29 GB, ~11 GB free) cannot hold a 17.6 GB GGUF, and
the model does not belong on it. Fetch it on a box with space (here: on a DGX
Spark) onto an NFS share, then mount that on the Pi. `/mnt/network-models` here
is an NFS mount — **read-only with `nofail`**, so a dead NAS doesn't wedge boot.

**4. `/tmp` is a 3.9 GB tmpfs. The CUDA installer payload is 4 GB.**
It fills and fails in a confusing way. Use `TMPDIR=/var/tmp` (enough free disk).
The build steps below have **not been reproduced on a clean machine by a
second user**; this is a worked example, not a supported installer.

**5. The CUDA installer can fail without a TTY and can die with your SSH session.**
`curl | sh` may fail. Run the install from an interactive shell so it stays
alive while the installer runs for several minutes.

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

# 2. Kernel headers matching the running kernel
sudo apt install linux-headers-$(uname -r) build-essential dkms

# 3. Arm64 open kernel modules, checked out to the same version as userspace.
#    Confirm version.mk says 580.95.05, and apply the patch if the 6.18 build errors.
git clone -b non-coherent-arm-fixes https://github.com/mariobalanica/open-gpu-kernel-modules.git
cd open-gpu-kernel-modules
# Apply only if the compiler rejects the three-argument pci_resize_resource call.
git apply /path/to/01-kernel-6.18-pci-resize.patch
make modules -j$(nproc)
sudo make modules_install

# 4. NVIDIA user space, user-space only. The .run installer needs a TTY and
#    TMPDIR on real disk. Do not pass --driver or --no-kernel-modules.
#    Run it from an interactive root shell (sudo -i) so SSH cannot kill it.
TMPDIR=/var/tmp sudo sh ./NVIDIA-Linux-aarch64-580.95.05.run --silent --toolkit

# 5. CUDA 13.0 toolkit, using the matching SBSA installer
#    TMPDIR matters — /tmp is a 3.9 GB tmpfs.
export PATH=/usr/local/cuda-13.0/bin:$PATH
export CUDACXX=/usr/local/cuda-13.0/bin/nvcc

# 6. llama.cpp for Blackwell (sm_120a)
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### PCIe link

```bash
# /boot/firmware/config.txt
dtparam=pciex1_gen=2
```

Gen 3 was tried and produced carrier/signal problems; Gen 2 x1 is stable.
A 26 B model did 47.8 tok/s decode with weights in VRAM. The link's share of that result was not isolated. On the Pi the live negotiated link read **2.5 GT/s, PCIe Gen1 x1**, despite the Gen2 config setting.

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

## Standalone terminal demo

Use two terminals on the Pi. `llama-bench` loads its own copy of the model.
The 24 GB card cannot hold both copies, so **inference will be offline**
until the server reloads. Wait for active requests to finish first.

**Terminal 1 — GPU utilization, VRAM and power**, refreshed every second:

```bash
watch -n 1 nvidia-smi
```

**Terminal 2 — prefill and decode.** Adjust the model path for your installation.
This Bash block expects the `inkling` unit above to be running. It restarts
that unit on exit, including when you interrupt the benchmark with Ctrl+C.

```bash
(
  set -e
  model=/mnt/network-models/hf-archive/Inkling-2-Mini-ggml-org/Inkling-2-Mini-IQ4_NL.gguf
  bench="$HOME/llama.cpp/build/bin/llama-bench"
  test -r "$model" && test -x "$bench" || { echo 'Check model and bench paths'; exit 1; }
  systemctl is-active --quiet inkling || { echo 'Expected inkling to be running'; exit 1; }
  sudo systemctl stop inkling
  trap 'sudo systemctl start inkling' EXIT
  "$bench" -m "$model" -ngl 99 -p 512 -n 128 -r 5 -fa 1 -lm none --progress
)
```

`--progress` shows repetitions as they run. The **t/s** column updates when
**each test finishes**, not every second. `pp512` measures processing a
512-token prompt; `tg128` measures generating 128 tokens in a separate test.
The table shows mean ± standard deviation. This demo uses `-lm none` for both
rows; the medians at the top used different runs and loading modes.

For the published prefill test, replace the benchmark line with:

```bash
"$bench" -m "$model" -p 512 -n 0 -r 25 -fa 1 -lm none --progress -v -o json
```

Take the median of `samples_ts`. To reproduce the default-loading decode run,
use `-p 512 -n 128 -r 5 -fa 1 -o json` instead, omitting `-lm none`.

If the shell closes before cleanup, run `sudo systemctl start inkling`.
Check `curl -sS http://127.0.0.1:8080/health` for `{"status":"ok"}`;
loading over NFS can take several minutes.

## Live server benchmark: `bench-inference.sh`

This script sends requests to the running server over HTTP. It doesn't load
another model or restart the service. Run it without competing traffic.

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

## If you load the model locally instead of NFS

The NFS-backed mapping above is **specific to this setup**. If the GGUF lives
on local storage (microSD, USB SSD, NVMe), the model is not fetched over the
network, but **memory mapping is still enabled by default**. Mapping a file does not necessarily load it into memory at once:
the kernel may fault CPU-side tensors in as they are read. VRAM has its own
copy regardless of the local storage backend.

For a clean, single-stream comparison:

```bash
# Test with the SAME model, build, flags and input on both runs
llama-bench -m /path/to/model.gguf -p 512 -n 128 -r 25 -fa 1 -lm auto
llama-bench -m /path/to/model.gguf -p 512 -n 128 -r 25 -fa 1 -lm none
```

Keep `-n 0` when timing **prefill alone**. Record device memory and the model
buffer breakdown in verbose output. If the Pi ramps under `-lm auto` but not
`-lm none`, check page faults during the run; if only the first few reps are
slow and later reps stay fast, suspect page loading, not GPU throttling.

On this box, `-lm none` put 469.31 MiB on `CUDA_Host` instead of `CPU_Mapped`
and removed the cold-start ramp in `llama-bench`. **It did not close the
server gap.** On December 18, `bench-inference.sh 3 128 500` with `-lm none`
measured 677 tok/s prefill (675–680) and 47.8 tok/s decode (47.6–47.8),
close to the default-loading results above. Even with 512 uncached random
token IDs, `/completion` measured 859 tok/s (835–862, five runs). The cause
of the remaining difference is unresolved. We did not test local storage.

The rest of the boot/load time depends on storage and model size. The NFS cold
load here took roughly 5 minutes for 17.6 GB; **we did not measure a microSD
or NVMe copy of the same file.** Do not assume local storage fixes either
load-time or runtime slowdowns without measuring.

---

## Is this as good as a "real" system?

The question people actually ask: same model, same card — is the ARM board
leaving performance on the table? We ran the identical benchmark on both, with
one physical RTX PRO 4000 SFF card moved between an **x86 desktop**
(i7-13700K, Ubuntu, PCIe Gen4 x16) and the **Pi 5** (arm64, PCIe Gen2 x1).

### The A/B

One GPU, two hosts, byte-identical model file (`IQ4_NL`, 17,627,940,768 bytes
on both), same llama.cpp commit (`0528f5a21`, build b13220, built on each host
with `CMAKE_CUDA_ARCHITECTURES=120`), same flags
(`-p 512 -n 128 -r 5 -fa 1`), all layers on the GPU, 5 reps:

> **Don't read the 2.36× row as a speed limit.** That Pi result is the
> pre-fix, cold-memory-mapping measurement. The same card, file and build
> reached **94.7% of the desktop's prefill speed** with `-lm none`; the x86
> host has not yet been tested in that mode. See below.

| | x86: i7-13700K | arm64: Pi 5 | ratio |
|---|---:|---:|---:|
| **Decode** `tg128`, default loading | **66.4 tok/s** (66.3–66.7) | **57.8 tok/s** (57.6–57.9) | **87.1% of desktop** |
| **Prompt** `pp512`, default loading, first 5 reps — **before the mapping fix** | **1,824 tok/s** (1,819–1,838) | **773 tok/s** (521–932) ⚠️ | ⚠️ **not a steady-state ratio** |
| **Prompt** `pp512`, `-lm none`, 25 reps | *not run in that mode* | **1,727 tok/s** (1,704–1,740) | **94.7% of desktop** |
| Power cap | not throttling | `SW Power Cap : Active` | |
| PCIe link (max) | Gen4 x16 | Gen2 x1 | |
| Driver | 595.112.07 | 580.95.05 | |

**Decode: the Pi is about 13% slower in the medians above.** The host CPU is
a plausible contributor because scheduling and sampling land there, but we did
not isolate it. Driver versions also differ. This is a platform-level gap,
not a single-variable diagnosis.

**Prompt: the initial 2.36× ratio is a cold-memory-mapping effect.** The Pi
kept part of the model memory-mapped from NFS: llama.cpp reported 469.31 MiB
in `CPU_Mapped` and 16,330.65 MiB in `CUDA0`. Random benchmark tokens faulted
in input-embedding pages. Running the same build and file with `-lm none`
loaded those 469.31 MiB into `CUDA_Host` and removed the ramp:
auto / none / auto first-five medians **778 / 1,727 / 773 tok/s**. NFS server
reads during prefill shrank from **77.54 MB on rep 1 to 0.66 MB on rep 24**
with auto restored. The card did not need repeated reps to warm: disabling
mapping gave the same result on rep 1.

This is evidence for memory-mapping behavior on this NFS setup, not an
explanation of every platform difference. We did not run a no-mmap comparison
on the x86 host, or a no-mmap decode comparison, so the decode gap remains
open. The 25-rep Pi prefill result uses a different loading mode and more
reps than the desktop; it is not a controlled single-variable A/B. Do not
quote 2.36× as the sustained capability gap.

**The 70 W power-limit experiment does not establish a performance cause.**
Changing x86 from 70 W to 60 W gave **1,822 vs 1,542 tok/s prefill** and
**66.4 vs 62.2 tok/s decode** over five reps, with roughly 1% range in each
run. That shows the cap can affect speed, not that it explains the cold
mapping ramp or the decode difference. `nvidia-smi -pl 75` was refused;
the reported allowed range is 60–70 W.

### What this does not claim

- **The link is a confound, not a diagnosis.** The x86 host had Gen4 x16 and
  the Pi Gen2 x1. Both the bandwidth and (via power headroom) the clocks are
  different, so attribute the *direction* ("the Pi is slower"), not the exact
  cause of the prompt gap.
- **Single-stream only.** One request at a time; not aggregate throughput.
- **Not a quality comparison.** Speed only; nobody scored the output.
- **Different llama.cpp builds in the first pass.** The docker image was
  b13368 and piai b13220. Both builds agree on the x86 host (1,814 vs 1,826
  prefill, 67.6 vs 66.4 decode), so the gap is not a build artefact — but the
  numbers above are the same-commit pair.

### The published comparison, for scale

Same model, same engine, same test shape, an **RTX 3090** on Ubuntu with
`UD-Q4_K_M` (16.6 GB) — [majorminor.xyz cuda-recipes-008](https://majorminor.xyz/research/cuda-recipes-008)
reports `pp512` 1,411 tok/s and `tg128` 56.8 tok/s. Our x86 host with this SFF
card did 1,824 / 66.4; the Pi's comparable default-loading run read 773 / 57.8. Different quant family
(IQ4_NL vs UD-Q4_K_M) and a different card, so treat it as a sanity check on
the order of magnitude rather than a controlled result.

### The error bars — full data

| test | x86 median | x86 spread | arm64 median | arm64 spread |
|---|---:|---:|---:|---:|
| `pp512`, default loading, 5 reps | 1,824 | 1819–1838 | 773 | 521–932 |
| `pp512`, Pi `-lm none`, 25 reps | — | — | 1,727 | 1,704–1,740 |
| `tg128`, default loading, 5 reps | 66.4 | 66.3–66.7 | 57.8 | 57.6–57.9 |

The default-loading Pi prefill range partly reflects the NFS page-fault ramp, not a stable spread; `-lm none` was stable at 1,704–1,740. Report the loading mode, rep count and range
alongside any prefill comparison.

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

- **`pci_resize_resource` patch for kernel 6.18** — apply on a verified
  compile failure. It preserves the legacy argument instead of enabling
  resize. It was confirmed against this driver tree and kernel; other trees
  may already carry a fix.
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
