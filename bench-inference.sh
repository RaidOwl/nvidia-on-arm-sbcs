#!/usr/bin/env bash
# bench-inference.sh — throughput/latency check against the RUNNING
# llama-server on piai (:8080). Does NOT load a second model, does NOT
# touch the systemd unit, does NOT stop or restart the server.
# Safe to run anytime, including while the server serves real traffic.
#
# Usage:  bench-inference.sh [REPS] [GEN_TOKENS] [PROMPT_TOKENS] [CACHED]
#   defaults: 3 reps, 256 gen, ~500-token prompt, cache OFF
#   4th arg CACHED=1 keeps the KV prompt cache ON (realistic warm-context
#   numbers, but prefill becomes meaningless — llama.cpp reports speed for
#   only the handful of uncached tokens).
#
# PREFILL and DECODE come from llama.cpp's own `timings` block, NOT from
# wall-clock division (which charges prefill with the whole decode and
# inflates it badly). prefill = prompt_n/prompt_ms, decode =
# predicted_n/predicted_ms.
#
# CACHE: llama-server holds the prompt in its KV cache across requests, so
# a repeated prompt processes ~4 tokens instead of ~1200 and prefill reads
# as ~4 tok/s. This script sends `cache_prompt: false` so prefill is real.
# Medians over >=3 counted reps, plus min/max and a stability spread.
# The first request is a discarded warm-up (--no-warmup on the server
# means rep 1 would otherwise pay the cold-cache cost).

set -uo pipefail

HOST="${HOST:-http://127.0.0.1:8080}"
REPS="${1:-3}"
GEN="${2:-256}"
PROMPT_TOK="${3:-500}"
CACHED="${4:-0}"

command -v python3 >/dev/null || { echo "need python3"; exit 1; }

echo "===================================================================="
echo " piai inference bench — $(hostname) — $(date '+%Y-%m-%d %H:%M:%S')"
echo " endpoint: $HOST   reps: $REPS   gen: $GEN tok   prompt: ~$PROMPT_TOK tok"
echo " prompt cache: $([ "$CACHED" = "1" ] && echo "ON (prefill unreliable)" || echo "OFF (true prefill)")"
echo "===================================================================="

MODEL=$(curl -s --max-time 10 "$HOST/v1/models" \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
CTX=$(curl -s --max-time 10 "$HOST/props" \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('default_generation_settings',{}).get('n_ctx') or d.get('n_ctx') or '?')" 2>/dev/null)
echo " model: ${MODEL:-UNKNOWN}   n_ctx: ${CTX:-?}"
echo " gpu:   $(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo n/a)"
echo

[ -n "${MODEL:-}" ] || { echo "!! no model reachable at $HOST — aborting"; exit 1; }

python3 - "$MODEL" "$REPS" "$GEN" "$PROMPT_TOK" "$HOST" "$CACHED" <<'PYEOF'
import json, sys, time, urllib.request, statistics

(model, reps, gen, ptok, host, cached) = (
    sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
    sys.argv[5], sys.argv[6] == "1")
url = host.rstrip("/") + "/v1/chat/completions"

# deterministic filler so every rep sees an identical prompt
words = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do "
         "eiusmod tempor incididunt ut labore et dolore magna aliqua").split()
filler = " ".join(words[i % len(words)] for i in range(int(ptok * 1.3)))
prompt = "Reply with only the word DONE.\n\n" + filler


def run():
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": gen,
        "temperature": 0.0,
        "stream": False,
        "cache_prompt": cached,   # False => full prefill every rep
    }).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    wall = time.perf_counter() - t0
    t = d.get("timings") or {}
    u = d.get("usage") or {}
    return dict(
        wall=wall,
        pre=t.get("prompt_per_second"),
        dec=t.get("predicted_per_second"),
        pn=t.get("prompt_n", u.get("prompt_tokens")),
        cn=t.get("cache_n"),
        dn=t.get("predicted_n", u.get("completion_tokens")),
        ttft=(t.get("prompt_ms") / 1000.0) if t.get("prompt_ms") else None,
    )


print("  warm-up (discarded, pays cold cache) ... ", end=""); sys.stdout.flush()
try:
    r = run()
    print("wall %.2fs  prefill %.0f tok/s  decode %.1f tok/s" % (
        r["wall"], r["pre"] or 0, r["dec"] or 0))
except Exception as e:
    print("failed: %s" % str(e)[:80])
print()

rows = []
for i in range(1, reps + 1):
    print("  rep %d/%d ... " % (i, reps), end=""); sys.stdout.flush()
    try:
        r = run()
    except Exception as e:
        print("FAILED: %s" % str(e)[:90]); continue
    rows.append(r)
    print("wall %.2fs  prefill %5.0f tok/s  decode %5.1f tok/s   (new %s, cached %s -> %s tok)" % (
        r["wall"], r["pre"] or 0, r["dec"] or 0, r["pn"], r["cn"], r["dn"]))

if not rows:
    print("\nNo successful reps."); sys.exit(2)


def show(label, key, unit, fmt):
    v = [r[key] for r in rows if r.get(key) is not None]
    if not v:
        return
    print(("  %-12s: " + fmt + " %s   (min " + fmt + "  max " + fmt + ")") % (
        label, statistics.median(v), unit, min(v), max(v)))
    if len(v) > 1 and statistics.median(v):
        s = (max(v) - min(v)) / statistics.median(v) * 100
        print("  %-12s  spread %.1f%% %s" % (
            "", s, "(stable)" if s < 10 else "(NOISY — check contention)"))


print()
print("  ---- medians over %d counted rep(s) ----" % len(rows))
print("  (prefill/decode are llama.cpp's own timings, not wall-clock)")
show("prefill", "pre", "tok/s", "%.0f")
show("decode", "dec", "tok/s", "%.1f")
show("TTFT", "ttft", "s", "%.2f")
show("wall time", "wall", "s", "%.2f")

if not cached:
    pn = [r["pn"] for r in rows if r.get("pn")]
    if pn and statistics.median(pn) < 0.5 * ptok:
        print()
        print("  NOTE: processed only ~%d of ~%d prompt tokens — the server still"
              % (statistics.median(pn), ptok))
        print("        served most of it from cache; prefill may understate.")
PYEOF
echo
echo "done — server left untouched and running."
