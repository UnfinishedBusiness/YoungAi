#!/usr/bin/env bash
# skippy-kv-reuse-test.sh — build + gate runbook for branch skippy/kv-reuse on the DGX Spark (GB10). NOT run automatically.
#
# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
# !!  THIS TAKES THE LIVE DEEPSEEK MODEL OFFLINE.  Every Skippy session using the Spark DeepSeek profile will stop    !!
# !!  getting answers from `stop-live` until `restore` finishes (~2 min model load). Only Travis decides when.        !!
# !!  Nothing here touches ~/.local/share/skippy-spark or ~/.local/bin; everything lives under ~/ds4-spike.           !!
# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
#
# 0. On the Mac (copies the branch source; no build there):
#      git -C ~/.Skippy/work/ds4-spike-src/repo archive --prefix=src/ skippy/kv-reuse | ssh spark 'mkdir -p ~/ds4-spike && tar -x -C ~/ds4-spike'
#      scp ~/.Skippy/work/ds4-spike-src/repo/scripts/skippy-kv-reuse-test.sh spark:ds4-spike/
# 1. On the Spark, in order:
#      ./skippy-kv-reuse-test.sh preflight          # read-only: service state, memory, disk, toolchain
#      CONFIRM_STOP=yes ./skippy-kv-reuse-test.sh stop-live   # stops skippy-spark@deepseek (the live model)
#      ./skippy-kv-reuse-test.sh build              # nice -n 19, -j${JOBS:-6}, only while the model is stopped
#      ./skippy-kv-reuse-test.sh unit               # the two standalone C tests (Linux O_DIRECT path)
#      ./skippy-kv-reuse-test.sh gates              # starts the patched server on :8001 and runs G1..G7
#      ./skippy-kv-reuse-test.sh shared             # shared-prefix gates S1..S6 (X-DS4-Shared-Prefix; ~3 min of cold prefill)
#      ./skippy-kv-reuse-test.sh ref                # optional: --no-kv-reuse reference run for the boundary gate
#      ./skippy-kv-reuse-test.sh restore            # stops the patched server, starts skippy-spark@deepseek, waits ready
#    `restore` is safe to run at any time and should be run even if a gate fails.
# Results: ~/ds4-spike/results/<step>.txt and a one-line PASS/FAIL/INFO per gate in ~/ds4-spike/results/summary.txt.
set -uo pipefail

SPIKE="$HOME/ds4-spike"; SRC="$SPIKE/src"; OUT="$SPIKE/results"; LOGS="$SPIKE/logs"; KVDIR="$SPIKE/kv"
PORT="${PORT:-8001}"; LIVE_PORT=8000; UNIT=skippy-spark@deepseek
KV_MB="${KV_MB:-65536}"; JOBS="${JOBS:-6}"
MODELS="$HOME/.local/share/skippy-spark/models"
M="$MODELS/deepseek-d723e7e18f6401a9e5ced546336d0d70ecf45963"
# Same arguments as the live service (ps -C ds4-server -o args=, 2026-12-01) + kv-disk flags + trace, on another port.
SERVER_ARGS=(--cuda -m "$M/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative.gguf"
  --zchain "$M/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative-grrb-code_fit_n15360-engine"
  --engram-dir "$MODELS/deepseek-engram-08c8657f02291e11b6f6b63e0e16014f8e748518"
  --vision-gguf "$M/DeepSeek-V4.1-Flash-1017.vision.gguf"
  --mem-budget-mb 110000 --host 127.0.0.1 --port "$PORT")
KV_ARGS=(--kv-disk-dir "$KVDIR" --kv-disk-space-mb "$KV_MB")
U="http://127.0.0.1:$PORT"
mkdir -p "$OUT" "$LOGS"

say()  { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
gate() { printf '%-28s %-5s %s\n' "$1" "$2" "$3" | tee -a "$OUT/summary.txt"; }
die()  { say "ABORT: $*"; exit 1; }
avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
live_active() { systemctl --user is-active --quiet "$UNIT"; }
any_ds4() { pgrep -x ds4-server >/dev/null; }

cmd_preflight() {
  say "unit $UNIT: $(systemctl --user is-active "$UNIT")"
  pgrep -a -x ds4-server || say "no ds4-server process"
  say "MemAvailable $(avail_mb) MB"; df -h "$HOME" | tail -1
  ls /usr/local/cuda/bin/nvcc >/dev/null && /usr/local/cuda/bin/nvcc --version | tail -1
  [ -d "$SRC" ] || say "WARN: $SRC missing - copy the branch first (step 0)"
  [ -x "$SRC/ds4-server" ] && say "patched binary present: $SRC/ds4-server"
  say "running Skippy turns on the live model will fail while it is stopped: check Cockpit for active DeepSeek sessions first"
}

cmd_stop_live() {
  [ "${CONFIRM_STOP:-}" = yes ] || die "refusing: this stops the LIVE model. Re-run with CONFIRM_STOP=yes after Travis approves."
  say "stopping $UNIT (live DeepSeek)"; systemctl --user stop "$UNIT"
  for _ in $(seq 1 60); do any_ds4 || break; sleep 1; done
  any_ds4 && die "a ds4-server is still running after stop: $(pgrep -a -x ds4-server)"
  say "live model stopped; MemAvailable $(avail_mb) MB"
}

cmd_build() {
  live_active && die "$UNIT is active - building next to the serving model is not allowed (memory). Run stop-live first."
  any_ds4 && die "a ds4-server is running"
  [ "$(avail_mb)" -ge 20000 ] || die "MemAvailable $(avail_mb) MB < 20000"
  cd "$SRC" || die "no $SRC"
  # ds4_cuda.cu is one unity translation unit (108 .inc.cu files): nvcc peak memory is several GB; -j only parallelises the C side.
  say "building ds4-server (CUDA_ARCH=native, -j$JOBS, nice 19)"
  ( export PATH=/usr/local/cuda/bin:$PATH; nice -n 19 make -j"$JOBS" ds4-server CUDA_ARCH=native ) > "$LOGS/build.log" 2>&1 \
    || { tail -40 "$LOGS/build.log"; die "build failed (log $LOGS/build.log)"; }
  ls -l "$SRC/ds4-server"; sha256sum "$SRC/ds4-server" | tee "$OUT/build.txt"
  ( cd "$SRC" && make linecount ) | tee -a "$OUT/build.txt"
}

cmd_unit() {
  cd "$SRC" || die "no $SRC"
  cc -std=c99 -Wall -Wextra -I. -o "$SPIKE/v41_ckpt_fmt_test" tests/v41_ckpt_fmt_test.c src/core/core_v41_ckpt_fmt.c &&
  "$SPIKE/v41_ckpt_fmt_test" | tee "$OUT/unit.txt" && gate unit-format PASS "" || gate unit-format FAIL "see $OUT/unit.txt"
  cc -std=c99 -Wall -Wextra -D_GNU_SOURCE -I. -o "$SPIKE/v41_ckpt_disk_mock_test" tests/v41_ckpt_disk_mock_test.c \
     src/core/core_v41_ckpt_disk.c src/core/core_v41_ckpt_fmt.c &&
  "$SPIKE/v41_ckpt_disk_mock_test" "$SPIKE/mocktest" 2>&1 | tee -a "$OUT/unit.txt" | tail -3
  grep -q ' 0 failed' "$OUT/unit.txt" && grep -q '直写' "$OUT/unit.txt" && gate unit-disk-odirect PASS "" || gate unit-disk-odirect FAIL "see $OUT/unit.txt"
}

# ---- patched server lifecycle ----
SERVER_PID_FILE="$SPIKE/server.pid"
start_patched() {   # $@ = extra args
  live_active && die "$UNIT is active"; any_ds4 && die "a ds4-server is already running"
  [ -x "$SRC/ds4-server" ] || die "build first"
  mkdir -p "$KVDIR" "$SRC/gguf/v41/night/trace"
  local tr="$LOGS/trace.$(date +%s).txt"; echo "$tr" > "$SRC/gguf/v41/night/trace/current"   # kv_reuse_gate.sh reads this
  say "starting patched ds4-server on :$PORT $*"
  ( cd "$SRC" && exec setsid ./ds4-server "${SERVER_ARGS[@]}" "$@" --trace "$tr" ) >> "$LOGS/server.log" 2>&1 &
  echo $! > "$SERVER_PID_FILE"
  for _ in $(seq 1 600); do curl -sf "$U/v1/models" >/dev/null && { pgrep -n -x ds4-server > "$SERVER_PID_FILE"; say "ready ($(avail_mb) MB available)"; return 0; }
    kill -0 "$(cat "$SERVER_PID_FILE")" 2>/dev/null || { tail -30 "$LOGS/server.log"; die "patched server exited during load"; }; sleep 1; done
  die "patched server not ready after 600 s"
}
stop_patched() {   # SIGTERM = graceful: drains, parks KV slots to disk (kv-disk on), exits
  [ -f "$SERVER_PID_FILE" ] || return 0
  local pid; pid=$(cat "$SERVER_PID_FILE")
  if kill -0 "$pid" 2>/dev/null; then
    say "stopping patched server pid $pid (SIGTERM, parks KV)"; kill -TERM "$pid"
    for _ in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && { say "still alive after 120 s, SIGKILL"; kill -KILL "$pid"; }
  fi
  rm -f "$SERVER_PID_FILE"
}

# memory sampler (G6): MemAvailable every 2 s while gates run
start_mem_sampler() { ( while :; do echo "$(date +%s) $(avail_mb)"; sleep 2; done ) > "$OUT/memavail.log" & echo $! > "$SPIKE/memsampler.pid"; }
stop_mem_sampler() { [ -f "$SPIKE/memsampler.pid" ] && kill "$(cat "$SPIKE/memsampler.pid")" 2>/dev/null; rm -f "$SPIKE/memsampler.pid"; }

# ---- request helpers (chat API, temp 0; frequency_penalty 1e-30 = host penalty path: logit fingerprints in trace, speculation off) ----
# chat FILE_WITH_MESSAGES_JSON CONV MAX_TOKENS [exact] -> response JSON on stdout
chat() {
  local msgs="$1" conv="$2" n="$3" mode="${4:-}"
  local extra='{}'; [ "$mode" = exact ] && extra='{"temperature":0,"frequency_penalty":1e-30}'
  jq -n --slurpfile m "$msgs" --argjson n "$n" --argjson x "$extra" \
     '{model:"deepseek-v4-flash", messages:$m[0], max_tokens:$n, stream:false} + $x' |
  curl -s --noproxy '*' --max-time 1800 "$U/v1/chat/completions" -H 'Content-Type: application/json' \
       ${conv:+-H "X-DS4-Conversation: $conv"} -d @-
}
last_req() { curl -s "$U/metrics" | jq -c '.requests[0] | {prompt_tokens, reused, first_token_s, prompt_ms, decode_tok_s, output_tokens, drafts_offered, drafts_accepted}'; }
# corpus FILE TARGET_BYTES GLOB... : concatenates repo text up to TARGET_BYTES (≈ 3.3 bytes/token for code)
corpus() { local f="$1" n="$2"; shift 2; ( cd "$SRC" && cat $(ls $@ 2>/dev/null) ) | head -c "$n" | iconv -c -f utf-8 -t utf-8 > "$f"; }
msgs_sys_user() { jq -n --rawfile s "$1" --arg u "$2" '[{role:"system",content:$s},{role:"user",content:$u}]' > "$3"; }
msgs_append() { jq --arg r "$2" --arg c "$3" '. + [{role:$r, content:$c}]' "$1" > "$4"; }   # in role content out

cmd_gates() {
  : > "$OUT/summary.txt"; start_mem_sampler; trap 'stop_mem_sampler' EXIT
  start_patched "${KV_ARGS[@]}"
  cd "$SRC" || die "no $SRC"

  # G1 existing exactness gate (slot 0/1 + id splice): must still PASS unchanged (raw completions, no boundary involved)
  say "G1 kv_reuse_gate.sh"
  bash gguf-tools/scripts/kv_reuse_gate.sh "$PORT" docs/TECHNICAL.md 12000 48 > "$OUT/g1_kv_reuse_gate.txt" 2>&1
  grep -q '^FAIL' "$OUT/g1_kv_reuse_gate.txt" || ! grep -q '^PASS' "$OUT/g1_kv_reuse_gate.txt" \
    && gate G1-kv_reuse_gate FAIL "$(grep -m1 -E 'FAIL|前提' "$OUT/g1_kv_reuse_gate.txt")" || gate G1-kv_reuse_gate PASS "$(grep -c '^PASS' "$OUT/g1_kv_reuse_gate.txt") PASS lines"

  # G2 boundary retry: A = system(~40k chars) + user Q1; B = same history + user correction WITHOUT A's reply.
  say "G2 boundary retry"
  corpus "$SPIKE/sys_small.txt" 40000 docs/*.md
  msgs_sys_user "$SPIKE/sys_small.txt" "Summarise the KV reuse design in three bullets." "$SPIKE/g2_a.json"
  msgs_append "$SPIKE/g2_a.json" user "Actually, answer in one sentence instead." "$SPIKE/g2_b.json"
  chat "$SPIKE/g2_a.json" g2 32 exact > "$OUT/g2_a.resp.json"; A=$(last_req)
  chat "$SPIKE/g2_b.json" g2 64 exact > "$OUT/g2_b.resp.json"; B=$(last_req)
  echo "A $A"$'\n'"B $B" > "$OUT/g2_boundary.txt"; grep -a '消息边界' "$LOGS/server.log" | tail -3 >> "$OUT/g2_boundary.txt"
  local ap br bp; ap=$(jq -r .prompt_tokens <<<"$A"); br=$(jq -r .reused <<<"$B"); bp=$(jq -r .prompt_tokens <<<"$B")
  # expected: reused = A.prompt - 2 - 16 (boundary) - before this patch B reused 0 (full prefill)
  [ "$br" -ge $((ap - 2 - 16)) ] 2>/dev/null && gate G2-boundary-retry PASS "B reused $br/$bp (A prompt $ap)" \
    || gate G2-boundary-retry FAIL "B reused ${br:-?}/$bp, expected >= $((ap - 18))"
  jq -r '.choices[0].message.content' "$OUT/g2_b.resp.json" > "$OUT/g2_b.text"

  # G3 A->B->A alternation at ~300k tokens with X-DS4-Conversation (disk park/restore). Cold prefills ~5.5 min each.
  say "G3 alternation (~300k tokens each; ~12 min of cold prefill)"
  corpus "$SPIKE/sys_a.txt" "${BIG_BYTES:-1000000}" 'src/core/*.c' 'src/core/*.h'
  corpus "$SPIKE/sys_b.txt" "${BIG_BYTES:-1000000}" 'src/server/*.c' 'src/cuda/*.cu' 'gguf-tools/*/*.c' 'docs/*.md'
  msgs_sys_user "$SPIKE/sys_a.txt" "Name three functions in this code and what they do." "$SPIKE/g3_a1.json"
  msgs_sys_user "$SPIKE/sys_b.txt" "Name three functions in this code and what they do." "$SPIKE/g3_b1.json"
  chat "$SPIKE/g3_a1.json" conv-A 64 > "$OUT/g3_a1.resp.json"; A1=$(last_req)
  chat "$SPIKE/g3_b1.json" conv-B 64 > "$OUT/g3_b1.resp.json"; B1=$(last_req)
  msgs_append "$SPIKE/g3_a1.json" assistant "$(jq -r '.choices[0].message.content' "$OUT/g3_a1.resp.json")" "$SPIKE/g3_a2.tmp"
  msgs_append "$SPIKE/g3_a2.tmp" user "Now name two more." "$SPIKE/g3_a2.json"
  chat "$SPIKE/g3_a2.json" conv-A 512 > "$OUT/g3_a2.resp.json"; A2=$(last_req)   # 512 tokens: also the decode-rate sample (G6)
  msgs_append "$SPIKE/g3_b1.json" assistant "$(jq -r '.choices[0].message.content' "$OUT/g3_b1.resp.json")" "$SPIKE/g3_b2.tmp"
  msgs_append "$SPIKE/g3_b2.tmp" user "Now name two more." "$SPIKE/g3_b2.json"
  chat "$SPIKE/g3_b2.json" conv-B 64 > "$OUT/g3_b2.resp.json"; B2=$(last_req)
  printf 'A1 %s\nB1 %s\nA2 %s\nB2 %s\n' "$A1" "$B1" "$A2" "$B2" > "$OUT/g3_alternation.txt"
  grep -a '停放检查点\|取回磁盘检查点\|磁盘 KV' "$LOGS/server.log" | tail -12 >> "$OUT/g3_alternation.txt"
  for x in A2 B2; do
    local r p t; r=$(jq -r .reused <<<"${!x}"); p=$(jq -r .prompt_tokens <<<"${!x}"); t=$(jq -r .first_token_s <<<"${!x}")
    awk -v r="$r" -v p="$p" -v t="$t" 'BEGIN{exit !(r >= 0.98*p - 600 && t < 10)}' \
      && gate "G3-alternation-$x" PASS "reused $r/$p ttft ${t}s (cold was ~330 s)" || gate "G3-alternation-$x" FAIL "reused $r/$p ttft ${t}s"
  done
  du -sh "$KVDIR" | tee -a "$OUT/g3_alternation.txt"

  # G4 no-header fallback: same alternation without X-DS4-Conversation (parks when no RAM slot matches, longest-prefix restore)
  say "G4 no-header fallback"
  msgs_append "$SPIKE/g3_a2.json" assistant "$(jq -r '.choices[0].message.content' "$OUT/g3_a2.resp.json")" "$SPIKE/g4_a.tmp"
  msgs_append "$SPIKE/g4_a.tmp" user "One more, briefly." "$SPIKE/g4_a.json"
  chat "$SPIKE/g4_a.json" "" 32 > /dev/null; G4=$(last_req); echo "G4 $G4" > "$OUT/g4_noheader.txt"
  awk -v r="$(jq -r .reused <<<"$G4")" -v t="$(jq -r .first_token_s <<<"$G4")" 'BEGIN{exit !(r > 0 && t < 10)}' \
    && gate G4-no-header PASS "$G4" || gate G4-no-header FAIL "$G4"

  # G5 restart recovery: SIGTERM parks the slots, reload (~2 min), continue conv-A
  say "G5 restart recovery"
  stop_patched; grep -a '关服前\|停放检查点' "$LOGS/server.log" | tail -4 > "$OUT/g5_restart.txt"
  start_patched "${KV_ARGS[@]}"
  msgs_append "$SPIKE/g4_a.json" user "And finally, which file is largest?" "$SPIKE/g5_a.json"
  chat "$SPIKE/g5_a.json" conv-A 32 > /dev/null; G5=$(last_req); echo "G5 $G5" >> "$OUT/g5_restart.txt"
  awk -v r="$(jq -r .reused <<<"$G5")" -v p="$(jq -r .prompt_tokens <<<"$G5")" -v t="$(jq -r .first_token_s <<<"$G5")" 'BEGIN{exit !(r >= 0.98*p - 600 && t < 15)}' \
    && gate G5-restart-recovery PASS "$G5" || gate G5-restart-recovery FAIL "$G5"

  # G6 memory: MemAvailable floor across all gates + refused checkpoint saves
  stop_mem_sampler
  local minm; minm=$(awk 'NR==1||$2<m{m=$2} END{print m}' "$OUT/memavail.log")
  local refused; refused=$(grep -a -c '内存余量只剩' "$LOGS/server.log")
  [ "${minm:-0}" -ge 2048 ] && gate G6-mem-floor PASS "min MemAvailable ${minm} MB; refused saves $refused" \
    || gate G6-mem-floor FAIL "min MemAvailable ${minm} MB (< 2048); refused saves $refused"

  # G7 decode rate + draft acceptance on A2 (512 tokens at ~300k context), live baseline 38-42 tok/s, acceptance ~0.85
  local dt off acc; dt=$(jq -r .decode_tok_s <<<"$A2"); off=$(jq -r .drafts_offered <<<"$A2"); acc=$(jq -r .drafts_accepted <<<"$A2")
  awk -v d="$dt" -v o="$off" -v a="$acc" 'BEGIN{exit !(d >= 36 && (o == 0 || a/o >= 0.75))}' \
    && gate G7-decode-rate PASS "decode ${dt} tok/s, drafts ${acc}/${off}" || gate G7-decode-rate FAIL "decode ${dt} tok/s, drafts ${acc}/${off} (baseline 38-42, ~0.85)"

  # Boundary overhead on short appended turns (informational): prompt_ms of B in G2 vs a same-size RAM-slot turn
  gate INFO-boundary-cost INFO "G2 B prompt_ms $(jq -r .prompt_ms <<<"$B"), A2 prompt_ms $(jq -r .prompt_ms <<<"$A2")"
  say "gates done; leaving the patched server running for ref/inspection. Run 'restore' to bring the live model back."
  cat "$OUT/summary.txt"
}

# ---- shared-prefix gates (skippy/shared-prefix, X-DS4-Shared-Prefix) ----
# Skippy's shape: system A (shared harness text, ~45k tokens) + tools + system B (per session) + user.
# chat_shared FILE_WITH_MESSAGES_JSON CONV MAX_TOKENS [noheader]
chat_shared() {
  local msgs="$1" conv="$2" n="$3" mode="${4:-}"
  local hdr=(-H 'Content-Type: application/json')
  [ -n "$conv" ] && hdr+=(-H "X-DS4-Conversation: $conv")
  [ "$mode" = noheader ] || hdr+=(-H 'X-DS4-Shared-Prefix: 1')
  jq -n --slurpfile m "$msgs" --slurpfile t "$SPIKE/tools.json" --argjson n "$n" \
     '{model:"deepseek-v4-flash", messages:$m[0], tools:$t[0], max_tokens:$n, stream:false, temperature:0}' |
  curl -s --noproxy '*' --max-time 1800 "$U/v1/chat/completions" "${hdr[@]}" -d @-
}
msgs_shared() { jq -n --rawfile a "$1" --arg b "$2" --arg u "$3" '[{role:"system",content:$a},{role:"system",content:$b},{role:"user",content:$u}]' > "$4"; }
shared_b() { grep -a 'shared prefix ends at token' "$LOGS/server.log" | tail -1 | sed -E 's/.*token ([0-9]+) of.*/\1/'; }

cmd_shared() {
  : > "$OUT/summary.txt"; start_mem_sampler; trap 'stop_mem_sampler' EXIT
  if any_ds4; then   # reuse a running patched server (wait for it to finish loading)
    pgrep -n -x ds4-server > "$SERVER_PID_FILE"
    for _ in $(seq 1 600); do curl -sf "$U/v1/models" >/dev/null && break; sleep 1; done
    curl -sf "$U/v1/models" >/dev/null || die "running ds4-server is not answering on :$PORT"
  else start_patched "${KV_ARGS[@]}"; fi
  cd "$SRC" || die "no $SRC"
  corpus "$SPIKE/shared_a.txt" "${SHARED_BYTES:-160000}" docs/*.md README.md
  jq -n '[range(0;24) | {type:"function", function:{name:("Tool" + (.|tostring)), description:("Fixture tool number " + (.|tostring) + ". Reads, writes or lists things in the fixture workspace and returns JSON."),
    parameters:{type:"object", properties:{path:{type:"string", description:"Absolute path"}, mode:{type:"string", enum:["read","write","list"]}, limit:{type:"integer"}}, required:["path"]}}}]' > "$SPIKE/tools.json"

  say "S1 first session (cold, saves + parks the shared prefix)"
  msgs_shared "$SPIKE/shared_a.txt" "## Session Projects\nSession one works on the server." "Name one file mentioned above." "$SPIKE/s1.json"
  chat_shared "$SPIKE/s1.json" sess-1 32 > "$OUT/s1.resp.json"; S1=$(last_req); local b1; b1=$(shared_b)
  grep -a '共享前缀' "$LOGS/server.log" | tail -3 > "$OUT/s_shared.txt"; echo "S1 $S1 boundary $b1" >> "$OUT/s_shared.txt"
  grep -aq '共享前缀.*停放槽 2\|停放检查点 槽2.*shared-' "$LOGS/server.log" && [ -n "$b1" ] \
    && gate S1-shared-saved PASS "boundary $b1 of $(jq -r .prompt_tokens <<<"$S1"); prompt_ms $(jq -r .prompt_ms <<<"$S1")" \
    || gate S1-shared-saved FAIL "no shared park line (boundary '${b1}')"

  say "S2 second session, different Part B: restores the shared prefix"
  msgs_shared "$SPIKE/shared_a.txt" "## Session Projects\nSession two works on the website, a different project entirely." "Name a different file." "$SPIKE/s2.json"
  chat_shared "$SPIKE/s2.json" sess-2 32 > "$OUT/s2.resp.json"; S2=$(last_req); echo "S2 $S2" >> "$OUT/s_shared.txt"
  local r2 t2; r2=$(jq -r .reused <<<"$S2"); t2=$(jq -r .first_token_s <<<"$S2")
  awk -v r="$r2" -v b="$b1" -v t="$t2" 'BEGIN{exit !(r >= b && t < 15)}' \
    && gate S2-new-session-reuse PASS "reused $r2 (shared $b1) ttft ${t2}s vs S1 $(jq -r .first_token_s <<<"$S1")s" \
    || gate S2-new-session-reuse FAIL "reused $r2 (shared $b1) ttft ${t2}s"
  jq -e '.choices[0].message.content // .choices[0].message.tool_calls' "$OUT/s2.resp.json" >/dev/null \
    && gate S2-answer PASS "$(jq -r '.choices[0].message.content' "$OUT/s2.resp.json" | head -c 80)" || gate S2-answer FAIL "no content"

  say "S3 session one returns (its own parked checkpoint)"
  msgs_append "$SPIKE/s1.json" assistant "$(jq -r '.choices[0].message.content' "$OUT/s1.resp.json")" "$SPIKE/s1b.tmp"
  msgs_append "$SPIKE/s1b.tmp" user "And another one?" "$SPIKE/s1b.json"
  chat_shared "$SPIKE/s1b.json" sess-1 16 > /dev/null; S3=$(last_req); echo "S3 $S3" >> "$OUT/s_shared.txt"
  awk -v r="$(jq -r .reused <<<"$S3")" -v p="$(jq -r .prompt_tokens <<<"$S3")" 'BEGIN{exit !(r >= p - 64)}' \
    && gate S3-session-return PASS "$S3" || gate S3-session-return FAIL "$S3"

  say "S4 restart: a new session restores the shared prefix from disk"
  stop_patched; start_patched "${KV_ARGS[@]}"
  msgs_shared "$SPIKE/shared_a.txt" "## Session Projects\nSession three, after a restart." "Name a third file." "$SPIKE/s4.json"
  chat_shared "$SPIKE/s4.json" sess-3 16 > /dev/null; S4=$(last_req); echo "S4 $S4" >> "$OUT/s_shared.txt"
  grep -a '取回磁盘检查点.*shared-' "$LOGS/server.log" | tail -1 >> "$OUT/s_shared.txt"
  awk -v r="$(jq -r .reused <<<"$S4")" -v b="$b1" 'BEGIN{exit !(r >= b)}' \
    && gate S4-restart-shared PASS "$S4" || gate S4-restart-shared FAIL "$S4"

  say "S5 two system messages without the header: official order, still answers"
  msgs_shared "$SPIKE/shared_a.txt" "## Session Projects\nNo header." "Name a file." "$SPIKE/s5.json"
  chat_shared "$SPIKE/s5.json" sess-5 16 noheader > "$OUT/s5.resp.json"; S5=$(last_req); echo "S5 $S5" >> "$OUT/s_shared.txt"
  jq -e '.choices[0]' "$OUT/s5.resp.json" >/dev/null && gate S5-no-header PASS "$S5" || gate S5-no-header FAIL "$(head -c 200 "$OUT/s5.resp.json")"

  stop_mem_sampler
  local minm; minm=$(awk 'NR==1||$2<m{m=$2} END{print m}' "$OUT/memavail.log")
  [ "${minm:-0}" -ge 2048 ] && gate S6-mem-floor PASS "min MemAvailable ${minm} MB" || gate S6-mem-floor FAIL "min MemAvailable ${minm} MB"
  ls -la "$KVDIR" | grep -c shared >/dev/null; du -sh "$KVDIR" | tee -a "$OUT/s_shared.txt"
  say "shared gates done; patched server left running. Run 'restore' to bring the live model back."
  cat "$OUT/summary.txt"
}

# Optional: same G2 retry request on a --no-kv-reuse server = cold reference. Reuse is not bit-identical to cold by design
# (different chunk / replay boundaries, same caveat as the existing slot-1 path); report where the outputs first diverge.
cmd_ref() {
  stop_patched; start_patched --no-kv-reuse
  chat "$SPIKE/g2_a.json" ref 32 exact > /dev/null
  chat "$SPIKE/g2_b.json" ref 64 exact > "$OUT/ref_b.resp.json"
  jq -r '.choices[0].message.content' "$OUT/ref_b.resp.json" > "$OUT/ref_b.text"
  if cmp -s "$OUT/g2_b.text" "$OUT/ref_b.text"; then gate REF-boundary-vs-cold PASS "identical 64-token output"
  else gate REF-boundary-vs-cold INFO "first byte difference at $(cmp "$OUT/g2_b.text" "$OUT/ref_b.text" | awk '{print $5}') (inspect g2_b.text vs ref_b.text)"; fi
  stop_patched
}

cmd_restore() {
  stop_patched; stop_mem_sampler
  any_ds4 && die "a ds4-server is still running: $(pgrep -a -x ds4-server) - stop it before restoring"
  say "starting $UNIT (live DeepSeek)"; systemctl --user start "$UNIT"
  for _ in $(seq 1 900); do curl -sf "http://127.0.0.1:$LIVE_PORT/v1/models" >/dev/null && break; sleep 1; done
  curl -sf "http://127.0.0.1:$LIVE_PORT/v1/models" >/dev/null || die "live model not ready after 900 s - check: journalctl --user -u $UNIT"
  curl -s "http://127.0.0.1:$LIVE_PORT/metrics" | jq -c .engine
  say "live model restored ($(systemctl --user is-active "$UNIT")); MemAvailable $(avail_mb) MB"
}

case "${1:-}" in
  preflight) cmd_preflight ;; stop-live) cmd_stop_live ;; build) cmd_build ;; unit) cmd_unit ;;
  gates) cmd_gates ;; shared) cmd_shared ;; ref) cmd_ref ;; restore) cmd_restore ;;
  *) sed -n '2,27p' "$0"; exit 2 ;;
esac
