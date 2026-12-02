/* core_v41_ckpt_fmt.c — V4.1 KV 检查点文件格式 / 索引 / LRU / 前缀挑选(纯主机 C, 说明见 core_v41_ckpt_fmt.h)。 */
#include "core_v41_ckpt_fmt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 头内偏移(固定 4096 B 一块; 末 8 字节 = 前 4088 字节的 FNV, 抓截断/写坏的头) */
enum { OFF_MAGIC = 0, OFF_VERSION = 8, OFF_SLOT = 12, OFF_NTOK = 16, OFF_CTX = 20, OFF_NLAYER = 24, OFF_SWA = 28,
       OFF_HDIM = 32, OFF_VOCAB = 36, OFF_CKVROW = 40, OFF_IDKROW = 44, OFF_FLAGS = 48, OFF_MAINHN = 52,
       OFF_MAINHEND = 56, OFF_MAINHB = 64, OFF_CREATED = 72, OFF_MODELFP = 80, OFF_PLUGINFP = 88, OFF_TOKHASH = 96,
       OFF_CONV = 104, OFF_SIGHASH = 168, OFF_LAYERS = 256, LAYER_REC = 16, OFF_HDRHASH = V41CK_HDR_BYTES - 8 };

static void put32(uint8_t *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static void put64(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static uint32_t get32(const uint8_t *p) { uint32_t v = 0; for (int i = 0; i < 4; i++) v |= (uint32_t)p[i] << (8 * i); return v; }
static uint64_t get64(const uint8_t *p) { uint64_t v = 0; for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i); return v; }

uint64_t v41ck_hash_more(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
uint64_t v41ck_hash(const void *p, size_t n) { return v41ck_hash_more(14695981039346656037ull, p, n); }
uint64_t v41ck_align(uint64_t x) { return (x + V41CK_ALIGN - 1) / V41CK_ALIGN * V41CK_ALIGN; }

uint64_t v41ck_tok_bytes(const v41ck_header *h) { return v41ck_align((uint64_t)h->n_tok * (h->version >= 2 ? 12u : 4u)); }

static uint64_t hash_zero_more(uint64_t h, uint64_t n) { for (uint64_t i = 0; i < n; i++) h *= 1099511628211ull; return h; }   /* = hash_more 喂 n 个 0 字节 */
uint64_t v41ck_sig_hash(const uint64_t *sig, uint32_t n) {
    const uint64_t h0 = 14695981039346656037ull;
    return sig ? v41ck_hash_more(h0, sig, (size_t)n * 8u) : hash_zero_more(h0, (uint64_t)n * 8u);
}
uint64_t v41ck_name_hash(const v41ck_header *h) {
    return (h->flags & V41CK_FLAG_IMG) ? v41ck_hash_more(h->tok_hash, &h->sig_hash, sizeof h->sig_hash) : h->tok_hash;
}

uint64_t v41ck_payload_bytes(const v41ck_header *h) {
    const uint64_t rowb = (uint64_t)h->head_dim * 4u;
    uint64_t b = 0;
    for (uint32_t il = 0; il < h->n_layer && il < V41CK_MAX_LAYER; il++) {
        const v41ck_layer *L = &h->layer[il];
        b += (uint64_t)h->swa * rowb;
        if (!L->has_comp) continue;
        b += (uint64_t)L->ng_src * (h->ckv_row_bytes + h->idk_row_bytes);
        b += 2u * (uint64_t)L->cpend * rowb;
    }
    return b + h->mainh_bytes + (uint64_t)h->vocab * 4u;
}

uint64_t v41ck_file_bytes(const v41ck_header *h) {
    return V41CK_HDR_BYTES + v41ck_tok_bytes(h) + v41ck_align(v41ck_payload_bytes(h));
}

void v41ck_set_conv(char out[V41CK_CONV_MAX], const char *conv) {
    memset(out, 0, V41CK_CONV_MAX);
    if (!conv) return;
    for (size_t i = 0; conv[i] && i < V41CK_CONV_MAX - 1; i++) {
        const char c = conv[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                        c == '.' || c == '_' || c == ':' || c == '@' || c == '-';
        out[i] = ok ? c : '_';
    }
}

bool v41ck_header_encode(const v41ck_header *h, uint8_t out[V41CK_HDR_BYTES]) {
    if (!h || h->n_layer > V41CK_MAX_LAYER) return false;
    memset(out, 0, V41CK_HDR_BYTES);
    memcpy(out + OFF_MAGIC, V41CK_MAGIC, 8);
    put32(out + OFF_VERSION, h->version == 1 ? 1u : V41CK_VERSION);   /* 1 只给单测造老文件用 */ put32(out + OFF_SLOT, h->slot); put32(out + OFF_NTOK, h->n_tok);
    put32(out + OFF_CTX, h->ctx); put32(out + OFF_NLAYER, h->n_layer); put32(out + OFF_SWA, h->swa);
    put32(out + OFF_HDIM, h->head_dim); put32(out + OFF_VOCAB, h->vocab); put32(out + OFF_CKVROW, h->ckv_row_bytes);
    put32(out + OFF_IDKROW, h->idk_row_bytes); put32(out + OFF_FLAGS, h->flags); put32(out + OFF_MAINHN, h->mainh_n);
    put64(out + OFF_MAINHEND, (uint64_t)h->mainh_end); put64(out + OFF_MAINHB, h->mainh_bytes);
    put64(out + OFF_CREATED, h->created); put64(out + OFF_MODELFP, h->model_fp); put64(out + OFF_PLUGINFP, h->plugin_fp);
    put64(out + OFF_TOKHASH, h->tok_hash); if (h->version != 1) put64(out + OFF_SIGHASH, h->sig_hash);
    memcpy(out + OFF_CONV, h->conv, V41CK_CONV_MAX);
    out[OFF_CONV + V41CK_CONV_MAX - 1] = 0;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        uint8_t *p = out + OFF_LAYERS + il * LAYER_REC;
        put32(p, h->layer[il].ng_src); put32(p + 4, h->layer[il].cpend);
        put32(p + 8, h->layer[il].win_from); put32(p + 12, h->layer[il].has_comp ? 1u : 0u);
    }
    put64(out + OFF_HDRHASH, v41ck_hash(out, OFF_HDRHASH));
    return true;
}

#define FAIL(...) do { if (err && errn) snprintf(err, errn, __VA_ARGS__); return false; } while (0)
bool v41ck_header_decode(const uint8_t in[V41CK_HDR_BYTES], v41ck_header *h, char *err, size_t errn) {
    memset(h, 0, sizeof *h);
    if (memcmp(in + OFF_MAGIC, V41CK_MAGIC, 8) != 0) FAIL("bad magic");
    if (get64(in + OFF_HDRHASH) != v41ck_hash(in, OFF_HDRHASH)) FAIL("header checksum mismatch");
    h->version = get32(in + OFF_VERSION);
    if (h->version != 1 && h->version != V41CK_VERSION) FAIL("version %u not supported", h->version);
    h->slot = get32(in + OFF_SLOT); h->n_tok = get32(in + OFF_NTOK); h->ctx = get32(in + OFF_CTX);
    h->n_layer = get32(in + OFF_NLAYER); h->swa = get32(in + OFF_SWA); h->head_dim = get32(in + OFF_HDIM);
    h->vocab = get32(in + OFF_VOCAB); h->ckv_row_bytes = get32(in + OFF_CKVROW); h->idk_row_bytes = get32(in + OFF_IDKROW);
    h->flags = get32(in + OFF_FLAGS); h->mainh_n = get32(in + OFF_MAINHN);
    h->mainh_end = (int64_t)get64(in + OFF_MAINHEND); h->mainh_bytes = get64(in + OFF_MAINHB);
    h->created = get64(in + OFF_CREATED); h->model_fp = get64(in + OFF_MODELFP); h->plugin_fp = get64(in + OFF_PLUGINFP);
    h->tok_hash = get64(in + OFF_TOKHASH);
    h->sig_hash = h->version >= 2 ? get64(in + OFF_SIGHASH) : v41ck_sig_hash(NULL, h->n_tok);   /* 版本 1: 没有指纹段 = 全 0 */
    if (h->version < 2 && (h->flags & V41CK_FLAG_IMG)) FAIL("version 1 file claims images");
    memcpy(h->conv, in + OFF_CONV, V41CK_CONV_MAX); h->conv[V41CK_CONV_MAX - 1] = 0;
    if (!h->n_tok || h->n_tok > h->ctx) FAIL("token count %u outside ctx %u", h->n_tok, h->ctx);
    if (!h->n_layer || h->n_layer > V41CK_MAX_LAYER) FAIL("layer count %u", h->n_layer);
    if (!h->swa || h->swa > 65536 || !h->head_dim || h->head_dim > 65536 || !h->vocab || h->vocab > (1u << 24)) FAIL("bad shape");
    if (h->ckv_row_bytes > 65536 || h->idk_row_bytes > 65536) FAIL("bad row bytes");
    if (h->mainh_bytes > (1ull << 32)) FAIL("bad mainh bytes");
    for (uint32_t il = 0; il < h->n_layer; il++) {
        const uint8_t *p = in + OFF_LAYERS + il * LAYER_REC;
        v41ck_layer *L = &h->layer[il];
        L->ng_src = get32(p); L->cpend = get32(p + 4); L->win_from = get32(p + 8); L->has_comp = get32(p + 12);
        if (L->has_comp > 1 || L->ng_src > h->ctx || L->cpend > 4096 || (!L->has_comp && (L->ng_src || L->cpend)))
            FAIL("bad layer %u record", il);
    }
    return true;
}
#undef FAIL

void v41ck_file_name(char out[V41CK_NAME_MAX], uint64_t tok_hash, uint32_t n_tok, uint32_t slot) {
    snprintf(out, V41CK_NAME_MAX, "v41ck_%016llx_%u_%u.kv", (unsigned long long)tok_hash, n_tok, slot);
}

bool v41ck_parse_name(const char *name) {
    unsigned long long h = 0; unsigned n = 0, s = 0; int used = 0;
    if (!name || strncmp(name, "v41ck_", 6) != 0) return false;
    if (sscanf(name, "v41ck_%16llx_%u_%u.kv%n", &h, &n, &s, &used) != 3) return false;
    return name[used] == '\0' && used > 0;
}

/* ---- 索引 ---- */
void v41ck_index_free(v41ck_index *ix) { free(ix->e); memset(ix, 0, sizeof *ix); }

int v41ck_index_find(const v41ck_index *ix, const char *name) {
    for (int i = 0; i < ix->len; i++) if (!strcmp(ix->e[i].name, name)) return i;
    return -1;
}

void v41ck_index_remove(v41ck_index *ix, int i) {
    if (i < 0 || i >= ix->len) return;
    ix->used -= ix->e[i].bytes;
    memmove(&ix->e[i], &ix->e[i + 1], (size_t)(ix->len - i - 1) * sizeof ix->e[0]);
    ix->len--;
}

void v41ck_index_put(v41ck_index *ix, const v41ck_entry *e) {
    const int old = v41ck_index_find(ix, e->name);
    if (old >= 0) v41ck_index_remove(ix, old);
    if (ix->len == ix->cap) {
        const int cap = ix->cap ? ix->cap * 2 : 16;
        v41ck_entry *ne = realloc(ix->e, (size_t)cap * sizeof *ne);
        if (!ne) return;   /* 内存不够: 不进索引 = 这份文件当不存在, 下次扫目录还会认出来 */
        ix->e = ne; ix->cap = cap;
    }
    ix->e[ix->len++] = *e;
    ix->used += e->bytes;
}

bool v41ck_is_shared(const char *conv) { return conv && !strncmp(conv, V41CK_SHARED_PREFIX, strlen(V41CK_SHARED_PREFIX)); }

int v41ck_index_victims(const v41ck_index *ix, uint64_t extra, int skip, int *out, int max) {
    if (extra > ix->budget) return -1;
    uint64_t used = ix->used;
    int n = 0;
    while (used + extra > ix->budget) {
        int best = -1;
        for (int i = 0; i < ix->len; i++) {
            if (i == skip) continue;
            bool taken = false;
            for (int k = 0; k < n; k++) if (out[k] == i) { taken = true; break; }
            if (taken) continue;
            /* Shared-prefix checkpoints (every new session restores them) go last. */
            const bool si = v41ck_is_shared(ix->e[i].conv), sb = best >= 0 && v41ck_is_shared(ix->e[best].conv);
            if (best >= 0 && si != sb) { if (!si) best = i; continue; }
            if (best < 0 || ix->e[i].last_used < ix->e[best].last_used ||
                (ix->e[i].last_used == ix->e[best].last_used && ix->e[i].bytes > ix->e[best].bytes)) best = i;
        }
        if (best < 0 || n == max) return -1;
        out[n++] = best;
        used -= ix->e[best].bytes;
    }
    return n;
}

int v41ck_index_shared_excess(const v41ck_index *ix, int keep, int *out, int max) {
    int n = 0, shared = 0;
    for (int i = 0; i < ix->len; i++) if (v41ck_is_shared(ix->e[i].conv)) shared++;
    while (shared - n > keep && n < max) {
        int oldest = -1;
        for (int i = 0; i < ix->len; i++) {
            if (!v41ck_is_shared(ix->e[i].conv)) continue;
            bool taken = false;
            for (int k = 0; k < n; k++) if (out[k] == i) { taken = true; break; }
            if (taken) continue;
            if (oldest < 0 || ix->e[i].last_used < ix->e[oldest].last_used) oldest = i;
        }
        if (oldest < 0) break;
        out[n++] = oldest;
    }
    return n;
}

static int cmp_n(const void *a, const void *b, const v41ck_index *ix) {
    const uint32_t na = ix->e[*(const int *)a].n_tok, nb = ix->e[*(const int *)b].n_tok;
    return na < nb ? -1 : na > nb;
}

int v41ck_index_best(const v41ck_index *ix, const int32_t *prompt, const uint64_t *sig, uint32_t np, const char *conv,
                     uint64_t model_fp, uint64_t plugin_fp) {
    if (!ix->len || !prompt || !np) return -1;
    int *cand = malloc((size_t)ix->len * sizeof *cand), nc = 0;
    if (!cand) return -1;
    for (int i = 0; i < ix->len; i++) {
        const v41ck_entry *e = &ix->e[i];
        if (e->n_tok && e->n_tok <= np && e->model_fp == model_fp && e->plugin_fp == plugin_fp) cand[nc++] = i;
    }
    for (int i = 1; i < nc; i++)   /* 插入排序按 n 升序(候选通常只有几十个; 不用 qsort_r, 它不可移植) */
        for (int k = i; k > 0 && cmp_n(&cand[k - 1], &cand[k], ix) > 0; k--) { const int t = cand[k]; cand[k] = cand[k - 1]; cand[k - 1] = t; }
    char want[V41CK_CONV_MAX]; v41ck_set_conv(want, conv);
    int best = -1;
    uint64_t h = 14695981039346656037ull, hs = h; uint32_t at = 0;   /* 增量哈希: 已经哈到 prompt[0..at) / sig[0..at) */
    for (int k = 0; k < nc; k++) {
        const v41ck_entry *e = &ix->e[cand[k]];
        h = v41ck_hash_more(h, prompt + at, (size_t)(e->n_tok - at) * 4u);
        hs = sig ? v41ck_hash_more(hs, sig + at, (size_t)(e->n_tok - at) * 8u) : hash_zero_more(hs, (uint64_t)(e->n_tok - at) * 8u);
        at = e->n_tok;
        if (h != e->tok_hash || hs != e->sig_hash) continue;   /* 图片指纹也要逐位相同(同占位 token 不同图) */
        if (best >= 0) {
            const v41ck_entry *b = &ix->e[best];
            const bool same_e = !strcmp(e->conv, want), same_b = !strcmp(b->conv, want);
            if (e->n_tok == b->n_tok && (same_b && !same_e)) continue;
            if (e->n_tok == b->n_tok && same_b == same_e && e->last_used <= b->last_used) continue;
        }
        best = cand[k];   /* 升序扫: 更长的自然覆盖更短的 */
    }
    free(cand);
    return best;
}
