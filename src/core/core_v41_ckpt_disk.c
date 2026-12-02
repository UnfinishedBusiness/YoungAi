/* core_v41_ckpt_disk.c — V4.1 KV 检查点的磁盘停放(skippy/kv-reuse; 接口与为什么见 core_v41_ckpt.h, 文件格式见 core_v41_ckpt_fmt.h)。
 *
 * 思路取自 pilot4u 的 PR #8(core_v41_ckpt_disk.c), 重写的几处:
 *  - O_DIRECT 写读(macOS 退成 F_NOCACHE; 打不开 O_DIRECT 的文件系统退成普通写 + fdatasync + POSIX_FADV_DONTNEED):
 *    GB10 上专家权重靠页缓存流式供给, 一份 300 MB 的检查点走页缓存写 = 挤掉 300 MB 专家页, 解码随即变慢。
 *  - 先写 <名>.tmp.<pid>, fdatasync 后 rename, 再 fsync 目录: 掉电/崩溃只会留下 tmp(开目录时清掉), 不会留下半份正式文件。
 *  - 头里带模型指纹 + 插件指纹 + 形状 + 头校验和 + token 哈希; 装之前逐个比 token id。
 *  - 会话号只决定"同长时先挑谁"和停放时机, 不挡复用: 精确 token 前缀相同的 KV 就是同一份 KV。
 * 主机内存: 只有一块 8 MiB 的对齐中转区(常驻)+ 取回时一份 token id(n×4 B)。显存不另分: 写从检查点缓冲读, 读直接写进请求态。
 * 线程: 只在 worker 线程里调(与三槽同一个线程), 不加锁。 */
#ifndef DS4_NO_GPU
#include "core_v41_ckpt.h"
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define STAGE (8u << 20)   /* 中转区: 4096 的倍数(O_DIRECT 要求缓冲 / 长度 / 偏移都对齐) */

static struct {
    int on;
    char *dir;
    v41ck_index ix;
    uint64_t model_fp, parks, restores;
    uint8_t *stage;
} D;

uint64_t v41_ckpt_plugin_fp(void) {
    char b[2200];
    snprintf(b, sizeof b, "amp=%s|pt=%s|beta=%.9g", g_ds4_v41_amp_dir ? g_ds4_v41_amp_dir : "",
             g_ds4_v41_pt_dir ? g_ds4_v41_pt_dir : "", (double)g_ds4_v41_amp_scale);
    return v41ck_hash(b, strlen(b));
}

static char *path_of(const char *name) {
    const size_t n = strlen(D.dir) + 1 + strlen(name) + 1;
    char *p = xmalloc(n);
    snprintf(p, n, "%s/%s", D.dir, name);
    return p;
}

/* 打开: direct = 拿到了绕过页缓存的句柄 */
static int open_nocache(const char *path, int flags, bool *direct) {
    *direct = false;
#ifdef O_DIRECT
    int fd = open(path, flags | O_DIRECT, 0644);
    if (fd >= 0) { *direct = true; return fd; }
#endif
    int fd2 = open(path, flags, 0644);
#ifdef F_NOCACHE
    if (fd2 >= 0 && fcntl(fd2, F_NOCACHE, 1) == 0) *direct = true;
#endif
    return fd2;
}
static void drop_cache(int fd) {
#ifdef POSIX_FADV_DONTNEED
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
    (void)fd;
#endif
}

/* ---- 流式写: 字节先进对齐中转区, 满一块写一块; 收尾补零到 4096 ---- */
typedef struct { int fd; size_t fill; uint64_t off; bool ok; } wr;
static void wr_flush(wr *w, bool final) {
    if (!w->ok || !w->fill) return;
    size_t n = w->fill;
    if (final) { const size_t a = (size_t)v41ck_align(n); memset(D.stage + n, 0, a - n); n = a; }
    for (size_t done = 0; done < n; ) {
        const ssize_t r = pwrite(w->fd, D.stage + done, n - done, (off_t)(w->off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { w->ok = false; return; }
        done += (size_t)r;
    }
    w->off += n; w->fill = 0;
}
static void wr_bytes(wr *w, const void *p, uint64_t n) {
    const uint8_t *b = p;
    while (w->ok && n) {
        const size_t take = n < STAGE - w->fill ? (size_t)n : STAGE - w->fill;
        if (b) { memcpy(D.stage + w->fill, b, take); b += take; } else memset(D.stage + w->fill, 0, take);
        w->fill += take; n -= take;
        if (w->fill == STAGE) wr_flush(w, false);
    }
}
static void wr_tensor(wr *w, const ds4_gpu_tensor *t, uint64_t off, uint64_t n) {
    if (n && (!t || off + n > ds4_gpu_tensor_bytes(t))) { w->ok = false; return; }
    while (w->ok && n) {
        const size_t take = n < STAGE - w->fill ? (size_t)n : STAGE - w->fill;
        if (!ds4_gpu_tensor_read(t, off, D.stage + w->fill, take)) { w->ok = false; return; }
        w->fill += take; off += take; n -= take;
        if (w->fill == STAGE) wr_flush(w, false);
    }
}
static void wr_align(wr *w) { const uint64_t pos = w->off + w->fill; wr_bytes(w, NULL, v41ck_align(pos) - pos); }

/* ---- 流式读: 按 4096 对齐整块读进中转区, 再分发 ---- */
typedef struct { int fd; size_t have, pos; uint64_t off, end; bool ok; } rd;
static bool rd_more(rd *r) {
    if (r->off >= r->end) return false;
    const size_t n = r->end - r->off < STAGE ? (size_t)(r->end - r->off) : STAGE;
    for (size_t done = 0; done < n; ) {
        const ssize_t k = pread(r->fd, D.stage + done, n - done, (off_t)(r->off + done));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        done += (size_t)k;
    }
    r->off += n; r->have = n; r->pos = 0;
    return true;
}
static void rd_bytes(rd *r, void *dst, uint64_t n) {
    uint8_t *b = dst;
    while (r->ok && n) {
        if (r->pos == r->have && !rd_more(r)) { r->ok = false; return; }
        const size_t take = n < r->have - r->pos ? (size_t)n : r->have - r->pos;
        if (b) { memcpy(b, D.stage + r->pos, take); b += take; }
        r->pos += take; n -= take;
    }
}
static void rd_tensor(rd *r, ds4_gpu_tensor *t, uint64_t off, uint64_t n) {
    if (n && (!t || off + n > ds4_gpu_tensor_bytes(t))) { r->ok = false; return; }
    while (r->ok && n) {
        if (r->pos == r->have && !rd_more(r)) { r->ok = false; return; }
        const size_t take = n < r->have - r->pos ? (size_t)n : r->have - r->pos;
        if (!ds4_gpu_tensor_write(t, off, D.stage + r->pos, take)) { r->ok = false; return; }
        r->pos += take; off += take; n -= take;
    }
}
static void rd_align(rd *r) { const uint64_t pos = r->off - r->have + r->pos; rd_bytes(r, NULL, v41ck_align(pos) - pos); }

static void entry_drop(int i, bool unlink_file) {
    if (unlink_file) { char *p = path_of(D.ix.e[i].name); unlink(p); free(p); }
    v41ck_index_remove(&D.ix, i);
}

/* 腾出 extra 字节(skip = 不许删的条目); false = 单份就超预算 */
static bool make_room(uint64_t extra, int skip) {
    if (!D.ix.len) return extra <= D.ix.budget;
    int *v = xmalloc((size_t)D.ix.len * sizeof *v);
    const int nv = v41ck_index_victims(&D.ix, extra, skip, v, D.ix.len);
    for (int a = 0; a < nv; a++)   /* 从大下标往小删, 下标才不乱 */
        for (int b = a + 1; b < nv; b++) if (v[b] > v[a]) { const int t = v[a]; v[a] = v[b]; v[b] = t; }
    for (int a = 0; a < nv; a++) {
        fprintf(stderr, "ds4: [v41] 磁盘 KV 预算满, 逐出最久没用的 %s(%.0f MB)\n", D.ix.e[v[a]].name, (double)D.ix.e[v[a]].bytes / 1048576.0);
        entry_drop(v[a], true);
    }
    free(v);
    return nv >= 0;
}

static bool read_header_fd(int fd, v41ck_header *h, char *err, size_t errn) {
    if (pread(fd, D.stage, V41CK_HDR_BYTES, 0) != (ssize_t)V41CK_HDR_BYTES) { snprintf(err, errn, "short header"); return false; }
    return v41ck_header_decode(D.stage, h, err, errn);
}

static void scan_dir(void) {
    DIR *d = opendir(D.dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        const char *name = de->d_name;
        if (strncmp(name, "v41ck_", 6) != 0) continue;
        char *p = path_of(name);
        if (strstr(name, ".tmp.")) { unlink(p); free(p); continue; }   /* 上次写到一半(崩溃 / 掉电)的残片 */
        struct stat st; v41ck_header h; char err[128]; bool direct = false;
        int fd = v41ck_parse_name(name) && stat(p, &st) == 0 && S_ISREG(st.st_mode) ? open_nocache(p, O_RDONLY, &direct) : -1;
        const bool ok = fd >= 0 && read_header_fd(fd, &h, err, sizeof err) && (uint64_t)st.st_size == v41ck_file_bytes(&h);
        if (fd >= 0) close(fd);
        if (ok) {
            v41ck_entry e; memset(&e, 0, sizeof e);
            snprintf(e.name, sizeof e.name, "%s", name);
            e.tok_hash = h.tok_hash; e.sig_hash = h.sig_hash; e.bytes = (uint64_t)st.st_size; e.last_used = (uint64_t)st.st_mtime;   /* LRU 用 mtime: 取回时 futimens 刷新 */
            e.model_fp = h.model_fp; e.plugin_fp = h.plugin_fp; e.n_tok = h.n_tok; e.slot = h.slot;
            memcpy(e.conv, h.conv, sizeof e.conv);
            v41ck_index_put(&D.ix, &e);
        } else if (v41ck_parse_name(name)) {
            fprintf(stderr, "ds4: [v41] 磁盘 KV 文件 %s 认不出(%s), 删掉\n", name, fd >= 0 ? err : "打不开 / 长度不对");
            unlink(p);
        }
        free(p);
    }
    closedir(d);
}

bool v41_ckpt_disk_open(const char *dir, uint64_t budget_mb, uint64_t model_fp, char *err, size_t errn) {
    v41_ckpt_disk_close();
    if (!dir || !dir[0]) { snprintf(err, errn, "empty dir"); return false; }
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) { snprintf(err, errn, "cannot create %s: %s", dir, strerror(errno)); return false; }
    void *stage = NULL;
    if (posix_memalign(&stage, V41CK_ALIGN, STAGE) != 0) { snprintf(err, errn, "no memory for staging"); return false; }
    D.stage = stage;
    D.dir = xmalloc(strlen(dir) + 1); memcpy(D.dir, dir, strlen(dir) + 1);
    D.model_fp = model_fp;
    D.ix.budget = (budget_mb ? budget_mb : 4096) * 1024ull * 1024ull;
    scan_dir();
    make_room(0, -1);   /* 预算改小了: 开门先压回去 */
    D.on = 1;
    fprintf(stderr, "ds4: [v41] 磁盘 KV 检查点 %s: %d 份 %.1f GB / 预算 %.1f GB\n", dir, D.ix.len,
            (double)D.ix.used / 1e9, (double)D.ix.budget / 1e9);
    return true;
}

void v41_ckpt_disk_close(void) {
    v41ck_index_free(&D.ix);
    free(D.dir); free(D.stage);
    memset(&D, 0, sizeof D);
}

bool v41_ckpt_disk_enabled(void) { return D.on != 0; }

void v41_ckpt_disk_stats(int *entries, uint64_t *bytes, uint64_t *parks, uint64_t *restores) {
    if (entries) *entries = D.ix.len;
    if (bytes) *bytes = D.ix.used;
    if (parks) *parks = D.parks;
    if (restores) *restores = D.restores;
}

static void fill_header(v41ck_header *h, const ckpt *k, uint32_t slot) {
    memset(h, 0, sizeof *h);
    h->version = V41CK_VERSION; h->slot = slot; h->n_tok = k->n; h->ctx = g_ds4_v41.ctx;
    h->n_layer = DS4_N_LAYER; h->swa = DS4_N_SWA; h->head_dim = DS4_N_HEAD_DIM; h->vocab = DS4_N_VOCAB;
    h->ckv_row_bytes = DS4_V41_CKV_BYTES; h->idk_row_bytes = DS4_V41_IDXK_BYTES;
    h->mainh_bytes = k->mainh ? k->mainh_bytes : 0; h->mainh_end = k->mainh_end; h->mainh_n = k->mainh_n;
    h->created = (uint64_t)time(NULL); h->model_fp = D.model_fp; h->plugin_fp = v41_ckpt_plugin_fp();
    h->tok_hash = v41ck_hash(k->tok, (size_t)k->n * 4u);
    h->sig_hash = v41ck_sig_hash(k->sig, k->n);
    if (k->sig) for (uint32_t i = 0; i < k->n; i++) if (k->sig[i]) { h->flags |= V41CK_FLAG_IMG; break; }
    v41ck_set_conv(h->conv, k->conv);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        v41ck_layer *L = &h->layer[il];
        L->ng_src = k->ng_src[il]; L->cpend = k->cpend[il]; L->win_from = k->win_from[il];
        L->has_comp = (L->ng_src || L->cpend) ? 1u : 0u;
    }
}

bool v41_ckpt_disk_store(const ckpt *k, uint32_t slot) {
    if (!D.on || !k || !k->valid || !k->n || slot > 2 || DS4_N_LAYER > V41CK_MAX_LAYER) return false;
    const double t0 = now_sec();
    v41ck_header h; fill_header(&h, k, slot);
    const uint64_t fb = v41ck_file_bytes(&h);
    char name[V41CK_NAME_MAX]; v41ck_file_name(name, v41ck_name_hash(&h), h.n_tok, slot);   /* 同 token 不同图 = 不同文件 */
    const int old = v41ck_index_find(&D.ix, name);
    if (old >= 0) v41ck_index_remove(&D.ix, old);   /* 同一份重存: 旧文件马上被 rename 盖掉, 预算只按新的算 */
    if (!make_room(fb, -1)) { fprintf(stderr, "ds4: [v41] 检查点 %.0f MB 超过磁盘 KV 预算, 不停放\n", (double)fb / 1048576.0); return false; }
    char *final = path_of(name), tmpn[V41CK_NAME_MAX + 24];
    snprintf(tmpn, sizeof tmpn, "%s.tmp.%ld", name, (long)getpid());
    char *tmp = path_of(tmpn);
    bool direct = false;
    wr w = { .fd = open_nocache(tmp, O_WRONLY | O_CREAT | O_TRUNC, &direct), .ok = true };
    if (w.fd < 0) { fprintf(stderr, "ds4: [v41] 写不了 %s: %s\n", tmp, strerror(errno)); free(tmp); free(final); return false; }
    uint8_t *hb = xmalloc(V41CK_HDR_BYTES);
    w.ok = v41ck_header_encode(&h, hb);
    wr_bytes(&w, hb, V41CK_HDR_BYTES); free(hb);
    wr_bytes(&w, k->tok, (uint64_t)k->n * 4u);
    wr_bytes(&w, k->sig, (uint64_t)k->n * 8u); wr_align(&w);   /* 图片指纹(sig NULL = 写 0): 取回时逐位比, 并据此恢复 himg */
    const uint64_t rowb = (uint64_t)DS4_N_HEAD_DIM * 4u;
    for (uint32_t il = 0; w.ok && il < DS4_N_LAYER; il++) {   /* 顺序必须与 v41ck_payload_bytes / 取回一致 */
        const v41ck_layer *L = &h.layer[il];
        wr_tensor(&w, k->win[il], 0, (uint64_t)DS4_N_SWA * rowb);
        if (!L->has_comp) continue;
        wr_tensor(&w, k->ckv[il], 0, (uint64_t)L->ng_src * DS4_V41_CKV_BYTES);
        wr_tensor(&w, k->idk[il], 0, (uint64_t)L->ng_src * DS4_V41_IDXK_BYTES);
        wr_tensor(&w, k->cpk[il], 0, (uint64_t)L->cpend * rowb);
        wr_tensor(&w, k->cps[il], 0, (uint64_t)L->cpend * rowb);
    }
    if (h.mainh_bytes) wr_tensor(&w, k->mainh, 0, h.mainh_bytes);
    wr_tensor(&w, k->logits, 0, (uint64_t)DS4_N_VOCAB * 4u);
    wr_flush(&w, true);
    bool ok = w.ok && w.off == fb && fdatasync(w.fd) == 0;
    if (!direct) drop_cache(w.fd);
    close(w.fd);
    if (ok) ok = rename(tmp, final) == 0;
    if (ok) { int dfd = open(D.dir, O_RDONLY); if (dfd >= 0) { (void)fsync(dfd); close(dfd); } }   /* rename 落盘 */
    if (!ok) {
        unlink(tmp);
        fprintf(stderr, "ds4: [v41] 停放检查点 %s 失败(%s), 盘上不留半份\n", name, w.ok ? strerror(errno) : "读显存/写盘出错");
        free(tmp); free(final);
        return false;
    }
    v41ck_entry e; memset(&e, 0, sizeof e);
    snprintf(e.name, sizeof e.name, "%s", name);
    e.tok_hash = h.tok_hash; e.sig_hash = h.sig_hash; e.bytes = fb; e.last_used = h.created; e.model_fp = h.model_fp; e.plugin_fp = h.plugin_fp;
    e.n_tok = h.n_tok; e.slot = slot; memcpy(e.conv, h.conv, sizeof e.conv);
    v41ck_index_put(&D.ix, &e);
    D.parks++;
    if (v41ck_is_shared(e.conv)) {   /* keep only the newest V41CK_SHARED_KEEP shared-prefix checkpoints */
        int v[16];
        const int nv = v41ck_index_shared_excess(&D.ix, V41CK_SHARED_KEEP, v, 16);
        for (int a = 0; a < nv; a++)
            for (int b = a + 1; b < nv; b++) if (v[b] > v[a]) { const int t = v[a]; v[a] = v[b]; v[b] = t; }
        for (int a = 0; a < nv; a++) {
            if (!strcmp(D.ix.e[v[a]].name, name)) continue;
            fprintf(stderr, "ds4: [v41] 共享前缀检查点超过 %d 份, 删掉最久没用的 %s\n", V41CK_SHARED_KEEP, D.ix.e[v[a]].name);
            entry_drop(v[a], true);
        }
    }
    const double dt = now_sec() - t0;
    fprintf(stderr, "ds4: [v41] 停放检查点 槽%u %u token 会话 %s → %s %.1f MB %.2fs (%.1f GB/s%s)\n", slot, k->n, h.conv[0] ? h.conv : "-",
            name, (double)fb / 1048576.0, dt, (double)fb / 1e9 / (dt + 1e-9), direct ? ", 直写" : ", 页缓存写+DONTNEED");
    free(tmp); free(final);
    return true;
}

uint32_t v41_ckpt_disk_probe(const int32_t *prompt, const uint64_t *sig, uint32_t np, const char *conv) {
    if (!D.on) return 0;
    const int i = v41ck_index_best(&D.ix, prompt, sig, np, conv, D.model_fp, v41_ckpt_plugin_fp());
    return i >= 0 ? D.ix.e[i].n_tok : 0;
}

uint32_t v41_ckpt_disk_restore(ds4_v41_state *st, const int32_t *prompt, const uint64_t *sig, uint32_t np, const char *conv) {
    if (!D.on || !st || !prompt || !np) return 0;
    const int i = v41ck_index_best(&D.ix, prompt, sig, np, conv, D.model_fp, v41_ckpt_plugin_fp());
    if (i < 0) return 0;
    const double t0 = now_sec();
    const v41ck_entry e = D.ix.e[i];
    char *p = path_of(e.name), err[128] = "";
    bool direct = false;
    rd r = { .fd = open_nocache(p, O_RDONLY, &direct), .ok = true };
    v41ck_header h;
    bool ok = r.fd >= 0 && read_header_fd(r.fd, &h, err, sizeof err);
    if (ok && (h.n_tok != e.n_tok || h.n_tok > np || h.n_tok > st->ctx || h.ctx != g_ds4_v41.ctx || h.n_layer != DS4_N_LAYER ||
               h.swa != DS4_N_SWA || h.head_dim != DS4_N_HEAD_DIM || h.vocab != DS4_N_VOCAB || h.ckv_row_bytes != DS4_V41_CKV_BYTES ||
               h.idk_row_bytes != DS4_V41_IDXK_BYTES || h.model_fp != D.model_fp || h.plugin_fp != v41_ckpt_plugin_fp() ||
               (h.mainh_bytes && (!st->mainh || h.mainh_bytes != ds4_gpu_tensor_bytes(st->mainh))))) { ok = false; snprintf(err, sizeof err, "header does not fit this model/state"); }
    int32_t *tok = ok ? xmalloc((size_t)h.n_tok * 4u) : NULL;
    uint64_t *fsig = ok ? calloc(h.n_tok, 8u) : NULL;   /* 版本 1 文件没有指纹段 = 全 0 */
    if (ok && !fsig) ok = false;
    if (ok) {
        r.off = V41CK_HDR_BYTES; r.end = v41ck_file_bytes(&h);
        rd_bytes(&r, tok, (uint64_t)h.n_tok * 4u);
        if (h.version >= 2) rd_bytes(&r, fsig, (uint64_t)h.n_tok * 8u);
        rd_align(&r);
        ok = r.ok && memcmp(tok, prompt, (size_t)h.n_tok * 4u) == 0;   /* 哈希只是筛子, 这里逐个比 */
        for (uint32_t t = 0; ok && t < h.n_tok; t++) ok = fsig[t] == (sig ? sig[t] : 0u);   /* 图片指纹逐位比(提示没图 = 全 0) */
        if (!ok) snprintf(err, sizeof err, "token ids / image signatures differ (hash collision or corrupt file)");
    }
    const uint64_t rowb = (uint64_t)DS4_N_HEAD_DIM * 4u;
    for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++) {
        const v41ck_layer *L = &h.layer[il];
        rd_tensor(&r, st->win[il], 0, (uint64_t)DS4_N_SWA * rowb);
        if (L->has_comp) {
            if (!st->comp_kv[il] || (L->cpend && (!st->cpre_kv[il] || !st->cpre_sc[il]))) { ok = false; break; }
            rd_tensor(&r, st->comp_kv[il], 0, (uint64_t)L->ng_src * DS4_V41_CKV_BYTES);
            rd_tensor(&r, st->index_k[il], 0, (uint64_t)L->ng_src * DS4_V41_IDXK_BYTES);
            rd_tensor(&r, st->cpre_kv[il], 0, (uint64_t)L->cpend * rowb);
            rd_tensor(&r, st->cpre_sc[il], 0, (uint64_t)L->cpend * rowb);
        }
        ok = r.ok;
    }
    if (ok && h.mainh_bytes) { rd_tensor(&r, st->mainh, 0, h.mainh_bytes); ok = r.ok; }
    if (ok) { rd_tensor(&r, st->logits, 0, (uint64_t)DS4_N_VOCAB * 4u); ok = r.ok; }   /* 末位 logits 落第 0 行(等长复用从它采) */
    if (ok && !ds4_gpu_synchronize()) ok = false;
    if (r.fd >= 0) { if (ok) { struct timespec ts[2] = {{0, UTIME_NOW}, {0, UTIME_NOW}}; (void)futimens(r.fd, ts); } close(r.fd); }
    free(tok);
    if (!ok) free(fsig);
    if (!ok) {
        fprintf(stderr, "ds4: [v41] 磁盘检查点 %s 取不回(%s), 删掉这份, 这一条冷预填\n", e.name, err[0] ? err : "读盘/写显存出错");
        const int j = v41ck_index_find(&D.ix, e.name);
        if (j >= 0) entry_drop(j, true);
        free(p);
        return 0;
    }
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) { st->ng_src[il] = h.layer[il].ng_src; st->cpend[il] = h.layer[il].cpend; st->win_from[il] = h.layer[il].win_from; }
    if (st->mainh) { st->mainh_end = h.mainh_bytes ? h.mainh_end : -1; st->mainh_n = h.mainh_bytes ? h.mainh_n : 0; }
    memcpy(st->hist, prompt, (size_t)h.n_tok * 4u);    /* engram 哈希回看 3 个 token, 跨检查点边界 */
    for (uint32_t t = 0; t < h.n_tok; t++) st->himg[t] = fsig[t] != 0;   /* 图片位(engram 哈希回看撞到就停), 与内存槽取回同一条规则 */
    free(fsig);
    st->n_past = h.n_tok;
    if (h.n_tok == np) st->last_logit_row = 0;
    const int j = v41ck_index_find(&D.ix, e.name);
    if (j >= 0) D.ix.e[j].last_used = (uint64_t)time(NULL);
    D.restores++;
    const double dt = now_sec() - t0;
    fprintf(stderr, "ds4: [v41] 取回磁盘检查点 %s(槽%u, 会话 %s)%u token %.1f MB %.2fs (%.1f GB/s%s)\n", e.name, h.slot, h.conv[0] ? h.conv : "-",
            h.n_tok, (double)e.bytes / 1048576.0, dt, (double)e.bytes / 1e9 / (dt + 1e-9), direct ? ", 直读" : "");
    free(p);
    return h.n_tok;
}

void v41_ckpt_disk_drop_stale_plugins(void) {
    if (!D.on) return;
    const uint64_t fp = v41_ckpt_plugin_fp();
    int n = 0;
    for (int i = D.ix.len - 1; i >= 0; i--) if (D.ix.e[i].plugin_fp != fp) { entry_drop(i, true); n++; }
    if (n) fprintf(stderr, "ds4: [v41] 切了插件, 删掉 %d 份带着老插件算的磁盘检查点\n", n);
}
#endif /* !DS4_NO_GPU */
