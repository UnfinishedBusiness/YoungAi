/* v41_ckpt_disk_mock_test.c — core_v41_ckpt_disk.c 的往返测(GPU 用主机内存假扮, 不要 CUDA / Metal / 模型)。
 * 不在 Makefile 的通配里, 单独编(macOS 上走 F_NOCACHE, Linux 上走 O_DIRECT):
 *   cc -std=c99 -Wall -Wextra -I. -D_GNU_SOURCE -o /tmp/v41_ckpt_disk_mock_test tests/v41_ckpt_disk_mock_test.c \
 *      src/core/core_v41_ckpt_disk.c src/core/core_v41_ckpt_fmt.c && /tmp/v41_ckpt_disk_mock_test /tmp/v41ck_test_dir
 * 覆盖: 停放 → 关 → 重开(扫目录建索引)→ 探测 → 取回进新状态后逐字节比每块张量与逐层账; 文件 4096 对齐;
 *   token 被改 ⇒ 取回失败并删文件; 头被改 ⇒ 开目录时删; 残留 .tmp 开目录时删; 预算满 LRU 逐出; 插件 / 模型指纹不符不接、切插件删旧。 */
#include "src/core/core_v41_ckpt.h"
#include <dirent.h>
#include <unistd.h>

/* ---- 假 GPU 与引擎全局 ---- */
struct ds4_gpu_tensor { uint8_t *p; uint64_t n; };
uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *t) { return t ? t->n : 0; }
int ds4_gpu_tensor_read(const ds4_gpu_tensor *t, uint64_t off, void *dst, uint64_t n) { if (off + n > t->n) return 0; memcpy(dst, t->p + off, n); return 1; }
int ds4_gpu_tensor_write(ds4_gpu_tensor *t, uint64_t off, const void *src, uint64_t n) { if (off + n > t->n) return 0; memcpy(t->p + off, src, n); return 1; }
int ds4_gpu_synchronize(void) { return 1; }
void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) abort(); return p; }
ds4_shape g_ds4_shape;
ds4_v41_cfg g_ds4_v41;
const char *g_ds4_v41_amp_dir, *g_ds4_v41_pt_dir;
float g_ds4_v41_amp_scale = 1.0f;

static int g_fail, g_pass;
#define CHECK(c) do { if (c) g_pass++; else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

static uint32_t rng = 12345;
static ds4_gpu_tensor *tens(uint64_t n, int fill) {
    ds4_gpu_tensor *t = calloc(1, sizeof *t); t->n = n; t->p = calloc(1, n ? n : 1);
    if (fill) for (uint64_t i = 0; i < n; i++) { rng = rng * 1103515245u + 12345u; t->p[i] = (uint8_t)(rng >> 16); }
    return t;
}
static bool same(const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint64_t n) { return n == 0 || (a && b && !memcmp(a->p, b->p, n)); }

enum { NL = 6, SWA = 8, HD = 16, VOC = 100, CTX = 65536 };
static const uint32_t ratio[NL] = {0, 0, 2, 0, 1, 0};   /* 层 2 压缩比 2, 层 4 压缩比 1, 其余不是源层 */
#define ROWB ((uint64_t)HD * 4)

static void mk_ckpt(ckpt *k, uint32_t n, const char *conv, int32_t tok_seed) {
    memset(k, 0, sizeof *k);
    k->valid = 1; k->n = n; k->tok = xmalloc((size_t)n * 4); k->sig = calloc(n, 8);
    for (uint32_t i = 0; i < n; i++) k->tok[i] = tok_seed + (int32_t)i * 3;
    for (int il = 0; il < NL; il++) {
        k->win[il] = tens((uint64_t)SWA * ROWB, 1); k->win_from[il] = il >= 4 ? n - 5 : 0;
        if (!ratio[il]) continue;
        k->ng_src[il] = n / ratio[il]; k->cpend[il] = n % ratio[il];
        k->ckv[il] = tens((uint64_t)k->ng_src[il] * DS4_V41_CKV_BYTES * 3 / 2, 1);   /* 检查点缓冲按 1.5 倍分: 只写有效份 */
        k->idk[il] = tens((uint64_t)k->ng_src[il] * DS4_V41_IDXK_BYTES, 1);
        k->cpk[il] = tens(2 * ROWB, 1); k->cps[il] = tens(2 * ROWB, 1);
    }
    k->mainh_bytes = 3 * 64 * 4; k->mainh = tens(k->mainh_bytes * 3 / 2, 1); k->mainh_end = n - 1; k->mainh_n = 7;
    k->logits = tens((uint64_t)VOC * 4, 1);
    snprintf(k->conv, sizeof k->conv, "%s", conv);
}

static void mk_state(ds4_v41_state *st) {
    memset(st, 0, sizeof *st);
    st->ctx = CTX;
    for (int il = 0; il < NL; il++) {
        st->win[il] = tens((uint64_t)(SWA + 4) * ROWB, 0);
        if (!ratio[il]) continue;
        st->comp_kv[il] = tens((uint64_t)CTX * DS4_V41_CKV_BYTES, 0); st->index_k[il] = tens((uint64_t)CTX * DS4_V41_IDXK_BYTES, 0);
        st->cpre_kv[il] = tens(4 * ROWB, 0); st->cpre_sc[il] = tens(4 * ROWB, 0);
    }
    st->mainh = tens(3 * 64 * 4, 0); st->logits = tens((uint64_t)4 * VOC * 4, 0);
    st->hist = calloc(CTX, 4); st->himg = calloc(CTX, 1);
}

static int count_files(const char *dir, const char *needle) {
    DIR *d = opendir(dir); int n = 0; struct dirent *de;
    while (d && (de = readdir(d))) if (strstr(de->d_name, needle)) n++;
    if (d) closedir(d);
    return n;
}

static void flip_byte(const char *path, off_t off) {
    FILE *f = fopen(path, "r+b"); if (!f) return;
    fseeko(f, off, SEEK_SET); int c = fgetc(f); fseeko(f, off, SEEK_SET); fputc(c ^ 0x55, f); fclose(f);
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "/tmp/v41ck_mock_test";
    char cmd[512]; snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir); if (system(cmd) != 0) return 2;
    g_ds4_shape.n_layer = NL; g_ds4_shape.n_swa = SWA; g_ds4_shape.n_head_dim = HD; g_ds4_shape.n_vocab = VOC;
    g_ds4_v41.ctx = CTX;
    char err[256];

    /* 1. 停放一份(n 是奇数: 层 2 留 1 行余行), 重开后从索引探到, 取回后逐字节对 */
    CHECK(v41_ckpt_disk_open(dir, 64, 0x77, err, sizeof err));
    ckpt k; mk_ckpt(&k, 5001, "conv-A", 100);
    CHECK(v41_ckpt_disk_store(&k, 1));
    CHECK(count_files(dir, ".kv") == 1 && count_files(dir, ".tmp.") == 0);
    v41_ckpt_disk_close();
    FILE *junk = NULL; { char p[600]; snprintf(p, sizeof p, "%s/v41ck_00_1_1.kv.tmp.999", dir); junk = fopen(p, "w"); if (junk) fclose(junk); }
    CHECK(v41_ckpt_disk_open(dir, 64, 0x77, err, sizeof err));
    CHECK(count_files(dir, ".tmp.") == 0);   /* 残片清掉 */
    int ent = 0; uint64_t bytes = 0; v41_ckpt_disk_stats(&ent, &bytes, NULL, NULL);
    CHECK(ent == 1 && bytes % V41CK_ALIGN == 0);
    int32_t *prompt = xmalloc(6000 * 4); memcpy(prompt, k.tok, 5001 * 4); for (int i = 5001; i < 6000; i++) prompt[i] = -i;
    CHECK(v41_ckpt_disk_probe(prompt, NULL, 6000, "conv-B") == 5001);   /* 别的会话也接(精确前缀) */
    CHECK(v41_ckpt_disk_probe(prompt, NULL, 5000, "conv-A") == 0);      /* 检查点比提示长 */
    ds4_v41_state st; mk_state(&st);
    CHECK(v41_ckpt_disk_restore(&st, prompt, NULL, 6000, "conv-A") == 5001);
    CHECK(st.n_past == 5001 && st.mainh_end == 5000 && st.mainh_n == 7);
    bool ok = true;
    for (int il = 0; il < NL; il++) {
        ok = ok && same(st.win[il], k.win[il], (uint64_t)SWA * ROWB) && st.win_from[il] == k.win_from[il];
        if (!ratio[il]) { ok = ok && st.ng_src[il] == 0 && st.cpend[il] == 0; continue; }
        ok = ok && st.ng_src[il] == k.ng_src[il] && st.cpend[il] == k.cpend[il];
        ok = ok && same(st.comp_kv[il], k.ckv[il], (uint64_t)k.ng_src[il] * DS4_V41_CKV_BYTES);
        ok = ok && same(st.index_k[il], k.idk[il], (uint64_t)k.ng_src[il] * DS4_V41_IDXK_BYTES);
        ok = ok && same(st.cpre_kv[il], k.cpk[il], k.cpend[il] * ROWB) && same(st.cpre_sc[il], k.cps[il], k.cpend[il] * ROWB);
    }
    CHECK(ok);
    CHECK(same(st.mainh, k.mainh, k.mainh_bytes) && same(st.logits, k.logits, (uint64_t)VOC * 4));
    CHECK(!memcmp(st.hist, prompt, 5001 * 4));

    /* 1b. 带图片的检查点(格式 2): 停放 → 同图取回(himg 按指纹恢复)、换图 / 无图只接到图之前(这里没有更短的就 0) */
    { ckpt ki; mk_ckpt(&ki, 5003, "conv-img", 7000);
      for (uint32_t i = 2000; i < 2300; i++) ki.sig[i] = 0xabcdef0123ull;
      CHECK(v41_ckpt_disk_store(&ki, 1));
      uint64_t *psig = calloc(6000, 8), *other = calloc(6000, 8);
      for (int i = 2000; i < 2300; i++) { psig[i] = 0xabcdef0123ull; other[i] = 0x1111ull; }
      int32_t *pi = xmalloc(6000 * 4); memcpy(pi, ki.tok, 5003 * 4); for (int i = 5003; i < 6000; i++) pi[i] = -i;
      CHECK(v41_ckpt_disk_probe(pi, psig, 6000, "conv-img") == 5003);
      CHECK(v41_ckpt_disk_probe(pi, other, 6000, "conv-img") == 0);   /* 同占位 token 不同图: 不接 */
      CHECK(v41_ckpt_disk_probe(pi, NULL, 6000, "conv-img") == 0);    /* 提示没图: 不接 */
      ds4_v41_state si; mk_state(&si); memset(si.himg, 1, CTX);
      CHECK(v41_ckpt_disk_restore(&si, pi, psig, 6000, "conv-img") == 5003);
      bool hok = true; for (int i = 0; i < 5003; i++) hok = hok && si.himg[i] == (i >= 2000 && i < 2300);
      CHECK(hok && same(si.win[2], ki.win[2], (uint64_t)SWA * ROWB));
      ds4_v41_state sj; mk_state(&sj);
      CHECK(v41_ckpt_disk_restore(&sj, pi, other, 6000, "conv-img") == 0 && sj.n_past == 0);
      v41_ckpt_disk_close(); CHECK(v41_ckpt_disk_open(dir, 64, 0x77, err, sizeof err));   /* 重开: 索引里的指纹哈希从头里读回 */
      CHECK(v41_ckpt_disk_probe(pi, psig, 6000, "x") == 5003 && v41_ckpt_disk_probe(pi, other, 6000, "x") == 0);
      free(psig); free(other); free(pi); }

    /* 2. 插件指纹: 换了侧车就不接, drop_stale 删掉 */
    g_ds4_v41_amp_dir = "/new/amp";
    CHECK(v41_ckpt_disk_probe(prompt, NULL, 6000, "conv-A") == 0);
    v41_ckpt_disk_drop_stale_plugins();
    CHECK(count_files(dir, ".kv") == 0);   /* 两份(纯文本 + 带图)都删 */
    g_ds4_v41_amp_dir = NULL;

    /* 3. 改了 token 的文件: 探得到(索引按哈希)、取不回(逐个比), 并被删掉 */
    CHECK(v41_ckpt_disk_store(&k, 1));
    { DIR *d = opendir(dir); struct dirent *de; char p[600] = "";
      while ((de = readdir(d))) if (strstr(de->d_name, ".kv")) snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
      closedir(d); flip_byte(p, V41CK_HDR_BYTES + 40); }
    ds4_v41_state st2; mk_state(&st2);
    CHECK(v41_ckpt_disk_probe(prompt, NULL, 6000, "conv-A") == 5001);
    CHECK(v41_ckpt_disk_restore(&st2, prompt, NULL, 6000, "conv-A") == 0);
    CHECK(count_files(dir, ".kv") == 0 && st2.n_past == 0);

    /* 4. 改了头的文件: 重开目录时认不出就删 */
    CHECK(v41_ckpt_disk_store(&k, 1));
    { DIR *d = opendir(dir); struct dirent *de; char p[600] = "";
      while ((de = readdir(d))) if (strstr(de->d_name, ".kv")) snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
      closedir(d); flip_byte(p, 300); }
    v41_ckpt_disk_close();
    CHECK(v41_ckpt_disk_open(dir, 64, 0x77, err, sizeof err));
    CHECK(count_files(dir, ".kv") == 0);

    /* 5. 模型指纹: 换模型后旧文件不接 */
    CHECK(v41_ckpt_disk_store(&k, 1));
    v41_ckpt_disk_close();
    CHECK(v41_ckpt_disk_open(dir, 64, 0x78, err, sizeof err));
    CHECK(v41_ckpt_disk_probe(prompt, NULL, 6000, "conv-A") == 0);
    v41_ckpt_disk_close();

    /* 6. LRU: 预算只放得下两份, 存第三份逐出最早的 */
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir); if (system(cmd) != 0) return 2;
    CHECK(v41_ckpt_disk_open(dir, 64, 0x77, err, sizeof err));
    v41ck_header h; memset(&h, 0, sizeof h);
    ckpt a, b, c; mk_ckpt(&a, 60000, "A", 1); mk_ckpt(&b, 60000, "B", 2); mk_ckpt(&c, 60000, "C", 3);
    CHECK(v41_ckpt_disk_store(&a, 1)); sleep(1);
    CHECK(v41_ckpt_disk_store(&b, 1)); sleep(1);
    v41_ckpt_disk_stats(&ent, &bytes, NULL, NULL);
    const uint64_t one = bytes / 2;
    printf("one 60k-token mock checkpoint = %.1f MB on disk\n", (double)one / 1048576.0);
    v41_ckpt_disk_close();
    CHECK(v41_ckpt_disk_open(dir, (one * 2 + one / 2) / 1048576 + 1, 0x77, err, sizeof err));   /* 2.5 份的预算 */
    CHECK(v41_ckpt_disk_store(&c, 1));
    CHECK(v41_ckpt_disk_probe(a.tok, NULL, a.n, "A") == 0 && v41_ckpt_disk_probe(b.tok, NULL, b.n, "B") == 60000 && v41_ckpt_disk_probe(c.tok, NULL, c.n, "C") == 60000);
    v41_ckpt_disk_close();
    (void)h;

    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir); if (system(cmd) != 0) return 2;
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
