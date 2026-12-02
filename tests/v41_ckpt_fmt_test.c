/* v41_ckpt_fmt_test.c — core_v41_ckpt_fmt.c 的单测(纯主机, 不要 GPU / 模型)。
 * 不在 Makefile 的通配里(tests/t_*.c / server_tests_*.c), 单独编:
 *   cc -std=c99 -Wall -Wextra -I. -o /tmp/v41_ckpt_fmt_test tests/v41_ckpt_fmt_test.c src/core/core_v41_ckpt_fmt.c && /tmp/v41_ckpt_fmt_test
 * 覆盖: 头编解码往返 / 校验和 / 逐项范围检查、字节账(与 V4.1 Flash 真形状 350k 位实测 318.4 MiB 对账)、文件名、会话号清洗、
 * 索引替换与字节计数、LRU 牺牲品、按 token 前缀挑最长候选(指纹 / 会话 / 哈希碰不上 / 比提示长)。 */
#include "src/core/core_v41_ckpt_fmt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail, g_pass;
#define CHECK(c) do { if (c) g_pass++; else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

/* V4.1 Flash 1017 的真形状(GGUF 元数据): 40 层, 窗口 128, 头维 512, 词表 129280; kv 源层 2/8/14 压缩比 2, 20 压缩比 1 */
static v41ck_header flash_header(uint32_t n_tok) {
    v41ck_header h; memset(&h, 0, sizeof h);
    h.version = V41CK_VERSION; h.slot = 1; h.n_tok = n_tok; h.ctx = 1048576;
    h.n_layer = 40; h.swa = 128; h.head_dim = 512; h.vocab = 129280; h.ckv_row_bytes = 288; h.idk_row_bytes = 72;
    h.mainh_bytes = 128ull * 3 * 5120 * 4; h.mainh_end = n_tok - 1; h.mainh_n = 128;
    h.created = 1796181793; h.model_fp = 0x1111; h.plugin_fp = 0x2222; h.tok_hash = 0xabcdef;
    v41ck_set_conv(h.conv, "sn-mviirgu5-5l9uq8");
    const uint32_t src[4] = {2, 8, 14, 20}, ratio[4] = {2, 2, 2, 1};
    for (int i = 0; i < 4; i++) {
        v41ck_layer *L = &h.layer[src[i]];
        L->has_comp = 1; L->ng_src = n_tok / ratio[i]; L->cpend = n_tok % ratio[i];
    }
    for (uint32_t il = 0; il < h.n_layer; il++) h.layer[il].win_from = il >= 20 ? n_tok - 140 : 0;
    return h;
}

static void test_header(void) {
    v41ck_header h = flash_header(350035), d;
    uint8_t buf[V41CK_HDR_BYTES]; char err[128];
    CHECK(v41ck_header_encode(&h, buf));
    CHECK(v41ck_header_decode(buf, &d, err, sizeof err));
    CHECK(memcmp(&h, &d, sizeof h) == 0);
    CHECK(!strcmp(d.conv, "sn-mviirgu5-5l9uq8"));
    uint8_t bad[V41CK_HDR_BYTES];
    memcpy(bad, buf, sizeof bad); bad[0] = 'X';
    CHECK(!v41ck_header_decode(bad, &d, err, sizeof err));
    memcpy(bad, buf, sizeof bad); bad[300] ^= 1;   /* 层表里一个字节翻了: 校验和要抓到 */
    CHECK(!v41ck_header_decode(bad, &d, err, sizeof err) && strstr(err, "checksum"));
    v41ck_header h2 = h; h2.n_tok = h2.ctx + 1;   /* 范围检查(校验和重算过也要拒) */
    CHECK(v41ck_header_encode(&h2, buf) && !v41ck_header_decode(buf, &d, err, sizeof err));
    h2 = h; h2.layer[2].has_comp = 0;   /* 不是源层却带组数 */
    CHECK(v41ck_header_encode(&h2, buf) && !v41ck_header_decode(buf, &d, err, sizeof err));
    h2 = h; h2.n_layer = V41CK_MAX_LAYER + 1;
    CHECK(!v41ck_header_encode(&h2, buf));
}

static void test_sizes(void) {
    v41ck_header h = flash_header(350035);
    const uint64_t p = v41ck_payload_bytes(&h);
    /* 引擎日志: "KV 复用 350035/350174 token(解码结束的检查点 318.4 MB)" —— 那个数是 MiB, 且 GPU 检查点同样是这几样 */
    const double mib = (double)p / 1048576.0;
    printf("payload at 350035 tokens: %.1f MiB (engine log 318.4)\n", mib);
    CHECK(mib > 318.0 && mib < 319.0);
    CHECK(v41ck_file_bytes(&h) % V41CK_ALIGN == 0);
    CHECK(v41ck_file_bytes(&h) >= V41CK_HDR_BYTES + 350035ull * 12 + p);
    CHECK(v41ck_tok_bytes(&h) == v41ck_align(350035ull * 12));   /* 版本 2: token 4 B + 图片指纹 8 B */
    CHECK(v41ck_align(0) == 0 && v41ck_align(1) == 4096 && v41ck_align(4096) == 4096 && v41ck_align(4097) == 8192);
}

static void test_names_conv(void) {
    char name[V41CK_NAME_MAX];
    v41ck_file_name(name, 0x0123456789abcdefull, 350035, 2);
    CHECK(!strcmp(name, "v41ck_0123456789abcdef_350035_2.kv"));
    CHECK(v41ck_parse_name(name));
    CHECK(!v41ck_parse_name("v41ck_0123456789abcdef_350035_2.kv.tmp.123"));
    CHECK(!v41ck_parse_name("other.kv"));
    char c[V41CK_CONV_MAX];
    v41ck_set_conv(c, "a b/c\"d"); CHECK(!strcmp(c, "a_b_c_d"));
    char longc[200]; memset(longc, 'x', sizeof longc - 1); longc[199] = 0;
    v41ck_set_conv(c, longc); CHECK(strlen(c) == V41CK_CONV_MAX - 1);
    v41ck_set_conv(c, NULL); CHECK(c[0] == 0);
}

static v41ck_entry mk(const char *name, const int32_t *toks, uint32_t n, uint64_t bytes, uint64_t last, const char *conv) {
    v41ck_entry e; memset(&e, 0, sizeof e);
    snprintf(e.name, sizeof e.name, "%s", name);
    e.tok_hash = v41ck_hash(toks, (size_t)n * 4); e.sig_hash = v41ck_sig_hash(NULL, n); e.n_tok = n; e.bytes = bytes; e.last_used = last;
    e.model_fp = 1; e.plugin_fp = 2; v41ck_set_conv(e.conv, conv);
    return e;
}

static void test_index(void) {
    enum { N = 5000 };
    int32_t *a = malloc(N * 4), *b = malloc(N * 4);
    for (int i = 0; i < N; i++) { a[i] = i * 7 + 1; b[i] = i < 3000 ? a[i] : -i; }   /* b 与 a 共享前 3000 个 */
    v41ck_index ix; memset(&ix, 0, sizeof ix); ix.budget = 1000;
    v41ck_entry e1 = mk("a1000", a, 1000, 100, 10, "A"), e2 = mk("a4000", a, 4000, 400, 20, "A"),
                e3 = mk("b4500", b, 4500, 300, 30, "B"), e4 = mk("a2000B", a, 2000, 100, 40, "B");
    v41ck_index_put(&ix, &e1); v41ck_index_put(&ix, &e2); v41ck_index_put(&ix, &e3); v41ck_index_put(&ix, &e4);
    CHECK(ix.len == 4 && ix.used == 900);
    v41ck_entry e2b = e2; e2b.bytes = 450; v41ck_index_put(&ix, &e2b);   /* 同名替换, 字节重算 */
    CHECK(ix.len == 4 && ix.used == 950);
    /* 前缀挑选 */
    int k = v41ck_index_best(&ix, a, NULL, N, "A", 1, 2); CHECK(k >= 0 && !strcmp(ix.e[k].name, "a4000"));
    k = v41ck_index_best(&ix, a, NULL, 3999, "A", 1, 2);  CHECK(k >= 0 && !strcmp(ix.e[k].name, "a2000B"));   /* 4000 比提示长 */
    k = v41ck_index_best(&ix, b, NULL, N, "A", 1, 2);     CHECK(k >= 0 && !strcmp(ix.e[k].name, "b4500"));    /* 别的会话的也接(精确前缀) */
    k = v41ck_index_best(&ix, a, NULL, N, "A", 9, 2);     CHECK(k == -1);                                     /* 模型指纹不对 */
    k = v41ck_index_best(&ix, a, NULL, N, "A", 1, 9);     CHECK(k == -1);                                     /* 插件指纹不对 */
    int32_t *c = malloc(N * 4); memcpy(c, a, N * 4); c[500] = 42;
    k = v41ck_index_best(&ix, c, NULL, N, "A", 1, 2);     CHECK(k == -1);                                     /* 第 500 位就分叉 */
    /* 同长: 本会话优先 */
    v41ck_entry e5 = mk("a2000A", a, 2000, 10, 5, "A"); v41ck_index_put(&ix, &e5);
    int32_t short_p[2000]; memcpy(short_p, a, sizeof short_p);
    k = v41ck_index_best(&ix, short_p, NULL, 2000, "A", 1, 2); CHECK(k >= 0 && !strcmp(ix.e[k].name, "a2000A"));
    k = v41ck_index_best(&ix, short_p, NULL, 2000, "B", 1, 2); CHECK(k >= 0 && !strcmp(ix.e[k].name, "a2000B"));
    k = v41ck_index_best(&ix, short_p, NULL, 2000, "C", 1, 2); CHECK(k >= 0 && !strcmp(ix.e[k].name, "a2000B"));   /* 都不是本会话: 取最近用的 */
    /* LRU: 用了 960 / 1000, 再放 300 要腾 260 —— 先删最旧的 a2000A(5, 10 B), 再 a1000(10, 100 B), 再 a4000(20, 450 B) */
    int out[8];
    int nv = v41ck_index_victims(&ix, 300, -1, out, 8);
    CHECK(nv == 3 && !strcmp(ix.e[out[0]].name, "a2000A") && !strcmp(ix.e[out[1]].name, "a1000") && !strcmp(ix.e[out[2]].name, "a4000"));
    const int skip = v41ck_index_find(&ix, "a1000");
    nv = v41ck_index_victims(&ix, 300, skip, out, 8);   /* 不许删 a1000(比如正要装它) */
    CHECK(nv == 2 && !strcmp(ix.e[out[0]].name, "a2000A") && !strcmp(ix.e[out[1]].name, "a4000"));
    CHECK(v41ck_index_victims(&ix, 1001, -1, out, 8) == -1);   /* 单份就超预算 */
    CHECK(v41ck_index_victims(&ix, 40, -1, out, 8) == 0);      /* 放得下, 不删 */
    /* 删除维持字节账 */
    while (ix.len) v41ck_index_remove(&ix, ix.len - 1);
    CHECK(ix.used == 0);
    v41ck_index_free(&ix); free(a); free(b); free(c);
}

/* 图片指纹(格式版本 2): 头带 sig_hash、token 段长 12n、版本 1 当全 0 读; 索引要 token 与指纹都是精确前缀, NULL = 全 0 */
static void test_sig(void) {
    enum { N = 3000 };
    uint64_t *zero = calloc(N, 8), *img = calloc(N, 8), *img2 = calloc(N, 8);
    for (int i = 1000; i < 1200; i++) { img[i] = 0xfeedfaceull; img2[i] = 0xdeadbeefull; }   /* 位置 1000..1199 是一张图 */
    CHECK(v41ck_sig_hash(NULL, N) == v41ck_sig_hash(zero, N));                              /* NULL ≡ 全 0 */
    CHECK(v41ck_sig_hash(img, N) != v41ck_sig_hash(zero, N) && v41ck_sig_hash(img, N) != v41ck_sig_hash(img2, N));
    v41ck_header h = flash_header(N), d; uint8_t buf[V41CK_HDR_BYTES]; char err[128];
    h.sig_hash = v41ck_sig_hash(img, N); h.flags = V41CK_FLAG_IMG;
    CHECK(v41ck_header_encode(&h, buf) && v41ck_header_decode(buf, &d, err, sizeof err) && d.sig_hash == h.sig_hash && d.flags == V41CK_FLAG_IMG);
    CHECK(v41ck_tok_bytes(&d) == v41ck_align((uint64_t)N * 12));
    buf[168] ^= 1; CHECK(!v41ck_header_decode(buf, &d, err, sizeof err));                 /* 指纹哈希被改: 头校验和抓到 */
    CHECK(v41ck_name_hash(&h) != h.tok_hash);                                             /* 同 token 不同图 = 不同文件名 */
    v41ck_header t = h; t.flags = 0; t.sig_hash = v41ck_sig_hash(NULL, N); CHECK(v41ck_name_hash(&t) == t.tok_hash);   /* 无图沿用老名字 */
    v41ck_header o = flash_header(N); o.version = 1;                                      /* 版本 1(无指纹段)仍可读, 当全 0 */
    CHECK(v41ck_header_encode(&o, buf) && v41ck_header_decode(buf, &d, err, sizeof err));
    CHECK(d.version == 1 && d.sig_hash == v41ck_sig_hash(NULL, N) && v41ck_tok_bytes(&d) == v41ck_align((uint64_t)N * 4));
    o.flags = V41CK_FLAG_IMG; CHECK(v41ck_header_encode(&o, buf) && !v41ck_header_decode(buf, &d, err, sizeof err));   /* 版本 1 不可能带图 */
    o = flash_header(N); o.version = 3; CHECK(v41ck_header_encode(&o, buf));             /* 编码只认 1/2: 3 写成 2 */
    buf[8] = 3; { uint64_t hh = v41ck_hash(buf, V41CK_HDR_BYTES - 8); for (int i = 0; i < 8; i++) buf[V41CK_HDR_BYTES - 8 + i] = (uint8_t)(hh >> (8 * i)); }
    CHECK(!v41ck_header_decode(buf, &d, err, sizeof err));                                /* 未知版本: 干净拒绝 */
    /* 索引: 带图条目只配同一张图的提示 */
    int32_t *tok = malloc(N * 4); for (int i = 0; i < N; i++) tok[i] = i * 5 + 3;
    v41ck_index ix; memset(&ix, 0, sizeof ix); ix.budget = 1u << 30;
    v41ck_entry e = mk("img", tok, N, 10, 1, "A"); e.sig_hash = v41ck_sig_hash(img, N); v41ck_index_put(&ix, &e);
    v41ck_entry f = mk("txt800", tok, 800, 10, 1, "A"); v41ck_index_put(&ix, &f);            /* 图之前的纯文本前缀 */
    int k = v41ck_index_best(&ix, tok, img, N, "A", 1, 2);  CHECK(k >= 0 && !strcmp(ix.e[k].name, "img"));
    k = v41ck_index_best(&ix, tok, img2, N, "A", 1, 2);     CHECK(k >= 0 && !strcmp(ix.e[k].name, "txt800"));   /* 换了图: 只接到图之前 */
    k = v41ck_index_best(&ix, tok, NULL, N, "A", 1, 2);     CHECK(k >= 0 && !strcmp(ix.e[k].name, "txt800"));   /* 提示没图 */
    k = v41ck_index_best(&ix, tok, zero, N, "A", 1, 2);     CHECK(k >= 0 && !strcmp(ix.e[k].name, "txt800"));   /* 显式全 0 ≡ NULL */
    k = v41ck_index_best(&ix, tok, img, 800, "A", 1, 2);    CHECK(k >= 0 && !strcmp(ix.e[k].name, "txt800"));   /* 带图提示也接纯文本前缀 */
    v41ck_index_free(&ix); free(tok); free(zero); free(img); free(img2);
}

/* skippy/shared-prefix: shared checkpoints ("shared-…") are evicted only after every other entry; at most KEEP are kept */
static void test_shared(void) {
    enum { N = 3000 };
    int32_t *a = malloc(N * 4); for (int i = 0; i < N; i++) a[i] = i * 7 + 1;
    v41ck_index ix; memset(&ix, 0, sizeof ix); ix.budget = 1000;
    CHECK(v41ck_is_shared("shared-0123456789abcdef") && !v41ck_is_shared("sn-abc") && !v41ck_is_shared(""));
    v41ck_entry s1 = mk("s1", a, 1000, 100, 1, "shared-aaaa");          /* oldest of all */
    v41ck_entry c1 = mk("c1", a, 2000, 200, 5, "sn-one");
    v41ck_entry c2 = mk("c2", a, 2500, 300, 9, "sn-two");
    v41ck_index_put(&ix, &s1); v41ck_index_put(&ix, &c1); v41ck_index_put(&ix, &c2);
    int out[8];
    int nv = v41ck_index_victims(&ix, 500, -1, out, 8);                  /* need 100: the old conversation goes, not the shared one */
    CHECK(nv == 1 && !strcmp(ix.e[out[0]].name, "c1"));
    nv = v41ck_index_victims(&ix, 950, -1, out, 8);                      /* need 550: both conversations, then the shared one */
    CHECK(nv == 3 && !strcmp(ix.e[out[0]].name, "c1") && !strcmp(ix.e[out[1]].name, "c2") && !strcmp(ix.e[out[2]].name, "s1"));
    /* the shared prefix restores for any conversation (exact token prefix) */
    int k = v41ck_index_best(&ix, a, NULL, N, "sn-new", 1, 2); CHECK(k >= 0 && !strcmp(ix.e[k].name, "c2"));
    k = v41ck_index_best(&ix, a, NULL, 1500, "sn-new", 1, 2); CHECK(k >= 0 && !strcmp(ix.e[k].name, "s1"));
    /* excess: keep the newest 2 of 4 shared entries */
    v41ck_entry s2 = mk("s2", a, 1000, 1, 2, "shared-bbbb"), s3 = mk("s3", a, 1000, 1, 3, "shared-cccc"), s4 = mk("s4", a, 1000, 1, 4, "shared-dddd");
    v41ck_index_put(&ix, &s2); v41ck_index_put(&ix, &s3); v41ck_index_put(&ix, &s4);
    nv = v41ck_index_shared_excess(&ix, 2, out, 8);
    CHECK(nv == 2 && !strcmp(ix.e[out[0]].name, "s1") && !strcmp(ix.e[out[1]].name, "s2"));
    CHECK(v41ck_index_shared_excess(&ix, 4, out, 8) == 0);
    v41ck_index_free(&ix); free(a);
}

int main(void) {
    test_header(); test_sizes(); test_names_conv(); test_index(); test_sig(); test_shared();
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
