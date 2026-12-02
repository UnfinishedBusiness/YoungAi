/* core_v41_ckpt_fmt.h — V4.1 KV 检查点磁盘文件的格式 + 索引 / LRU / 前缀挑选(skippy/kv-reuse)。
 *
 * 纯主机 C, 不碰 GPU 也不碰文件系统: 头的编解码、文件各段的字节账、按 token 前缀挑候选、按字节预算挑 LRU 牺牲品。
 * 文件读写(O_DIRECT / tmp+rename)与显存进出在 core_v41_ckpt_disk.c; 这里单独成文件是为了能在没有 CUDA 的机器上
 * 用 tests/v41_ckpt_fmt_test.c 直接 cc 编出来测。
 *
 * 文件布局(全小端, 每段起点都按 4096 对齐, O_DIRECT 要求):
 *   [头 4096 B][token id n×4 B + 图片指纹 n×8 B(版本 2 起; 版本 1 没有这段 = 全 0), 补零到 4096 倍数][载荷: 逐层 窗口环 / 压缩 KV / 索引键 / 压缩器余行 kv+score, 再 mainh, 再末位 logits 一行][补零到 4096 倍数]
 * 头里有: 魔数+版本、槽号、token 数与 token 哈希、模型指纹、插件指纹(侧车/后训练件/β)、形状(层数/窗口/头维/词表/行字节)、
 *   逐层账(ng_src/cpend/win_from/有无压缩缓存)、mainh 账、会话号(X-DS4-Conversation, ≤63 B)。
 * 解码时逐项核对(魔数/版本/层数上限/文件长度与字节账一致), 任何一项不对就当没有这份文件 —— 宁可冷预填, 不拿半份 KV 去算。 */
#ifndef DS4_CORE_V41_CKPT_FMT_H
#define DS4_CORE_V41_CKPT_FMT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define V41CK_MAGIC      "DS4V41KV"
#define V41CK_VERSION    2u           /* 2 = token 段后跟每位图片指纹(uint64, 0 = 文本); 1 = 无指纹(仍可读, 当全 0) */
#define V41CK_FLAG_IMG   1u           /* flags: 有非 0 图片指纹 */
#define V41CK_ALIGN      4096u
#define V41CK_HDR_BYTES  4096u
#define V41CK_MAX_LAYER  64u
#define V41CK_CONV_MAX   64u          /* 含结尾 0: 会话号最多 63 字节 */
#define V41CK_NAME_MAX   80u

typedef struct {
    uint32_t ng_src;      /* 压缩缓存里的组数 */
    uint32_t cpend;       /* 压缩器余行数(还没凑满一组) */
    uint32_t win_from;    /* 窗口环里最早有效位置 */
    uint32_t has_comp;    /* 1 = 这层是 kv 源层, 有 comp_kv/index_k(及余行) */
} v41ck_layer;

typedef struct {
    uint32_t version, slot, n_tok, ctx;
    uint32_t n_layer, swa, head_dim, vocab;
    uint32_t ckv_row_bytes, idk_row_bytes;   /* 每组压缩 KV / 索引键的字节(DS4_V41_CKV_BYTES / DS4_V41_IDXK_BYTES) */
    uint32_t flags;                          /* V41CK_FLAG_IMG = 这份带图片 */
    uint32_t mainh_n;
    int64_t  mainh_end;
    uint64_t mainh_bytes;                    /* 0 = 无草稿器 */
    uint64_t created;                        /* unix 秒 */
    uint64_t model_fp, plugin_fp, tok_hash;
    uint64_t sig_hash;                       /* 图片指纹段 n×8 B 的 FNV(全 0 也算; 版本 1 文件解码时补上全 0 的哈希) */
    char conv[V41CK_CONV_MAX];
    v41ck_layer layer[V41CK_MAX_LAYER];
} v41ck_header;

uint64_t v41ck_hash(const void *p, size_t n);                    /* FNV-1a 64 */
uint64_t v41ck_hash_more(uint64_t h, const void *p, size_t n);   /* 接着上一段算(前缀增量) */
uint64_t v41ck_align(uint64_t x);
/* 各段字节: 窗口环一层 = swa × head_dim × 4; 余行一层 = cpend × head_dim × 4(kv 与 score 各一份) */
uint64_t v41ck_tok_bytes(const v41ck_header *h);       /* token(+指纹)段(已对齐) */
uint64_t v41ck_sig_hash(const uint64_t *sig, uint32_t n);   /* sig NULL = 全 0 */
uint64_t v41ck_name_hash(const v41ck_header *h);       /* 文件名里的哈希: 无图片 = tok_hash(与版本 1 同名), 有图片再混进 sig_hash */
uint64_t v41ck_payload_bytes(const v41ck_header *h);   /* 载荷逻辑字节(未对齐) */
uint64_t v41ck_file_bytes(const v41ck_header *h);      /* 整个文件(对齐后) */
void v41ck_set_conv(char out[V41CK_CONV_MAX], const char *conv);   /* 截到 63 字节, 只留 [A-Za-z0-9._:@-], 其余换成 '_' */
bool v41ck_header_encode(const v41ck_header *h, uint8_t out[V41CK_HDR_BYTES]);
bool v41ck_header_decode(const uint8_t in[V41CK_HDR_BYTES], v41ck_header *h, char *err, size_t errn);
void v41ck_file_name(char out[V41CK_NAME_MAX], uint64_t tok_hash, uint32_t n_tok, uint32_t slot);
bool v41ck_parse_name(const char *name);               /* 是不是本模块的正式文件名(不是 .tmp) */

/* ---- 索引(进程内, 打开目录时扫头建起来) ---- */
typedef struct {
    char name[V41CK_NAME_MAX];
    uint64_t tok_hash, sig_hash, bytes, last_used, model_fp, plugin_fp;
    uint32_t n_tok, slot;
    char conv[V41CK_CONV_MAX];
} v41ck_entry;

typedef struct {
    v41ck_entry *e;
    int len, cap;
    uint64_t used, budget;   /* 字节 */
} v41ck_index;

void v41ck_index_free(v41ck_index *ix);
void v41ck_index_put(v41ck_index *ix, const v41ck_entry *e);    /* 同名替换 */
int  v41ck_index_find(const v41ck_index *ix, const char *name);
void v41ck_index_remove(v41ck_index *ix, int i);
/* 为再放 extra 字节腾地方: 按 last_used 从旧到新挑牺牲品(skip = 不许挑的条目下标, -1 = 无), 下标写进 out(最多 max 个)。
 * 返回牺牲品个数; extra 本身就超预算或腾不够返回 -1(此时 out 不可用)。调用方删文件后再 v41ck_index_remove(从大下标往小删)。 */
int  v41ck_index_victims(const v41ck_index *ix, uint64_t extra, int skip, int *out, int max);
/* Shared-prefix checkpoints (skippy/shared-prefix): conversation id starts with "shared-". Every new session with the same
 * system text + tools restores one, so LRU eviction takes them only after every other entry, and at most `keep` are kept
 * (v41ck_index_shared_excess returns the older ones to drop). */
#define V41CK_SHARED_PREFIX "shared-"
#define V41CK_SHARED_KEEP 4
bool v41ck_is_shared(const char *conv);
int  v41ck_index_shared_excess(const v41ck_index *ix, int keep, int *out, int max);
/* 挑最好的候选: 指纹都对、n ≤ np、token 前缀哈希相同; 取 n 最长, 同长先本会话再最近用过的。一趟增量哈希扫完 prompt。
 * 返回下标, -1 = 没有。哈希不是密码学的: 调用方装之前还要逐个比文件里的 token id。 */
int  v41ck_index_best(const v41ck_index *ix, const int32_t *prompt, const uint64_t *sig, uint32_t np, const char *conv,
                      uint64_t model_fp, uint64_t plugin_fp);   /* sig = 提示每位的图片指纹, NULL = 全 0; 前缀要 token 与指纹都相同 */

#endif /* DS4_CORE_V41_CKPT_FMT_H */
