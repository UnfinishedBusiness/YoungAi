/* core_v41_ckpt.h — V4.1 KV 检查点本体(core_v41_kvreuse.c 的三槽)+ 磁盘停放模块的接口(core_v41_ckpt_disk.c)。skippy/kv-reuse。
 *
 * 为什么要磁盘: 三槽是进程级的, 任何别的会话的请求一来就把它们全盖掉; 30 万 token 的上下文冷读一遍 5.5 分钟。
 * 一份检查点只有 ~900 B/token + ~19 MB 固定(30 万 ≈ 290 MB), NVMe 直写/直读 4~5 GB/s ⇒ 停放 / 取回都在 0.1~0.3 s 量级。
 * 什么时候停放: 换会话时(X-DS4-Conversation 变了; 没带这个头时 = 本条提示一份内存槽都接不上)把还没停放过的槽写盘; 关服时全写一遍。
 * 什么时候取回: 预填前, 盘上有比内存槽长出一截(> V41_DISK_PREFER_TOKENS)的精确前缀就从盘装进本请求的状态(不另分 GPU 检查点)。
 * 带图片的检查点也落盘: 每位图片指纹(sig)跟着 token id 存(格式版本 2), 取回要 token 与指纹都是精确前缀, 并按指纹恢复 himg。
 * 视觉嵌入不用存: 它只在预填图片所在位置时用(core_v41_forward.c st->vimg), 那些位置的 KV 已经在检查点里; 内存槽取回同样只恢复 himg。
 * 不做的(如实): 并发路(--batch)不碰。 */
#ifndef DS4_CORE_V41_CKPT_H
#define DS4_CORE_V41_CKPT_H
#ifndef DS4_NO_GPU
#include "core_internal.h"
#include "core_v41_ckpt_fmt.h"

typedef struct {
    int valid;
    uint32_t n;                 /* 检查点位置 = 到这里为止的 token 数 */
    int32_t *tok; uint32_t tok_cap;
    uint64_t *sig;              /* [n] 每位所属图片的指纹(0 = 文本): 图片 span 的 token 全是同一个占位 id, 不比图片字节就会把别的图的 KV 接上(2026-10-13) */
    ds4_gpu_tensor *ckv[DS4_MAX_LAYER], *idk[DS4_MAX_LAYER], *win[DS4_MAX_LAYER], *cpk[DS4_MAX_LAYER], *cps[DS4_MAX_LAYER], *mainh;
    ds4_gpu_tensor *logits;     /* 末位的 logits 一行 [V] f32: 等长复用时不预填, 第一个 token 从它采 */
    uint32_t ng_src[DS4_MAX_LAYER], cpend[DS4_MAX_LAYER], win_from[DS4_MAX_LAYER];
    int64_t mainh_end; uint32_t mainh_n;
    uint64_t mainh_bytes;       /* 存时 st->mainh 的字节(k->mainh 可能按 1.5 倍分得更大, 落盘只写这么多) */
    uint64_t bytes;             /* 检查点占的显存(日志用) */
    char conv[V41CK_CONV_MAX];  /* 存时的会话号(X-DS4-Conversation; 空 = 客户端没带) */
    int parked;                 /* 1 = 这份已经在盘上了(停放过, 之后没再改), 换会话时不用再写 */
} ckpt;

/* 磁盘模块。dir 空 = 不开。budget_mb 0 = 4096。model_fp = 服务端给的模型指纹(路径 + 大小 + mtime 的哈希)。 */
bool v41_ckpt_disk_open(const char *dir, uint64_t budget_mb, uint64_t model_fp, char *err, size_t errn);
void v41_ckpt_disk_close(void);
bool v41_ckpt_disk_enabled(void);
uint64_t v41_ckpt_plugin_fp(void);   /* 当前侧车 / 后训练件 / β 的指纹: KV 是带着它们算的 */
/* 写一份(slot 0/1/2)。成功 = 已 rename 成正式文件并进索引; 失败 = 盘上不留半份(tmp 删掉)。 */
bool v41_ckpt_disk_store(const ckpt *k, uint32_t slot);
/* 盘上能接上本提示的最长前缀(只查索引, 不读文件); 0 = 没有 */
uint32_t v41_ckpt_disk_probe(const int32_t *prompt, const uint64_t *sig, uint32_t np, const char *conv);   /* sig = 每位图片指纹, NULL = 无图 */
/* 把那一份装进 st(核头 / 指纹 / 形状 / 逐个 token id); 返回位置, 0 = 没装(st 可能写了一半: 调用方冷预填会从 0 整段重写) */
uint32_t v41_ckpt_disk_restore(ds4_v41_state *st, const int32_t *prompt, const uint64_t *sig, uint32_t np, const char *conv);
/* 切插件之后: 删掉插件指纹 ≠ 现在的那些文件(它们是带着老放大器算的) */
void v41_ckpt_disk_drop_stale_plugins(void);
void v41_ckpt_disk_stats(int *entries, uint64_t *bytes, uint64_t *parks, uint64_t *restores);

#endif /* !DS4_NO_GPU */
#endif /* DS4_CORE_V41_CKPT_H */
