/* core_v41_kvreuse.c — V4.1 单请求路的 KV 前缀复用(2026-10-11)。
 *
 * 为什么要: 以前每条请求都从第 0 个 token 整段预填。聊天页和助理每一步发的都是"上一条提示 + 模型刚吐的 + 新的一段",
 * 前面那一大截与上一条一模一样, 却每次重读一遍。10-11 实测助理一趟 31 次工具调用: 每步只新增 5~9 千 token,
 * 却要预填 4~19 万 token, 一步 40 秒到 3 分钟, 半小时没跑完(预填 1000 t/s、解码 40 t/s 都正常, 钱全花在重读上)。
 *
 * 怎么做: 两份检查点(只存会被解码改掉或之后要读的那几样):
 *   - 压缩 KV / 索引键: 按组号只追加, 存已用的 ng_src 组(20 万 token ≈ 180 MB, 1M ≈ 0.9 GB);
 *   - 窗口环: win 缓冲的前 SWA 行(位置 p 恒在 p % SWA 格, 见 cuda_kv_ring.inc.cu), 解码会把它们一格格盖掉;
 *   - 压缩器余行: cpre_kv/cpre_sc 头部 cpend 行(还没凑满一组的输入);
 *   - 草稿器的 main_hidden 环 + 计数; 各层 ng_src / cpend / win_from; 到这个位置为止的 token 序列; 末位那一行 logits。
 *   槽 0 = 提示末尾(预填刚完、解码前存): 接"同提示再来一遍"(页面重新生成、后训练一题 8 份采样: 10-06 账 160 s 里 140 s 是重复预填)
 *         与"提示以上一条提示开头"的请求。
 *   槽 1 = 解码结束(2026-10-20): 位置 = 提示 + 真喂进 KV 的生成 token。接"上一条提示 + 模型刚吐的 + 新的一段"——
 *         助理/聊天每一轮都是这个形状, 以前这一轮的第一条只能接到槽 0, 刚生成的几万 token 明明在 KV 里却重算一遍
 *         (10-20 实撞: 思考 36k 位后下一条 47,498 的提示只接上 11,358, 重新预填 36,140 位 36.5 s)。
 *         服务端把上一条的采样 id 原样拼进下一条提示(server_v41_live.c), 才对得上: 重新分词在第 12,229 位就与采样序列分叉。
 *   两槽各自整份存(不做增量): 1M 一份 0.9 GB, 存之前按内存余量(ds4_runtime_mem_headroom_bytes)判, 放不下就只少这一份复用,
 *   不碰看门狗红线。
 * 下一条请求的提示若以某槽的 token 序列开头(且不短于它), 就新开一份状态, 把那槽拷进去, 只预填后面那段; 两槽都接得上取长的。
 * 解码图 / 采样 / 投机 / 稠密段的缓冲全是新状态自己的, 与冷启动同一套代码 —— 复用只改"预填从哪开始"。
 * ★提示与槽等长也复用★(2026-10-12): 槽里带末位那一行 logits(0.5 MB); 等长 ⇒ 状态拷回、logits 行拷回第 0 行、一块都不预填,
 * 直接从那一行采第一个 token。
 *
 * 与冷启动的差别(如实): 后面那段按自己的块切(从检查点位置起切), 冷启动从 0 起切; 块边界不同 ⇒ GEMM 形状不同, 浮点上不是逐位同,
 * 与把 --v41-chunk 换个值同一量级。CED 的"最后一块跑满解码器"规则对后面那段照样生效(v41_prefill_chunk 按 c0 起算)。
 * 精确门(检查点存全了没有): A = 提示 P 温 0 关投机吐 t1 t2…; B = P+t1 ⇒ B 从槽 1 整份接上(P+t1 已在 KV 里), 第一个 token 从存下的
 * logits 行采, B 的输出必须逐 token 等于 A 去掉 t1(A 解码几十步把环/余行/组数全改过, 漏存一样就过不去)。脚本 gguf-tools/scripts/kv_reuse_gate.sh
 * (含解码结束槽的长解码门: A 吐 N 位后 D = P + A 的 N 位文本, D 必须等于一条 N+M 位的 A 的后 M 位)。
 *
 * 作废: 侧车 / 后训练件热切(KV 是带着放大器算的)—— ds4_engine_v41_switch_plugins 调 v41_kvreuse_drop。
 * 出错会怎样: 拷贝失败 ⇒ 这一条照冷启动整段预填(结果与没有复用时相同), 日志打一行; 不会拿半份检查点去算。 */
#include "core_internal.h"
#include "core_v41_ckpt.h"

int g_ds4_v41_kv_reuse = 1;
void ds4_engine_v41_set_kv_reuse(int on) { g_ds4_v41_kv_reuse = on; }
static int g_last_reused;
int ds4_engine_v41_last_reused(void) { return g_last_reused; }

/* ckpt 本体在 core_v41_ckpt.h(磁盘停放模块 core_v41_ckpt_disk.c 共用同一份定义) */
/* 槽 2 = 最后一条完整消息的末尾(skippy/kv-reuse): 位置 b = 提示去掉生成提示 "<｜Assistant｜></think>"(或 <think>)再退 margin 个 token,
 * 由服务端算好经 ds4_engine_v41_set_boundary 传进来, 预填分两趟在 b 处停一下存(core_v41_api.c)。
 * 接的是"历史不变、只在后面追加了新消息、但上一条的生成没被带回来"的请求 —— 纠错重试 / 打断后的追问 / 上一条失败后重发:
 * 槽 0 停在生成提示之后(那两个 token 后面再接新消息就对不上), 槽 1 要求带回上一条的生成, 两槽都接不上就是整段预填(30 万 token ≈ 5.5 分钟)。 */
enum { CK_PROMPT = 0, CK_END = 1, CK_BOUNDARY = 2, CK_SLOTS = 3 };
static ckpt K[CK_SLOTS];
static char g_conv[V41CK_CONV_MAX];   /* 本条请求的会话号(X-DS4-Conversation, 服务端每条请求前设; 空 = 没带) */

/* 作废但留提示: 切换插件后服务端空闲时拿它用新插件重新预填一遍(server_plugins.c), 用户切完再发消息就接得上, 不用等整段预填
 * (7,240 token 的工具会话实测每次开关后首条 7.1 s)。只记一次: 取走就清, 预热被新请求打断也不再补(那条新请求自己会存新检查点)。 */
static int g_stale;
void v41_kvreuse_drop(void) {
    g_stale = K[CK_PROMPT].valid && K[CK_PROMPT].n > 0; K[CK_PROMPT].valid = 0; K[CK_END].valid = 0; K[CK_BOUNDARY].valid = 0;
    v41_ckpt_disk_drop_stale_plugins();   /* 盘上带着老插件算的那些也作废(插件指纹已经是新的了) */
}
int32_t *ds4_engine_v41_kv_stale_prompt(uint32_t *n) {
    *n = 0;
    if (!g_stale) return NULL;
    g_stale = 0;
    const ckpt *k = &K[CK_PROMPT];
    for (uint32_t i = 0; i < k->n; i++) if (k->sig[i]) return NULL;   /* 带图片的提示: 视觉嵌入没留, 预热不了 */
    int32_t *tok = xmalloc((size_t)k->n * 4);
    memcpy(tok, k->tok, (size_t)k->n * 4);
    *n = k->n;
    return tok;
}

/* 缓冲不够大就换一块大的(按 1.5 倍长, 免得长对话每步都重分配); 内容不保留 —— 调用方紧接着整段重写 */
static bool ensure(ds4_gpu_tensor **t, uint64_t need) {
    if (!need) return true;
    if (*t && ds4_gpu_tensor_bytes(*t) >= need) return true;
    if (*t) ds4_gpu_tensor_free(*t);
    bool ok = true;
    *t = v41_alloc(need + need / 2, &ok);
    return ok && *t;
}
static uint64_t have(const ds4_gpu_tensor *t) { return t ? ds4_gpu_tensor_bytes(t) : 0; }

static bool cp(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t bytes) {
    return !bytes || (dst && src && ds4_gpu_tensor_copy(dst, 0, src, 0, bytes));
}

/* 这一份要新分多少显存(已有缓冲够大的不算): 存之前先算, 超过内存余量就不存 —— 槽 1 在 1M 上下文是 0.9 GB, 不能等 cudaMalloc 说不 */
static uint64_t ckpt_need(const ckpt *k, const ds4_v41_state *st) {
    const uint64_t rowb = (uint64_t)DS4_N_HEAD_DIM * 4;
    uint64_t need = 0;
#define NEED(t, b) do { const uint64_t b_ = (b); if (b_ > have(t)) need += b_ + b_ / 2; } while (0)
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        NEED(k->win[il], DS4_N_SWA * rowb);
        if (!st->comp_kv[il]) continue;
        NEED(k->ckv[il], (uint64_t)st->ng_src[il] * DS4_V41_CKV_BYTES);
        NEED(k->idk[il], (uint64_t)st->ng_src[il] * DS4_V41_IDXK_BYTES);
        if (st->cpre_kv[il] && st->cpend[il]) { NEED(k->cpk[il], (uint64_t)st->cpend[il] * rowb); NEED(k->cps[il], (uint64_t)st->cpend[il] * rowb); }
    }
    if (st->mainh) NEED(k->mainh, ds4_gpu_tensor_bytes(st->mainh));
    NEED(k->logits, (uint64_t)DS4_N_VOCAB * 4);
#undef NEED
    return need;
}

/* st 此刻停在 head + tail 的末尾(tail 可空); logit_row = 末位 logits 在 st->logits 的哪一行 */
static void ckpt_save(ckpt *k, const char *what, const ds4_v41_state *st, const int32_t *head, uint32_t nh, const uint64_t *hsig,
                      const int32_t *tail, uint32_t nt, uint32_t logit_row) {
    k->valid = 0;
    const uint64_t need = ckpt_need(k, st), room = ds4_runtime_mem_headroom_bytes();
    if (need > room) {
        fprintf(stderr, "ds4: [v41] %s检查点要新分 %.0f MB, 内存余量只剩 %.0f MB, 这一份不存(下一条请求少这一段复用)\n",
                what, (double)need / 1048576.0, (double)room / 1048576.0);
        return;
    }
    const uint64_t rowb = (uint64_t)DS4_N_HEAD_DIM * 4;
    bool ok = true; uint64_t total = 0;
    for (uint32_t il = 0; il < DS4_N_LAYER && ok; il++) {
        ok = ensure(&k->win[il], DS4_N_SWA * rowb) && cp(k->win[il], st->win[il], DS4_N_SWA * rowb);
        total += DS4_N_SWA * rowb;
        k->ng_src[il] = st->ng_src[il]; k->cpend[il] = st->cpend[il]; k->win_from[il] = st->win_from[il];
        if (!ok || !st->comp_kv[il]) continue;
        const uint64_t kb = (uint64_t)st->ng_src[il] * DS4_V41_CKV_BYTES, ib = (uint64_t)st->ng_src[il] * DS4_V41_IDXK_BYTES;
        ok = ensure(&k->ckv[il], kb) && cp(k->ckv[il], st->comp_kv[il], kb) && ensure(&k->idk[il], ib) && cp(k->idk[il], st->index_k[il], ib);
        total += kb + ib;
        if (ok && st->cpre_kv[il] && st->cpend[il]) {
            const uint64_t pb = (uint64_t)st->cpend[il] * rowb;
            ok = ensure(&k->cpk[il], pb) && cp(k->cpk[il], st->cpre_kv[il], pb) && ensure(&k->cps[il], pb) && cp(k->cps[il], st->cpre_sc[il], pb);
            total += 2 * pb;
        }
    }
    if (ok && st->mainh) {
        const uint64_t mb = ds4_gpu_tensor_bytes(st->mainh);
        ok = ensure(&k->mainh, mb) && cp(k->mainh, st->mainh, mb);
        total += mb;
    }
    k->mainh_end = st->mainh_end; k->mainh_n = st->mainh_n;
    const uint64_t vb = (uint64_t)DS4_N_VOCAB * 4;
    if (ok) ok = ensure(&k->logits, vb) && st->logits && ds4_gpu_tensor_copy(k->logits, 0, st->logits, (uint64_t)logit_row * vb, vb);
    total += vb;
    if (ok && !ds4_gpu_synchronize()) ok = false;
    if (!ok) { fprintf(stderr, "ds4: [v41] %s检查点存不下(显存), 下一条请求少这一段复用\n", what); return; }
    const uint32_t n = nh + nt;
    if (k->tok_cap < n) { free(k->tok); free(k->sig); k->tok_cap = n + n / 2; k->tok = xmalloc((size_t)k->tok_cap * 4); k->sig = xmalloc((size_t)k->tok_cap * 8); }
    memcpy(k->tok, head, (size_t)nh * 4);
    if (nt) memcpy(k->tok + nh, tail, (size_t)nt * 4);
    if (hsig) memcpy(k->sig, hsig, (size_t)nh * 8); else memset(k->sig, 0, (size_t)nh * 8);
    if (nt) memset(k->sig + nh, 0, (size_t)nt * 8);   /* 生成的 token 没有图片 */
    k->n = n; k->bytes = total; k->valid = 1;
    k->mainh_bytes = st->mainh ? ds4_gpu_tensor_bytes(st->mainh) : 0;
    snprintf(k->conv, sizeof k->conv, "%s", g_conv); k->parked = 0;   /* 归属按存时的会话; 新内容 = 还没停放过 */
}

/* 预填刚完(解码前)调: st 此刻正好停在提示末尾 */
void v41_kvreuse_save(const ds4_v41_state *st, const int32_t *prompt, uint32_t np, const uint64_t *sig) {
    if (!g_ds4_v41_kv_reuse) return;
    ckpt_save(&K[CK_PROMPT], "提示末尾的 KV ", st, prompt, np, sig, NULL, 0, st->last_logit_row);
}

/* 解码结束调: fed = 这一趟真喂进 KV 的生成 token(按喂入顺序, 不含没喂的末位/EOS); st 停在 prompt + fed 的末尾, 末位 logits 在 logit_row 行 */
void v41_kvreuse_save_end(const ds4_v41_state *st, const int32_t *prompt, uint32_t np, const uint64_t *sig,
                          const int32_t *fed, uint32_t nf, uint32_t logit_row) {
    if (!g_ds4_v41_kv_reuse || !nf) return;
    if (st->n_past != np + nf) {   /* 位置账对不上 = 喂入清单漏记了, 这份存了也接不对; 报出来别装没事 */
        fprintf(stderr, "ds4: ★[v41] 解码结束位置 %u ≠ 提示 %u + 喂入 %u, 解码结束检查点不存★\n", st->n_past, np, nf);
        return;
    }
    ckpt_save(&K[CK_END], "解码结束的 KV ", st, prompt, np, sig, fed, nf, logit_row);
}

/* 预填停在 b(最后一条完整消息末尾 − margin)时调(core_v41_api.c 两趟预填的中间): st 此刻正好停在 prompt[0..b) 的末尾,
 * 且 b 所在那一块按"最后一块"跑满了解码器段(v41_prefill_chunk 把 b 当作提示长), 解码器层的窗口环与 mainh 都是有效的 ——
 * 这一点是能在这里存的前提: 中间块走 CED 只跑到分界层, 解码器层的环根本没写(core_v41_forward.c 的 ced_skip 段)。 */
static void park_slot(int slot, const char *why);
bool v41_kvreuse_save_boundary(const ds4_v41_state *st, const int32_t *prompt, uint32_t b, const uint64_t *sig, int shared) {
    if (!g_ds4_v41_kv_reuse || !b) return false;
    if (st->n_past != b) { fprintf(stderr, "ds4: ★[v41] 边界检查点位置 %u ≠ 状态位置 %u, 不存★\n", b, st->n_past); return false; }
    ckpt_save(&K[CK_BOUNDARY], shared ? "共享前缀的 KV " : "消息边界的 KV ", st, prompt, b, sig, NULL, 0, st->last_logit_row);
    if (!K[CK_BOUNDARY].valid) return false;   /* 余量不够 / 显存拷贝失败 = 没存 */
    if (shared) {
        /* skippy/shared-prefix: system text + tools that every new session sends. Owned by no conversation (so a session
         * switch never treats it as someone else's) and parked right away, so it survives restarts and other sessions. */
        ckpt *k = &K[CK_BOUNDARY];
        snprintf(k->conv, sizeof k->conv, "%s%016llx", V41CK_SHARED_PREFIX, (unsigned long long)v41ck_hash(k->tok, (size_t)k->n * 4u));
        if (v41_ckpt_disk_enabled()) park_slot(CK_BOUNDARY, "共享前缀");
    }
    return true;
}

/* 前 n 位的图片指纹要逐位相同(没图片 = 全 0) */
static bool sig_match(const ckpt *k, const uint64_t *a, uint32_t n) {
    if (!a) { for (uint32_t i = 0; i < n; i++) if (k->sig[i]) return false; return true; }
    return memcmp(k->sig, a, (size_t)n * 8) == 0;
}

/* ---- 磁盘停放(skippy/kv-reuse; 模块与为什么见 core_v41_ckpt.h) ---- */
enum { V41_DISK_PREFER_TOKENS = 256,   /* 盘上那份比内存槽长出这么多才去盘上取: 取一份 ~0.2 s, 预填 256 token 也就 0.3 s 上下 */
       V41_PARK_MIN_TOKENS = 2048 };   /* 更短的不停放: 冷预填几秒的事, 不值得占盘 */
void ds4_engine_v41_kv_set_conversation(const char *conv) { v41ck_set_conv(g_conv, conv); }
int ds4_engine_v41_kv_disk_open(const char *dir, uint64_t budget_mb, const char *model_fp_text, char *err, size_t errn) {
    const uint64_t fp = v41ck_hash(model_fp_text ? model_fp_text : "", model_fp_text ? strlen(model_fp_text) : 0);
    return v41_ckpt_disk_open(dir, budget_mb, fp, err, errn) ? 0 : 1;
}
int ds4_engine_v41_kv_disk_enabled(void) { return v41_ckpt_disk_enabled(); }
void ds4_engine_v41_kv_disk_stats(int *entries, uint64_t *bytes, uint64_t *parks, uint64_t *restores) { v41_ckpt_disk_stats(entries, bytes, parks, restores); }

static void park_slot(int slot, const char *why) {
    ckpt *c = &K[slot];
    if (!c->valid || c->parked) return;
    if (c->n < V41_PARK_MIN_TOKENS) { c->parked = 1; return; }
    fprintf(stderr, "ds4: [v41] %s: 停放槽 %d(%u token, 会话 %s)\n", why, slot, c->n, c->conv[0] ? c->conv : "-");
    if (v41_ckpt_disk_store(c, (uint32_t)slot)) c->parked = 1;
}

/* 把还没停放过的槽写盘(三个槽都写; 见下)。 */
static void park_slots(const char *why) {
    static const int order[CK_SLOTS] = { CK_END, CK_BOUNDARY, CK_PROMPT };
    for (int o = 0; o < CK_SLOTS; o++) {
        ckpt *c = &K[order[o]];
        if (!c->valid || c->parked) continue;
        /* The prompt-end slot is parked even when it is a prefix of the generation-end slot: a checkpoint
         * cannot be truncated, so a retry of the same prompt after a session switch needs it (slot 2 is opt-in). */
        if (c->n < V41_PARK_MIN_TOKENS) { c->parked = 1; continue; }
        fprintf(stderr, "ds4: [v41] %s: 停放槽 %d(%u token, 会话 %s)\n", why, order[o], c->n, c->conv[0] ? c->conv : "-");
        if (v41_ckpt_disk_store(c, (uint32_t)order[o])) c->parked = 1;
    }
}
void ds4_engine_v41_kv_park_all(void) { if (v41_ckpt_disk_enabled()) park_slots("关服前"); }

/* 换会话了吗: 带了会话号 = 有没停放的槽属于别的会话; 没带 = 本条提示一份内存槽都接不上(k == NULL)而还有没停放的槽 */
static bool conversation_switched(const ckpt *k) {
    for (int s = 0; s < CK_SLOTS; s++) {
        const ckpt *c = &K[s];
        if (!c->valid || c->parked) continue;
        if (g_conv[0] ? strcmp(c->conv, g_conv) != 0 : k == NULL) return true;
    }
    return false;
}

/* 新状态刚分配完(预填前)调: 能接上就把检查点拷进 st, 返回预填起点(= 检查点位置; = np 时一块都不用填, 末位 logits 已在第 0 行);
 * 接不上返回 0(整段预填)。两槽都接得上取长的(槽 1 ⊇ 槽 0 时它更长)。 */
uint32_t v41_kvreuse_restore(ds4_v41_state *st, const int32_t *prompt, uint32_t np, const uint64_t *sig) {
    g_last_reused = 0;
    if (!g_ds4_v41_kv_reuse) return 0;
    const ckpt *k = NULL;
    for (int s = 0; s < CK_SLOTS; s++) {
        const ckpt *c = &K[s];
        if (!c->valid || c->n > np || c->n > st->ctx || (k && c->n <= k->n)) continue;
        if (memcmp(c->tok, prompt, (size_t)c->n * 4) || !sig_match(c, sig, c->n)) continue;
        k = c;
    }
    if (v41_ckpt_disk_enabled()) {
        /* 先停放后取回: 本条请求接下来存的检查点会盖掉三槽, 属于别的会话的那几份要先落盘 */
        if (conversation_switched(k)) park_slots("换会话");
        const uint32_t nd = v41_ckpt_disk_probe(prompt, sig, np, g_conv);   /* 带图片的提示也走盘: token 与图片指纹都要是精确前缀 */
        if (nd > (k ? k->n : 0) + V41_DISK_PREFER_TOKENS) {
            const uint32_t n = v41_ckpt_disk_restore(st, prompt, sig, np, g_conv);
            if (n) {
                g_last_reused = (int)n;
                fprintf(stderr, "[v41] KV 复用 %u/%u token(磁盘检查点), 只预填后 %u\n", n, np, np - n);
                return n;
            }   /* 取不回: 状态可能写了一半, 下面的内存槽拷贝 / 冷预填都会把用到的部分整段重写 */
        }
    }
    if (!k) return 0;
    const uint64_t rowb = (uint64_t)DS4_N_HEAD_DIM * 4;
    bool ok = true;
    for (uint32_t il = 0; il < DS4_N_LAYER && ok; il++) {
        ok = cp(st->win[il], k->win[il], DS4_N_SWA * rowb);
        if (!ok || !st->comp_kv[il]) continue;
        ok = cp(st->comp_kv[il], k->ckv[il], (uint64_t)k->ng_src[il] * DS4_V41_CKV_BYTES) && cp(st->index_k[il], k->idk[il], (uint64_t)k->ng_src[il] * DS4_V41_IDXK_BYTES);
        if (ok && st->cpre_kv[il] && k->cpend[il])
            ok = cp(st->cpre_kv[il], k->cpk[il], (uint64_t)k->cpend[il] * rowb) && cp(st->cpre_sc[il], k->cps[il], (uint64_t)k->cpend[il] * rowb);
    }
    if (ok && st->mainh && k->mainh) ok = cp(st->mainh, k->mainh, ds4_gpu_tensor_bytes(st->mainh));
    if (ok && k->n == np) { ok = cp(st->logits, k->logits, (uint64_t)DS4_N_VOCAB * 4); st->last_logit_row = 0; }   /* 等长: 末位 logits 落第 0 行 */
    if (ok && !ds4_gpu_synchronize()) ok = false;
    if (!ok) {   /* 状态里可能已拷了一半: 冷启动会从第 0 位整段重写(环/余行/组数都按位置重算), 不残留 */
        fprintf(stderr, "ds4: [v41] KV 检查点拷不进新状态, 这一条整段预填\n");
        return 0;
    }
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) { st->ng_src[il] = k->ng_src[il]; st->cpend[il] = k->cpend[il]; st->win_from[il] = k->win_from[il]; }
    if (st->mainh) { st->mainh_end = k->mainh_end; st->mainh_n = k->mainh_n; }
    memcpy(st->hist, k->tok, (size_t)k->n * 4);   /* engram 哈希要回看前 3 个 token, 跨检查点边界 */
    for (uint32_t i = 0; i < k->n; i++) st->himg[i] = k->sig[i] != 0;   /* 图片位同样要回看得到 */
    st->n_past = k->n;
    g_last_reused = (int)k->n;
    fprintf(stderr, "[v41] KV 复用 %u/%u token(%s检查点 %.1f MB), 只预填后 %u\n", k->n, np,
            k == &K[CK_END] ? "解码结束的" : k == &K[CK_BOUNDARY] ? "消息边界的" : "提示末尾的",
            (double)k->bytes / 1048576.0, np - k->n);
    return k->n;
}
