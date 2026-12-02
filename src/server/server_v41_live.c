#include <stdlib.h>
/* server_v41_live.c — V4.1 单 worker 路: 上一条生成的 token 序列接进下一条提示(2026-10-20)。
 *
 * 为什么要: 助理/聊天每一轮发的提示 = 上一条提示 + 模型刚吐的 + 新的一段。引擎在解码结束存了检查点(core_v41_kvreuse.c 槽 1),
 * 位置 = 提示 + 真喂进 KV 的生成 token, 接得上的条件是下一条提示的 **id 序列** 以它开头。可下一条提示是客户端 JSON 重新渲染、
 * 重新分词的: 文本与模型吐的逐字节同, id 却不同 —— 模型采样出的 token 边界不是分词器的规范切法
 * (10-20 实撞: 36,089 位生成里第 12,229 位分叉, 一个 token 被切成两个), 于是 47,498 的提示只接上 11,358, 重填 36,140 位 36.5 s。
 *
 * 怎么做: 生成完记下这条的渲染文本 + 真吃/真吐的 id(store)。下一条生成前(splice): 它的渲染文本若以记下的文本开头, 且重新分词的
 * 某个 token 边界恰好落在这段文本末尾(后面紧跟的是 <｜end▁of▁sentence｜> 这类特殊 token, 分词器不会跨它合并), 提示 id 就换成
 * "记下的 id + 边界之后重新分词的 id"。模型看到的是它自己吐出的那串 token, 与在线那次完全一样; 引擎的两份检查点按 id 前缀自己判。
 * 边界落在 token 中间(文本续在半个 token 上)就不接, 照旧整段冷分词 —— 不猜。
 * 不接的(如实): 带图片的请求(图片 span 在分词之后才展开, 位置随 id 数变动, 展开表要重算; 助理里图片与多轮工具同现很少, 先不做);
 * 并发调度器那条路(没有检查点, 不需要)。
 * 出错会怎样: 文本不是前缀 ⇒ 不接, 一字节不改; 边界落不到 ⇒ 不接并打一行日志; 两种都只是少一段 KV 复用, 输出不变。 */
#include "server_internal.h"

/* 生成完调(v41_gen_end 释放 g 之前): 文本 = 渲染提示 + 吐出的全文; id = 提示 id + 吐出的 id(去掉没有文本的末尾 EOS、超出 max_tokens 没进正文的那一位) */
void v41_live_store(server *s, const job *j, const v41_gen *g) {
    v41_live_seq *L = &s->v41_live;
    free(L->text); free(L->ids); memset(L, 0, sizeof *L);
    const request *r = &j->req;
    if (!r->prompt_text || r->prompt.len < 1 || !g->ids) return;
    int ng = g->n_ids;
    size_t total = 0;
    for (int i = 0; i < ng; i++) {
        if (g->ids[i] == g->eos) { ng = i; break; }   /* EOS 之后不会再吐 */
        size_t pn = 0; char *p = ds4_token_text(s->engine, g->ids[i], &pn); free(p);
        total += pn;
    }
    while (ng > 0 && total > g->text.len) {   /* 超出 max_tokens 的那一位: 记了 id, 没进正文 */
        size_t pn = 0; char *p = ds4_token_text(s->engine, g->ids[ng - 1], &pn); free(p);
        total -= pn; ng--;
    }
    if (total != g->text.len) {
        server_log(DS4_LOG_WARNING, "ds4-server: ★V4.1 吐出的 id 拼不回正文(id 文本 %zu 字节, 正文 %zu), 这条序列不记★", total, g->text.len);
        return;
    }
    const size_t pl = strlen(r->prompt_text);
    L->text = xmalloc(pl + g->text.len + 1);
    memcpy(L->text, r->prompt_text, pl);
    if (g->text.len) memcpy(L->text + pl, g->text.ptr, g->text.len);
    L->text_len = pl + g->text.len; L->text[L->text_len] = '\0';
    L->ids = xmalloc(((size_t)r->prompt.len + (size_t)ng) * sizeof(int32_t));
    memcpy(L->ids, r->prompt.v, (size_t)r->prompt.len * sizeof(int32_t));
    if (ng) memcpy(L->ids + r->prompt.len, g->ids, (size_t)ng * sizeof(int32_t));
    L->n = r->prompt.len + ng;
    L->has_img = r->images != NULL;
}

/* 用记录 L 接进 r: 本条渲染文本以 L 的文本开头、重新分词有 token 边界正好落在那段末尾 ⇒ 提示 id = L 的 id + 边界之后重新分词的 id。
 * 返回 true = 换了。what = 日志里说是哪份记录。 */
static bool live_splice_with(server *s, request *r, const v41_live_seq *L, const char *what) {
    if (!L->ids || L->n < 1 || L->has_img) return false;
    const size_t pl = strlen(r->prompt_text);
    if (pl < L->text_len || memcmp(r->prompt_text, L->text, L->text_len) != 0) return false;
    size_t acc = 0; int b = -1;   /* b = 重新分词里第一个落在记下文本之外的 token 序号 */
    for (int i = 0; i <= r->prompt.len; i++) {
        if (acc == L->text_len) { b = i; break; }
        if (acc > L->text_len || i == r->prompt.len) break;
        size_t pn = 0; char *p = ds4_token_text(s->engine, r->prompt.v[i], &pn); free(p);
        acc += pn;
    }
    if (b < 0) {
        server_log(DS4_LOG_GENERATION, "ds4-server: V4.1 %s(%d token, %zu 字节)是本条提示的前缀, 但重新分词的边界落在 token 中间, 不接", what, L->n, L->text_len);
        return false;
    }
    const int rest = r->prompt.len - b;
    int32_t *nv = xmalloc(((size_t)L->n + (size_t)rest) * sizeof(int32_t));
    memcpy(nv, L->ids, (size_t)L->n * sizeof(int32_t));
    if (rest) memcpy(nv + L->n, r->prompt.v + b, (size_t)rest * sizeof(int32_t));
    ds4_tokens_free(&r->prompt);
    r->prompt.v = nv; r->prompt.len = r->prompt.cap = L->n + rest;
    server_log(DS4_LOG_GENERATION, "ds4-server: V4.1 提示沿用%s的 %d 个 token(重新分词是 %d 个)+ 新段 %d 个 = %d", what, L->n, b, rest, r->prompt.len);
    return true;
}

/* 生成前调(v41_gen_begin 之前, 提示 id 还没进 trace/监控): 条件齐了就把 j->req.prompt 换成 上一条的 id + 边界后重新分词的 id。
 * 两份记录(skippy/kv-reuse): ①上一条的提示 + 生成(接解码结束的槽 1, 更长, 先试); ②上一条提示到消息边界为止(接槽 2) ——
 * 上一条的生成没被带回来时(纠错重试 / 打断后追问), 本条历史里更早的助理轮仍是当初沿用进来的采样 id, 冷分词会在那里分叉,
 * 槽 2 就接不上; 所以边界之前也要沿用上一条真吃的 id。 */
void v41_live_splice(server *s, job *j) {
    request *r = &j->req;
    if (!r->prompt_text || r->images) return;
    if (!live_splice_with(s, r, &s->v41_live, "上一条序列")) live_splice_with(s, r, &s->v41_live_bnd, "上一条消息边界前");
}

/* 消息边界(skippy/kv-reuse): 提示以生成提示 "<｜Assistant｜>" + "</think>"/"<think>" 结尾时, b = 提示长 − 2 − margin。
 * 为什么要退 margin: 边界前一段是普通文本(用户正文 / "</tool_result>" —— 后者不是特殊 token, core_bpe.c special_token_at 只认
 * BOS/EOS/User/Assistant/System/think/DSML/图片), 下一条在它后面接的是 "\n\n" + 新消息(官方顺序合并进同一个 user 轮)而不是
 * <｜Assistant｜>, 预切分 + BPE 可能把最后一小段切成别的 token。退 16 个 token 就落在两次分词必然一致的区域里。
 * 不设的: 带图片(图片 span 展开后位置会变)、不是 chat、提示太短(< V41_BOUNDARY_MIN, 不值得一份检查点)。 */
enum { V41_BOUNDARY_MARGIN = 16, V41_BOUNDARY_MIN = 1024 };
int v41_live_boundary_pos(server *s, const job *j) {
    /* Opt-in (DS4_BOUNDARY_CKPT=1): the boundary pass costs about 1 s per request at 300k tokens on GB10. */
    static int enabled = -1;
    if (enabled < 0) { const char *e = getenv("DS4_BOUNDARY_CKPT"); enabled = e && e[0] == '1'; }
    if (!enabled) return 0;
    const request *r = &j->req;
    const int np = r->prompt.len;
    if (r->images || r->kind != REQ_CHAT || np < V41_BOUNDARY_MIN + V41_BOUNDARY_MARGIN + 2) return 0;
    if (r->prompt.v[np - 2] != ds4_token_assistant(s->engine)) return 0;
    size_t pn = 0; char *p = ds4_token_text(s->engine, r->prompt.v[np - 1], &pn);
    const bool think_tag = p && ((pn == 7 && !memcmp(p, "<think>", 7)) || (pn == 8 && !memcmp(p, "</think>", 8)));
    free(p);
    return think_tag ? np - 2 - V41_BOUNDARY_MARGIN : 0;
}

/* skippy/shared-prefix: the token position where "first system message + tool schemas" ends (r->shared_off bytes of
 * prompt_text), minus the same 16-token margin as the message boundary: what follows the boundary differs per session, so the
 * last few tokens before it may pre-tokenise differently; V41_BOUNDARY_MARGIN tokens back, every session tokenises identically.
 * The prompt ids' texts concatenate to prompt_text (splice relies on the same fact). Images expand only after this point. */
int v41_live_shared_pos(server *s, const job *j) {
    const request *r = &j->req;
    if (!r->shared_off || !r->prompt_text || r->kind != REQ_CHAT || r->shared_off >= strlen(r->prompt_text)) return 0;
    size_t acc = 0;
    int i = 0;
    for (; i < r->prompt.len && acc < r->shared_off; i++) {
        size_t pn = 0; char *p = ds4_token_text(s->engine, r->prompt.v[i], &pn); free(p);
        acc += pn;
    }
    if (acc < r->shared_off) return 0;
    const int b = i - V41_BOUNDARY_MARGIN;
    return b >= V41_BOUNDARY_MIN ? b : 0;
}

/* 引擎真在 b 处存了槽 2 之后调(ds4_engine_v41_last_boundary() > 0): 记下"本条提示的前 b 个 id + 它们对应的那段渲染文本"。
 * 文本长 = 整段渲染文本 − 后 np−b 个 token 的文本(只解码尾巴十几个 token; 提示 id 的文本拼起来就是渲染文本, splice 也靠这条)。
 * 尾巴文本对不上(不该发生)就不记, 只少一段复用。 */
void v41_live_store_boundary(server *s, const job *j, int b) {
    v41_live_seq *L = &s->v41_live_bnd;
    const request *r = &j->req;
    if (b <= 0 || b >= r->prompt.len || !r->prompt_text || r->images) return;
    const size_t pl = strlen(r->prompt_text);
    buf tail = {0};
    for (int i = b; i < r->prompt.len; i++) {
        size_t pn = 0; char *p = ds4_token_text(s->engine, r->prompt.v[i], &pn);
        ds4_buf_append(&tail, p, pn); free(p);
    }
    const bool ok = tail.len <= pl && (!tail.len || !memcmp(r->prompt_text + pl - tail.len, tail.ptr, tail.len));
    const size_t tl = pl - tail.len;
    ds4_buf_free(&tail);
    if (!ok) { server_log(DS4_LOG_WARNING, "ds4-server: ★V4.1 提示尾巴的 id 文本拼不回渲染文本, 消息边界记录不记★"); return; }
    free(L->text); free(L->ids); memset(L, 0, sizeof *L);
    L->text = xmalloc(tl + 1); memcpy(L->text, r->prompt_text, tl); L->text[tl] = '\0'; L->text_len = tl;
    L->ids = xmalloc((size_t)b * sizeof(int32_t)); memcpy(L->ids, r->prompt.v, (size_t)b * sizeof(int32_t));
    L->n = b;
}
