#include "sdpa.h"
#include <math.h>

void sdpattention(
    Buf *buf, int batch, int seq_len, int decode_start, int heads, int head_dim
){ 
    int q_seq_len = seq_len, k_seq_len = decode_start + seq_len;
    matmul_implicit_transpose(buf->q_t, buf->k_expand, buf->scores, batch, heads, q_seq_len, k_seq_len, head_dim);
    // causal mask: query row s sits at absolute position decode_start + s, so
    // it may only attend to key columns 0..decode_start + s. Future columns
    // are set to -INFINITY so they get zero probability after softmax.
    // (decode passes have q_seq_len == 1 and remain a no-op.)
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads; ++h) {
            for (int s = 0; s < q_seq_len; ++s) {
                float *row = buf->scores + (((b * heads + h) * q_seq_len) + s) * k_seq_len;
                const int limit = decode_start + s + 1;
                for (int k = limit; k < k_seq_len; ++k)
                    row[k] = -INFINITY;
            }
        }
    }
    softmax_last(buf->scores, buf->norm_scores, batch, heads, q_seq_len, k_seq_len);
    matmul_higher(buf->norm_scores, buf->v_expand, buf->attn_out, batch, heads, q_seq_len, k_seq_len, head_dim);
}