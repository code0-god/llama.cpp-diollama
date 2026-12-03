#include "ggml-dio.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local int last_layer = -1;
static const char * const names[] = {
    [GGML_OP_NONE] = "op.none",
    [GGML_OP_DUP] = "op.dup",
    [GGML_OP_ADD] = "op.add",
    [GGML_OP_ADD_ID] = "op.add_id",
    [GGML_OP_ACC] = "op.acc",
    [GGML_OP_SUB] = "op.sub",
    [GGML_OP_MUL] = "op.mul",
    [GGML_OP_DIV] = "op.div",
    [GGML_OP_SQR] = "op.sqr",
    [GGML_OP_SQRT] = "op.sqrt",
    [GGML_OP_LOG] = "op.log",
    [GGML_OP_SIN] = "op.sin",
    [GGML_OP_COS] = "op.cos",
    [GGML_OP_SUM] = "op.sum",
    [GGML_OP_SUM_ROWS] = "op.sum_rows",
    [GGML_OP_CUMSUM] = "op.cumsum",
    [GGML_OP_MEAN] = "op.mean",
    [GGML_OP_ARGMAX] = "op.argmax",
    [GGML_OP_COUNT_EQUAL] = "op.count_equal",
    [GGML_OP_REPEAT] = "op.repeat",
    [GGML_OP_REPEAT_BACK] = "op.repeat_back",
    [GGML_OP_CONCAT] = "op.concat",
    [GGML_OP_SILU_BACK] = "op.silu_back",
    [GGML_OP_NORM] = "op.norm",
    [GGML_OP_RMS_NORM] = "op.rms_norm",
    [GGML_OP_RMS_NORM_BACK] = "op.rms_norm_back",
    [GGML_OP_GROUP_NORM] = "op.group_norm",
    [GGML_OP_L2_NORM] = "op.l2_norm",
    [GGML_OP_MUL_MAT] = "op.mul_mat",
    [GGML_OP_MUL_MAT_ID] = "op.mul_mat_id",
    [GGML_OP_OUT_PROD] = "op.out_prod",
    [GGML_OP_SCALE] = "op.scale",
    [GGML_OP_SET] = "op.set",
    [GGML_OP_CPY] = "op.cpy",
    [GGML_OP_CONT] = "op.cont",
    [GGML_OP_RESHAPE] = "op.reshape",
    [GGML_OP_VIEW] = "op.view",
    [GGML_OP_PERMUTE] = "op.permute",
    [GGML_OP_TRANSPOSE] = "op.transpose",
    [GGML_OP_GET_ROWS] = "op.get_rows",
    [GGML_OP_GET_ROWS_BACK] = "op.get_rows_back",
    [GGML_OP_SET_ROWS] = "op.set_rows",
    [GGML_OP_DIAG] = "op.diag",
    [GGML_OP_SOFT_MAX] = "op.soft_max",
    [GGML_OP_SOFT_MAX_BACK] = "op.soft_max_back",
    [GGML_OP_ROPE] = "op.rope",
    [GGML_OP_ROPE_BACK] = "op.rope_back",
    [GGML_OP_CLAMP] = "op.clamp",
    [GGML_OP_CONV_TRANSPOSE_1D] = "op.conv_transpose_1d",
    [GGML_OP_IM2COL] = "op.im2col",
    [GGML_OP_IM2COL_BACK] = "op.im2col_back",
    [GGML_OP_IM2COL_3D] = "op.im2col_3d",
    [GGML_OP_COL2IM_1D] = "op.col2im_1d",
    [GGML_OP_CONV_2D] = "op.conv_2d",
    [GGML_OP_CONV_3D] = "op.conv_3d",
    [GGML_OP_CONV_2D_DW] = "op.conv_2d_dw",
    [GGML_OP_CONV_TRANSPOSE_2D] = "op.conv_transpose_2d",
    [GGML_OP_POOL_1D] = "op.pool_1d",
    [GGML_OP_POOL_2D] = "op.pool_2d",
    [GGML_OP_POOL_2D_BACK] = "op.pool_2d_back",
    [GGML_OP_UPSCALE] = "op.upscale",
    [GGML_OP_PAD] = "op.pad",
    [GGML_OP_PAD_REFLECT_1D] = "op.pad_reflect_1d",
    [GGML_OP_ROLL] = "op.roll",
    [GGML_OP_ARANGE] = "op.arange",
    [GGML_OP_TIMESTEP_EMBEDDING] = "op.timestep_embedding",
    [GGML_OP_ARGSORT] = "op.argsort",
    [GGML_OP_TOP_K] = "op.top_k",
    [GGML_OP_LEAKY_RELU] = "op.leaky_relu",
    [GGML_OP_TRI] = "op.tri",
    [GGML_OP_FILL] = "op.fill",
    [GGML_OP_FLASH_ATTN_EXT] = "op.flash_attn_ext",
    [GGML_OP_FLASH_ATTN_BACK] = "op.flash_attn_back",
    [GGML_OP_SSM_CONV] = "op.ssm_conv",
    [GGML_OP_SSM_SCAN] = "op.ssm_scan",
    [GGML_OP_WIN_PART] = "op.win_part",
    [GGML_OP_WIN_UNPART] = "op.win_unpart",
    [GGML_OP_GET_REL_POS] = "op.get_rel_pos",
    [GGML_OP_ADD_REL_POS] = "op.add_rel_pos",
    [GGML_OP_RWKV_WKV6] = "op.rwkv_wkv6",
    [GGML_OP_GATED_LINEAR_ATTN] = "op.gated_linear_attn",
    [GGML_OP_RWKV_WKV7] = "op.rwkv_wkv7",
    [GGML_OP_SOLVE_TRI] = "op.solve_tri",
    [GGML_OP_GATED_DELTA_NET] = "op.gated_delta_net",
    [GGML_OP_LIGHTNING_INDEXER] = "op.lightning_indexer",
    [GGML_OP_DSV4_HC_COMB] = "op.dsv4_hc_comb",
    [GGML_OP_DSV4_HC_PRE] = "op.dsv4_hc_pre",
    [GGML_OP_DSV4_HC_POST] = "op.dsv4_hc_post",
    [GGML_OP_TOP_K_MASK] = "op.top_k_mask",
    [GGML_OP_UNARY] = "op.unary",
    [GGML_OP_MAP_CUSTOM1] = "op.map_custom1",
    [GGML_OP_MAP_CUSTOM2] = "op.map_custom2",
    [GGML_OP_MAP_CUSTOM3] = "op.map_custom3",
    [GGML_OP_CUSTOM] = "op.custom",
    [GGML_OP_CROSS_ENTROPY_LOSS] = "op.cross_entropy_loss",
    [GGML_OP_CROSS_ENTROPY_LOSS_BACK] = "op.cross_entropy_loss_back",
    [GGML_OP_OPT_STEP_ADAMW] = "op.opt_step_adamw",
    [GGML_OP_OPT_STEP_SGD] = "op.opt_step_sgd",
    [GGML_OP_GLU] = "op.glu",
    [GGML_OP_SLEEP] = "op.sleep",
    [GGML_OP_SIGMOID_BACK] = "op.sigmoid_back",
};
_Static_assert(sizeof(names)/sizeof(names[0]) == GGML_OP_COUNT, "update DioLlama op names");
static int layer_from_name(const char * name) {
    const char * end = name + strlen(name);
    const char * suffix = end;
    while (suffix != name && (unsigned) (suffix[-1] - '0') <= 9) {
        --suffix;
    }
    if (suffix == end || suffix == name || suffix[-1] != '-') {
        return -1;
    }
    int layer = 0;
    for (const char * p = suffix; p != end; ++p) {
        const int digit = *p - '0';
        if (layer > (INT_MAX - digit) / 10) {
            return -1;
        }
        layer = layer * 10 + digit;
    }
    return layer;
}
void ggml_dio_enter(const struct ggml_tensor * node) {
    int layer = layer_from_name(node->name);
    if (layer >= 0 && layer != last_layer) {
        dio_layer((uint32_t)layer);
        last_layer = layer;
    }
}
void ggml_dio_reset(void) { last_layer = -1; }
void ggml_dio_close(void) {}
bool ggml_dio_begin(const struct ggml_tensor * node, int index) {
    static _Thread_local int enabled = -1;
    if (enabled < 0) {
        const char * value = getenv("GGML_DIO_OPS");
        enabled = value && !strcmp(value, "1");
    }
    if (enabled) {
        dio_span_begin(names[node->op]);
        dio_metric("op.node", index);
    }
    return enabled != 0;
}
void ggml_dio_end(const struct ggml_tensor * node) { dio_span_end(names[node->op]); }
