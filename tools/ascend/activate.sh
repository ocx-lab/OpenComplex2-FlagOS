# Source after activating the Python environment and the CANN toolkit.
# Leave ASCEND_RT_VISIBLE_DEVICES under launcher control.
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export FLAGCX_TORCH_BACKEND=flagos
export FLAGOS_DIST_STAGED_GLOO=0
export GEMS_VENDOR=ascend
unset FLAGOS_FORCE_BACKEND FLAGOS_DISABLE_CUDA_SHIM FLAGOS_DISABLE_FLAGGEMS_PY

# Keep the Torch-FL FlagGems dispatch table. Use native hosts for pointwise
# updates, embeddings, masks, fills and clamps. Pin the 910C numerical
# primitives below so the diffusion schedule and Wolfe steps are reproducible.
export FLAGOS_OP_embedding=flaggems FLAGOS_OP_clamp=flaggems
export FLAGOS_OP_add__Tensor=flaggems FLAGOS_OP_add___Tensor=ascend
export FLAGOS_OP_cat=ascend FLAGOS_OP_constant_pad_nd=ascend FLAGOS_OP_scatter__src=ascend
export FLAGOS_OP_mm=ascend FLAGOS_OP_bmm=ascend FLAGOS_OP_addmm=ascend
export FLAGOS_OP_native_layer_norm=ascend FLAGOS_OP__softmax=ascend FLAGOS_OP_silu=ascend
export FLAGOS_OP_arange=ascend FLAGOS_OP_log10=ascend FLAGOS_OP_sin=ascend FLAGOS_OP_cos=ascend
export FLAGOS_OP_dot=ascend FLAGOS_OP_addcmul_=ascend FLAGOS_OP_linalg_vector_norm=ascend
export FLAGOS_OP_reciprocal=ascend FLAGOS_OP_reciprocal_=ascend
export FLAGOS_OP_mean__dim=ascend FLAGOS_OP_sum=ascend FLAGOS_OP_sqrt=ascend
export FLAGOS_OP_div__Tensor=ascend FLAGOS_OP_div__Scalar=ascend
export FLAGOS_OP_div___Tensor=ascend FLAGOS_OP_div___Scalar=ascend
export FLAGOS_OP_sub__Tensor=ascend FLAGOS_OP_sub___Tensor=ascend FLAGOS_OP_rsub__Scalar=ascend
