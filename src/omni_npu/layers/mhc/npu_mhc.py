# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch
import torch_npu
from torch import nn
from transformers import PretrainedConfig

from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.logger import init_logger

from omni_npu.v1.utils import on_ascend950

from npu_ai_infra_mhc_sandwich_norm_post_preonly import npu_ai_infra_mhc_sandwich_norm_post_preonly

logger = init_logger(__name__)
try:
    import omni_training_custom_ops
except ImportError as e:
    logger.warning(f"Failed to import omni_training_custom_ops: {e}")
except Exception as e:
    logger.warning(f"Error occurred while importing omni_training_custom_ops: {e}")

class NPUmHC(torch.nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        pre_only: bool = False,
        prefix: str = "",
    ):
        super().__init__()
        self.num_stream = config.mhc_num_stream
        self.hidden_size = config.hidden_size
        self.norm_eps = config.rms_norm_eps
        self.mhc_recur_norm = config.mhc_recur_norm
        self.hc_eps = 1e-6
        assert config.mhc_use_gamma
        self.pre_only = pre_only
        self.on_ascend950 = on_ascend950()

        if not self.pre_only:
            self.branch_alpha = torch.nn.Parameter(
                torch.empty(3, dtype=torch.float32)
            )
            self.branch_beta = torch.nn.Parameter(
                torch.empty(self.num_stream * (self.num_stream + 2), dtype=torch.float32)
            ) 
        else:
            self.branch_alpha_pre = torch.nn.Parameter(
                torch.empty(1, dtype=torch.float32)
            )
            self.branch_beta_pre = torch.nn.Parameter(
                torch.empty(self.num_stream, dtype=torch.float32)
            )

        self.phi = ReplicatedLinear(
            self.hidden_size * self.num_stream,
            output_size=self.num_stream if self.pre_only \
                        else (self.num_stream + 2) * self.num_stream,
            bias=False,
            prefix=f"{prefix}.phi",
            params_dtype=torch.float32,
        )

        self.norm_gamma = torch.nn.Parameter(
            torch.empty(self.hidden_size * self.num_stream, dtype=torch.float32)
        )

    def _mhc_pre_naive(self, hidden_states: torch.Tensor):
        shape, dtype = hidden_states.size(), hidden_states.dtype
        hidden_states = hidden_states.flatten(-2).float()
        rsqrt = torch.rsqrt(
            hidden_states.square().mean(-1, keepdim=True) + self.norm_eps,
        )
        mixes = torch.nn.functional.linear(
            hidden_states * rsqrt * self.norm_gamma,
            self.phi.weight,
        )
        h_pre, h_post, h_res = mixes.split(
            [self.num_stream, self.num_stream, self.num_stream**2], dim=-1,
        )

        h_pre = torch.nn.functional.sigmoid(
            h_pre * self.branch_alpha_pre + self.branch_beta_pre
        ) + self.hc_eps
        h_post = 2 * torch.nn.functional.sigmoid(
            h_post * self.branch_alpha_post + self.branch_beta_post
        )
        h_res = h_res.unflatten(-1, (self.num_stream, self.num_stream)) * self.branch_alpha_res \
                    + self.branch_beta_res.view(self.num_stream, self.num_stream)
        hidden_states = torch.sum(
            h_pre.unsqueeze(-1) * hidden_states.view(shape), dim=-2,
        ).to(dtype)
        return hidden_states, h_post, h_res

    def _mhc_sinkhorn_naive(self, h_res: torch.Tensor):
        h_res = h_res.softmax(-1) + self.hc_eps

        # === Step 1: Initial Col Norm ===
        col_sum = h_res.sum(-2, keepdim=True) + self.hc_eps
        h_res = h_res / col_sum

        # === Step 2: Loop ===
        for _ in range(self.mhc_recur_norm - 1):
            # Row Norm
            row_sum = h_res.sum(-1, keepdim=True) + self.hc_eps
            h_res = h_res / row_sum

            # Col Norm
            col_sum = h_res.sum(-2, keepdim=True) + self.hc_eps
            h_res = h_res / col_sum

        return h_res

    def _mhc_post_naive(
            self,
            hidden_states: torch.Tensor,
            h_post: torch.Tensor,
            residual: torch.Tensor,
            h_res: torch.Tensor,
    ):
        hidden_states = (
            h_post.unsqueeze(-1) * hidden_states.unsqueeze(-2) \
            + torch.sum(h_res.unsqueeze(-1) * residual.unsqueeze(-2), dim=-3)
        ).to(hidden_states.dtype)
        return hidden_states

    def mhc_pre(
        self,
        hidden_states: torch.Tensor,
    ):
        if self.pre_only:
            dtype = hidden_states.dtype
            hidden_states = hidden_states.view(-1, self.hidden_size * self.num_stream)
            hidden_states = hidden_states.float()
            rsqrt = torch.rsqrt(hidden_states.square().mean(-1, keepdim=True) + self.norm_eps)
    
            hpre_weight = self.phi(
                hidden_states *
                rsqrt *
                self.norm_gamma.view(1, self.hidden_size * self.num_stream),
            )[0]

            hpre_weight = torch.nn.functional.sigmoid(
                hpre_weight * self.branch_alpha_pre
                + self.branch_beta_pre.view(1, self.num_stream)
            )
            hpre_weight = hpre_weight.view(-1, self.num_stream, 1)
            hidden_states = hidden_states.view(-1, self.num_stream, self.hidden_size)
            hidden_states = torch.sum(
                hpre_weight * hidden_states,
                dim=1
            )
            hidden_states = hidden_states.view(-1, self.hidden_size)
            hidden_states = hidden_states.to(dtype)
            h_post = None
            h_res = None
        else:
            hidden_states = hidden_states.view(-1, self.num_stream, self.hidden_size)

            if not self.on_ascend950:
                phi_weight = self.phi.weight * self.norm_gamma
                hidden_states, h_post, h_res, _, _, _ = \
                    torch.ops.custom.npu_manifold_constrained_hyper_connection_pre(
                        hidden_states,
                        phi_weight,
                        self.branch_alpha,
                        self.branch_beta,
                        gamma=None,
                        norm_eps=self.hc_eps,
                        hc_eps=self.hc_eps,
                )
            else:
                hidden_states, h_post, h_res, _, _, _ = torch_npu.npu_mhc_pre(
                    hidden_states,
                    self.phi.weight,
                    self.branch_alpha,
                    self.branch_beta,
                    gamma=self.norm_gamma.view(self.num_stream, -1),
                    out_flag=0,
                )
            
        return hidden_states, h_post, h_res

    def mhc_sinkhorn(
        self,
        h_res: torch.Tensor,
    ):
        if self.pre_only:
            return h_res

        if not self.on_ascend950:
            h_res, _, _ = torch.ops.custom.npu_sinkhorn(
                h_res,
                eps=self.hc_eps,
                num_iters=self.mhc_recur_norm,
            )
        else:
            h_res, _, _ = torch_npu.npu_mhc_sinkhorn(
                h_res,
                eps=self.hc_eps,
                num_iters=self.mhc_recur_norm,
                out_flag=0,
            )

        return h_res

    def mhc_post(
            self,
            hidden_states: torch.Tensor,
            h_post: torch.Tensor,
            residual: torch.Tensor,
            h_res: torch.Tensor,
    ):
        if self.pre_only:
            return residual

        residual = residual.view(-1, self.num_stream, self.hidden_size)
        if not self.on_ascend950:
            hidden_states = torch.ops.custom.npu_ai_infra_manifold_constrained_hyper_connection_post(
                residual,
                h_res,
                hidden_states,
                h_post,
            )
        else:
            hidden_states = torch_npu.npu_mhc_post(
                residual,
                h_res,
                hidden_states,
                h_post,
            )
        
        hidden_states = hidden_states.view(-1, self.num_stream * self.hidden_size)

        return hidden_states

class MHCFusedBridge:
    """Unified fused bridge for all three MHC fusion patterns.

    Encapsulates the sequence:
        post_norm -> mhc_post -> [block_post_norm] -> pre_mhc.mhc_pre -> pre_norm

    Parameters
    ----------
    post_norm:
        Norm applied to the sub-module output before mhc_post.
        Case 1: post_attention_layernorm
        Case 2/End: post_mlp_layernorm
    post_mhc:
        NPUmHC instance whose mhc_post() combines the sub-module output
        with the multi-stream residual.
        Case 1: attn_mhc_module
        Case 2/End: mlp_mhc_module
    block_post_norm:
        Optional norm inserted after mhc_post (SandwichNorm post-block norm).
        None when the layer has no block_post_layernorm.
    mhc_num_stream, hidden_size:
        Shape scalars required for the reshape around block_post_norm.
        Ignored when block_post_norm is None.
    pre_mhc:
        NPUmHC instance whose mhc_pre() splits hidden_states back into
        per-stream representation and produces h_post / h_res side outputs.
        Case 1: mlp_mhc_module
        Case 2: next_layer.attn_mhc_module
        End:    merge_mhc_module  (pre_only=True => h_post/h_res are None)
    pre_norm:
        Norm applied to the mhc_pre output before passing it to the next
        sub-module.
        Case 1: pre_mlp_layernorm
        Case 2: next_layer.input_layernorm
        End:    model.norm  (final RMSNorm)
    """

    def __init__(
        self,
        post_norm,
        post_mhc,
        block_post_norm,
        mhc_num_stream,
        hidden_size,
        pre_mhc,
        pre_norm,
        hidden_only,
    ) -> None:
        self.post_norm       = post_norm
        self.post_mhc        = post_mhc
        self.block_post_norm = block_post_norm
        self.mhc_num_stream  = mhc_num_stream
        self.hidden_size     = hidden_size
        self.pre_mhc         = pre_mhc
        self.pre_norm        = pre_norm
        self.hidden_only     = hidden_only

    def __call__(
        self,
        hidden_states: torch.Tensor,
        h_post:     torch.Tensor,
        residual:   torch.Tensor,
        h_res:      torch.Tensor,
    ) -> tuple:
        
        hidden_states, residual = npu_ai_infra_mhc_sandwich_norm_post_preonly(
            hidden_states,
            residual,
            h_post,
            h_res,
            self.pre_mhc.phi.weight[:self.mhc_num_stream] * self.pre_mhc.norm_gamma,
            self.pre_mhc.branch_alpha_pre,
            self.pre_mhc.branch_beta_pre,
            self.post_norm.weight.float(),
            self.pre_norm.weight.float(),
            self.block_post_norm.weight.float() if self.block_post_norm is not None else None,
            norm_eps=self.pre_mhc.norm_eps,
            hc_eps=self.pre_mhc.hc_eps,
        )

        if self.hidden_only:
            return hidden_states, None, None, None
        else:
            _, h_post, h_res = self.pre_mhc.mhc_pre(
                residual,
            )
            return hidden_states, residual, h_post, h_res