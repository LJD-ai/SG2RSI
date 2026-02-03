# The following code is implemented with reference to (ControlNet)[https://github.com/lllyasviel/ControlNet]

import einops
import torch
import torch as th
import torch.nn as nn

from ldm.modules.diffusionmodules.util import (
    conv_nd,
    linear,
    zero_module,
    timestep_embedding,
)
import numpy as np
from einops import rearrange, repeat
from torchvision.utils import make_grid
from ldm.modules.attention import SpatialTransformer
from ldm.modules.diffusionmodules.openaimodel import UNetModel, TimestepEmbedSequential, ResBlock, Downsample, \
    AttentionBlock
from ldm.models.diffusion.ddpm import LatentDiffusion
from ldm.util import log_txt_as_img, exists, instantiate_from_config, log_bbox_as_image, log_sg_as_image
from ldm.util import default, ismap, isimage, mean_flat, count_params
from ldm.models.diffusion.ddim import DDIMSampler
from modules.scene_graph_conditioner import SceneGraphConditioner


class SG2RSI(LatentDiffusion):
    def __init__(self, condition_tokenizer, use_scene_graph=False,
                 sg_conditioner_config=None,align_loss_weight=0.1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.condition_tokenizer = instantiate_from_config(condition_tokenizer)
        # self.mask_attention = instantiate_from_config(mask_attention)
        self.control_scales = [1.0] * 13

        self.use_scene_graph = use_scene_graph
        self.align_loss_weight = align_loss_weight
        if self.use_scene_graph:
            print("BLDM is configured to use Scene Graph Conditioning.")
            self.sg_conditioner = instantiate_from_config(sg_conditioner_config)

    @torch.no_grad()
    def get_input(self, batch, k, bs=None, *args, **kwargs):
        x, c = super().get_input(batch, self.first_stage_key, *args, **kwargs)
        input_images = batch['jpg']
        if bs is not None:
            input_images = input_images[:bs]
        input_images = input_images.to(self.device).to(memory_format=torch.contiguous_format).float()

        if len(batch['bboxes']) != 0:
            bboxes = batch['bboxes']
            if bs is not None:
                bboxes = bboxes[:bs]
            bboxes = bboxes.to(self.device)
            bboxes = bboxes.to(memory_format=torch.contiguous_format).float()
        else:
            bboxes = torch.zeros(1, 1).to(self.device).to(memory_format=torch.contiguous_format).float()

        if len(batch['category_conditions']) != 0:
            category_conditions = batch['category_conditions']
            if bs is not None:
                category_conditions = category_conditions[:bs]
            category_conditions = category_conditions.to(self.device)
            category_conditions = category_conditions.to(memory_format=torch.contiguous_format).float()
        else:
            category_conditions = torch.zeros(1, 1).to(self.device).to(memory_format=torch.contiguous_format).float()

        if len(batch['mask_conditions']) != 0:
            mask_conditions = batch['mask_conditions']
            if bs is not None:
                mask_conditions = mask_conditions[:bs]
            mask_conditions = mask_conditions.to(self.device).to(memory_format=torch.contiguous_format).float()
        else:
            mask_conditions = torch.zeros(1, 1, 1).to(self.device).to(memory_format=torch.contiguous_format).float()

        if len(batch['mask_vector']) != 0:
            mask_vector = batch['mask_vector']
            if bs is not None:
                mask_vector = mask_vector[:bs]
            mask_vector = mask_vector.to(self.device).to(memory_format=torch.contiguous_format).float()
        else:
            mask_vector = torch.zeros(1, 1, 1).to(self.device).to(memory_format=torch.contiguous_format).float()

        return_dict = dict(
            c_crossattn=[c],
            bbox_control=[bboxes],
            category_control=[category_conditions],
            mask_control=[mask_conditions],
            mask_vector=[mask_vector],
            input_images=input_images
        )

        # Process scene graph data
        if self.use_scene_graph:
            sg_keys = [
                'scene_graph_nodes',
                'scene_graph_nodes_desc',
                'scene_graph_geom_attr',
                'scene_graph_edge_index',
                'scene_graph_edge_attr',
                'scene_graph_node_mask',
                'scene_graph_edge_mask',
                'scene_graph_node_type',
                'scene_graph_c_global',
                'scene_graph_c_global_desc'
            ]

            for key in sg_keys:
                if key in batch:
                    data = batch[key]
                    if bs is not None:
                        data = data[:bs]
                    return_dict[key.replace('scene_graph_', 'sg_')] = data.to(self.device)
                else:
                    return_dict[key.replace('scene_graph_', 'sg_')] = None

        return x, return_dict

    def apply_model(self, x_noisy, t, cond, *args, **kwargs):
        assert isinstance(cond, dict)
        diffusion_model = self.model.diffusion_model
        cond_txt = torch.cat(cond['c_crossattn'], 1)
        category_control = cond['category_control']
        mask_control = cond['mask_control']
        bbox_control = cond['bbox_control']
        mask_vector = cond['mask_vector']

        if isinstance(category_control[0], list):
            category_control = category_control[0]

        bbox_control_tokens = self.condition_tokenizer(text_embeddings=category_control, masks=mask_vector,
                                                       boxes=bbox_control)

        # Scene graph control generation
        H_nodes = None
        h_global = None
        sg_node_type = None

        if self.use_scene_graph and 'sg_nodes' in cond and cond['sg_nodes'] is not None:
            sg_nodes = cond['sg_nodes']
            sg_nodes_desc = cond['sg_nodes_desc']
            sg_geom = cond['sg_geom_attr']
            sg_edge_index = cond['sg_edge_index']
            sg_edge_attr = cond['sg_edge_attr']
            sg_node_mask = cond['sg_node_mask']
            sg_edge_mask = cond['sg_edge_mask']
            sg_node_type = cond['sg_node_type']
            sg_c_global = cond['sg_c_global']
            sg_c_global_desc = cond['sg_c_global_desc']

            if 'H_nodes_precomputed' in cond and 'h_global_precomputed' in cond:
                H_nodes = cond['H_nodes_precomputed']
                h_global = cond['h_global_precomputed']

            else:
                with torch.no_grad():
                    H_nodes, h_global, _ = self.sg_conditioner(
                        node_feat=sg_nodes,
                        node_feat_desc = sg_nodes_desc,
                        geom_feat=sg_geom,
                        edge_index=sg_edge_index,
                        edge_attr=sg_edge_attr,
                        node_mask=sg_node_mask,
                        edge_mask=sg_edge_mask,
                        node_type=sg_node_type,
                        c_global=sg_c_global,
                        c_global_desc=sg_c_global_desc,
                        input_images = None
                    )

        else:
            final_control = bbox_control_tokens
            final_context = cond_txt

        eps = diffusion_model(x=x_noisy, timesteps=t, context=cond_txt, control=bbox_control_tokens,
                              category_control=category_control, mask_control=mask_control, sg_node_type=sg_node_type,h_nodes=H_nodes,h_global=h_global)

        return eps


    def p_losses(self, x_start, cond, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)

        align_loss_val = torch.tensor(0.0, device=self.device)
        if self.use_scene_graph and 'sg_nodes' in cond and cond['sg_nodes'] is not None:
            sg_nodes = cond['sg_nodes']
            sg_nodes_desc = cond['sg_nodes_desc']
            sg_geom = cond['sg_geom_attr']
            sg_edge_index = cond['sg_edge_index']
            sg_edge_attr = cond['sg_edge_attr']
            sg_node_mask = cond['sg_node_mask']
            sg_edge_mask = cond['sg_edge_mask']
            sg_node_type = cond['sg_node_type']
            sg_c_global = cond['sg_c_global']
            sg_c_global_desc = cond['sg_c_global_desc']
            input_images = cond['input_images']

            H_nodes, h_global, align_loss = self.sg_conditioner(
                node_feat=sg_nodes,
                node_feat_desc = sg_nodes_desc,
                geom_feat=sg_geom,
                edge_index=sg_edge_index,
                edge_attr=sg_edge_attr,
                node_mask=sg_node_mask,
                edge_mask=sg_edge_mask,
                node_type=sg_node_type,
                c_global=sg_c_global,
                c_global_desc=sg_c_global_desc,
                input_images = input_images
            )
            align_loss_val = align_loss
            cond['H_nodes_precomputed'] = H_nodes
            cond['h_global_precomputed'] = h_global

        model_output = self.apply_model(x_noisy, t, cond)

        loss_dict = {}
        prefix = 'train' if self.training else 'val'

        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        else:
            raise NotImplementedError()

        loss_simple = self.get_loss(model_output, target, mean=False).mean([1, 2, 3])
        loss_dict.update({f'{prefix}/loss_simple': loss_simple.mean()})

        self.logvar = self.logvar.to(self.device)
        logvar_t = self.logvar[t].to(self.device)
        loss = loss_simple / torch.exp(logvar_t) + logvar_t
        if self.learn_logvar:
            loss_dict.update({f'{prefix}/loss_gamma': loss.mean()})
            loss_dict.update({'logvar': self.logvar.data.mean()})

        loss = self.l_simple_weight * loss.mean()

        loss_vlb = self.get_loss(model_output, target, mean=False).mean(dim=(1, 2, 3))
        loss_vlb = (self.lvlb_weights[t] * loss_vlb).mean()
        loss_dict.update({f'{prefix}/loss_vlb': loss_vlb})
        loss += (self.original_elbo_weight * loss_vlb)

        if self.use_scene_graph:
            # Record original loss
            loss_dict.update({f'{prefix}/loss_diff_only': loss.clone().detach()})
            loss_dict.update({f'{prefix}/loss_align': align_loss_val})

            # Total loss = diffusion loss + weight * alignment loss
            loss = loss + (self.align_loss_weight * align_loss_val)

        loss_dict.update({f'{prefix}/loss': loss})

        return loss, loss_dict


    @torch.no_grad()
    def get_unconditional_conditioning(self, N):
        return self.get_learned_conditioning([""] * N)

    @torch.no_grad()
    def log_images(self, batch, N=4, n_row=2, sample=True, ddim_steps=50, ddim_eta=0.0, return_keys=None,
                   quantize_denoised=True, inpaint=True, plot_denoise_rows=True, plot_progressive_rows=True,
                   plot_diffusion_rows=True, unconditional_guidance_scale=9.0, unconditional_guidance_label=None,
                   use_ema_scope=True, **kwargs):
        use_ddim = ddim_steps is not None

        log = dict()
        z, c_dict = self.get_input(batch, self.first_stage_key, bs=N)
        category_control = c_dict['category_control'][:N]
        bbox_control = c_dict["bbox_control"][0][:N]
        mask_control = c_dict["mask_control"][0][:N]
        mask_vector = c_dict["mask_vector"][0][:N]

        c = c_dict["c_crossattn"][0][:N]
        if self.use_scene_graph:
            sg_nodes = c_dict.get('sg_nodes')
            sg_nodes_desc = c_dict.get('sg_nodes_desc')
            sg_geom = c_dict.get('sg_geom_attr')
            sg_edge_index = c_dict.get('sg_edge_index')
            sg_edge_attr = c_dict.get('sg_edge_attr')
            sg_node_mask = c_dict.get('sg_node_mask')
            sg_edge_mask = c_dict.get('sg_edge_mask')
            sg_node_type = c_dict.get('sg_node_type')
            sg_c_global = c_dict.get('sg_c_global')
            sg_c_global_desc = c_dict.get('sg_c_global_desc')

        N = min(z.shape[0], N)
        n_row = min(z.shape[0], n_row)
        log["reconstruction"] = self.decode_first_stage(z)
        log["conditioning"] = log_txt_as_img((512, 512), batch[self.cond_stage_key], size=16)
        log["bbox_images"] = log_bbox_as_image(bbox_control)

        if plot_diffusion_rows:
            diffusion_row = list()
            z_start = z[:n_row]
            for t in range(self.num_timesteps):
                if t % self.log_every_t == 0 or t == self.num_timesteps - 1:
                    t = repeat(torch.tensor([t]), '1 -> b', b=n_row)
                    t = t.to(self.device).long()
                    noise = torch.randn_like(z_start)
                    z_noisy = self.q_sample(x_start=z_start, t=t, noise=noise)
                    diffusion_row.append(self.decode_first_stage(z_noisy))

            diffusion_row = torch.stack(diffusion_row)
            diffusion_grid = rearrange(diffusion_row, 'n b c h w -> b n c h w')
            diffusion_grid = rearrange(diffusion_grid, 'b n c h w -> (b n) c h w')
            diffusion_grid = make_grid(diffusion_grid, nrow=diffusion_row.shape[0])
            log["diffusion_row"] = diffusion_grid

        # Build cond dictionary for sampling
        cond = {
            "c_crossattn": [c],
            "bbox_control": [bbox_control],
            "category_control": [category_control],
            "mask_control": [mask_control],
            "mask_vector": [mask_vector]
        }

        # Add scene graph data to cond dictionary
        if self.use_scene_graph and sg_nodes is not None:
            cond['sg_nodes'] = sg_nodes
            cond['sg_nodes_desc'] = sg_nodes_desc
            cond['sg_geom_attr'] = sg_geom
            cond['sg_edge_index'] = sg_edge_index
            cond['sg_edge_attr'] = sg_edge_attr
            cond['sg_node_mask'] = sg_node_mask
            cond['sg_edge_mask'] = sg_edge_mask
            cond['sg_node_type'] = sg_node_type
            cond['sg_c_global'] = sg_c_global
            cond['sg_c_global_desc'] = sg_c_global_desc

            log["scene_graph"] = log_sg_as_image(
                sg_nodes_embeds=sg_nodes,
                sg_geom=sg_geom,
                sg_edge_index=sg_edge_index,
                sg_node_mask=sg_node_mask
            )

        if sample:
            samples, z_denoise_row = self.sample_log(cond=cond,
                                                     batch_size=N, ddim=use_ddim,
                                                     ddim_steps=ddim_steps, eta=ddim_eta)
            x_samples = self.decode_first_stage(samples)
            log["samples"] = x_samples
            if plot_denoise_rows:
                denoise_grid = self._get_denoise_row_from_list(z_denoise_row['pred_x0'])
                log["denoise_row"] = denoise_grid

        if unconditional_guidance_scale > 1.0:
            uc_cross = self.get_unconditional_conditioning(N)
            uc_full = cond.copy()
            uc_full['c_crossattn'] = [uc_cross]
            samples_cfg, _ = self.sample_log(cond=cond,
                                             batch_size=N, ddim=use_ddim,
                                             ddim_steps=ddim_steps, eta=ddim_eta,
                                             unconditional_guidance_scale=unconditional_guidance_scale,
                                             unconditional_conditioning=uc_full,
                                             )
            x_samples_cfg = self.decode_first_stage(samples_cfg)
            log[f"samples_cfg_scale_{unconditional_guidance_scale:.2f}"] = x_samples_cfg

        return log

    @torch.no_grad()
    def sample_log(self, cond, batch_size, ddim, ddim_steps, **kwargs):
        ddim_sampler = DDIMSampler(self)
        shape = (self.channels, self.image_size, self.image_size)
        samples, intermediates = ddim_sampler.sample(ddim_steps, batch_size, shape, cond, verbose=False, **kwargs)
        return samples, intermediates

    def configure_optimizers(self):
        trainable_names = []
        model_name = []
        lr = self.learning_rate
        params = list(self.condition_tokenizer.parameters())

        for name, p in self.model.named_parameters():
            model_name.append(name)
            if "transformer_blocks" in name:
                params.append(p)
                trainable_names.append(name)
            if 'foreground_attention' in name or 'background_attention' in name:
                params.append(p)
                trainable_names.append(name)

        if self.use_scene_graph:
            print("Adding SceneGraphConditioner trainable parameters to optimizer...")
            sg_params_count = 0
            for name, p in self.sg_conditioner.named_parameters():
                if p.requires_grad:
                    params.append(p)
                    sg_params_count += 1
            print(f"Total trainable tensors added from SG Conditioner: {sg_params_count}")

        opt = torch.optim.AdamW(params, lr=lr)
        return opt

    def low_vram_shift(self, is_diffusing):
        if is_diffusing:
            self.model = self.model.cuda()
            self.condition_tokenizer = self.control_model.cuda()
            self.first_stage_model = self.first_stage_model.cpu()
            self.cond_stage_model = self.cond_stage_model.cpu()
        else:
            self.model = self.model.cpu()
            self.condition_tokenizer = self.control_model.cpu()
            self.first_stage_model = self.first_stage_model.cuda()
            self.cond_stage_model = self.cond_stage_model.cuda()