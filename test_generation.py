import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from default_config import cfg as config
from modules.guidance.threed_universal_guidance import make_guidance
from models.latent_points_ada_localprior import PVCNN2Prior as LocalPrior
from models.vae_adain import Model as VAE
from utils.diffusion_pvd import DiffusionDiscretized
from utils.model_helper import import_model

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--category", default="airplane")
    parser.add_argument("--output_dir", default="./guidance_results_3/")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--manual-seed", type=int, default=42)

    '''guidance'''

    parser.add_argument("--guidance_mode", choices=("baseline", "reflection", "rotation"), default="baseline")
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--guidance-every", type=int, default=1)
    parser.add_argument("--plane-normal", default="1,0,0")
    parser.add_argument("--plane-point", default="0,0,0")
    parser.add_argument("--rotation-axis", default="0,1,0")
    parser.add_argument("--rotation-center", default="0,0,0")
    parser.add_argument("--rotation-order", type=int, default=2)
    parser.add_argument("--verbose_guidance", action="store_true")
    return parser.parse_args()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_guidance(opt):
    return make_guidance(
        kind=opt.guidance_mode,
        scale=opt.guidance_scale,
        plane_normal=parse_vector(opt.plane_normal),
        plane_point=parse_vector(opt.plane_point),
        rotation_axis=parse_vector(opt.rotation_axis),
        rotation_center=parse_vector(opt.rotation_center),
        rotation_order=opt.rotation_order,
        max_grad_norm=opt.max_grad_norm,
        apply_every=opt.guidance_every,
        verbose=opt.verbose_guidance
    )

def parse_vector(t):
    return tuple(float(value.strip()) for value in t.split(","))

def load_lion(ckpt_path):
    vae = VAE(config).cuda()
    global_prior_class = import_model(config.latent_pts.style_prior)
    global_prior = global_prior_class(config.sde, config.latent_pts.style_dim, config).cuda()
    local_prior = LocalPrior(config.sde, config.shapelatent.latent_dim, config).cuda()
    priors = torch.nn.ModuleList([global_prior, local_prior])
    ckpt = torch.load(ckpt_path, map_location="cuda")
    priors.load_state_dict(ckpt["dae_state_dict"])
    vae.load_state_dict(ckpt["vae_state_dict"])
    vae.eval()
    priors.eval()
    diffusion = DiffusionDiscretized(None, None, config)
    return vae, priors, diffusion

@torch.no_grad()
def sample_from_lion(vae, priors, diffusion, num_samples, guidance=None):
    latent_shapes = vae.latent_shape()
    global_latent, _ = diffusion.run_denoising_diffusion(priors[0], num_samples, latent_shapes[0], enable_autocast=config.sde.autocast_train, is_image=False)
    condition_input = vae.global2style(global_latent)

    def decode_local(local_latent):
        return vae.sample(num_samples=num_samples, decomposed_eps=[global_latent, local_latent])

    local_latent, _ = diffusion.run_denoising_diffusion(
        priors[1], num_samples, latent_shapes[1],
        enable_autocast=config.sde.autocast_train,
        is_image=False, condition_input=condition_input,
        guidance=guidance, guidance_decode=decode_local
    )

    return vae.sample(num_samples=num_samples, decomposed_eps=[global_latent, local_latent])

def main():
    args = parse_args()
    set_seed(args.manual_seed)

    output_dir = Path(f"{args.output_dir}/{args.guidance_mode}_scale{args.guidance_scale}/{args.category}")
    output_dir.mkdir(parents=True, exist_ok=True)
    config.merge_from_file(args.config)
    vae, priors, diffusion = load_lion(args.ckpt)

    baseline = None
    guidance = build_guidance(args)

    all_points = []
    mean_cd_per_sample = {}
    sample_counter = 0
    bs = args.batch_size

    while sample_counter < args.num_samples:
        guidance.losses_per_step = []
        guidance.sampler_calls = 0

        batch_points = sample_from_lion(vae=vae, priors=priors, diffusion=diffusion, num_samples=bs, guidance=guidance).detach().cpu()

        for index in range(bs):
            cd_by_timestep = {
                str(record["timestep"]) : float(record["loss_per_sample"][index].item())
                for record in guidance.losses_per_step
            }

            mean_cd = sum(cd_by_timestep.values()) / len(cd_by_timestep)

            mean_cd_per_sample[f"{sample_counter} normalized"] = mean_cd

            sample_counter += 1

        all_points.append(batch_points)

    points = torch.cat(all_points, dim=0)

    torch.save(points, output_dir / "samples.pth")
    with open(output_dir / "computed_mean_cd_per_sample.json", "w") as handle:
        json.dump(mean_cd_per_sample, handle, indent=2)

if __name__ == "__main__":
    main()