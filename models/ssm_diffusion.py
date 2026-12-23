"""
Variant 3: structured SSM (Mamba) backbone + conditional diffusion head.
"""
from models.memory_blocks import WorldMemory, MambaBackbone, DiffusionHead


class SSMDiffusion(WorldMemory):
    def __init__(self, latents, actions, hiddens, ssm_layers=2, d_state=16, diff_width=256,
                 diff_blocks=4, diff_T=100, diff_sample_steps=20):
        super().__init__(MambaBackbone(latents + actions, hiddens, n_layers=ssm_layers, d_state=d_state),
                         DiffusionHead(hiddens, latents, diff_width, diff_blocks, diff_T, diff_sample_steps))
