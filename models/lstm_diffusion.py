"""
Variant 2: LSTM backbone + conditional diffusion head.
Same recurrent core as the original MDRNN; the mixture density output is
replaced by a denoising diffusion model over z_{t+1} conditioned on h_t.
"""
from models.memory_blocks import WorldMemory, LSTMBackbone, DiffusionHead


class LSTMDiffusion(WorldMemory):
    def __init__(self, latents, actions, hiddens, diff_width=256, diff_blocks=4,
                 diff_T=100, diff_sample_steps=20):
        super().__init__(LSTMBackbone(latents + actions, hiddens),
                         DiffusionHead(hiddens, latents, diff_width, diff_blocks, diff_T, diff_sample_steps))
