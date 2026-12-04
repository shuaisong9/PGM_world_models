"""
Variant 1: structured SSM (Mamba) backbone + MDN head.
The LSTM of the original MDRNN is replaced by a stack of selective
state-space blocks; the output is the same Gaussian mixture.
"""
from models.memory_blocks import WorldMemory, MambaBackbone, MDNHead


class SSMMDRNN(WorldMemory):
    def __init__(self, latents, actions, hiddens, gaussians=5, ssm_layers=2, d_state=16):
        super().__init__(MambaBackbone(latents + actions, hiddens, n_layers=ssm_layers, d_state=d_state),
                         MDNHead(hiddens, latents, gaussians))
