"""
LSTM + MDN memory: a re-implementation of the original MDRNN on the shared
blocks, used as the baseline trained with the same code as the variants.
The original models/mdrnn.py is left untouched.
"""
from models.memory_blocks import WorldMemory, LSTMBackbone, MDNHead


class LSTMMDRNN(WorldMemory):
    def __init__(self, latents, actions, hiddens, gaussians=5):
        super().__init__(LSTMBackbone(latents + actions, hiddens),
                         MDNHead(hiddens, latents, gaussians))
