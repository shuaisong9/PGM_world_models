""" RolloutGenerator for any memory model variant.

Copy of RolloutGenerator from utils/misc.py (which is left untouched).
Lines that differ from the original are marked with # CHANGED.
"""
from os.path import join, exists
import torch
from models import VAE, Controller
from models.load_memory import load_memory, load_original_mdrnn    # CHANGED
from utils.misc import gym, transform, load_parameters, ASIZE, LSIZE, RSIZE

# Gymnasium's CarRacing creates pygame.font.Font(...) on every step, which re-opens the
# font file from disk each time (huge filesystem load on a cluster). Cache it per process.
import functools
import pygame
pygame.font.init()
_pygame_font = pygame.font.Font

@functools.lru_cache(maxsize=None)
def _cached_font(name, size):
    return _pygame_font(name, size)

pygame.font.Font = lambda name=None, size=12: _cached_font(name, size)


class MemoryRolloutGenerator(object):
    """ Utility to generate rollouts.

    Encapsulate everything that is needed to generate rollouts in the TRUE ENV
    using a controller with previously trained VAE and memory model.

    :attr vae: VAE model loaded from mdir/vae
    :attr mdrnn: memory model: mdir/mdrnn if memory == 'original',          # CHANGED
        else mdir/memory/<memory>
    :attr controller: Controller, either loaded from mdir/ctrl_<memory> or  # CHANGED
        randomly initialized
    :attr env: instance of the CarRacing-v3 gym environment
    :attr device: device used to run VAE, memory model and Controller
    :attr time_limit: rollouts have a maximum of time_limit timesteps
    """
    def __init__(self, mdir, device, time_limit, memory='original'):          # CHANGED
        """ Build vae, rnn, controller and environment. """
        # Loading world model and vae
        vae_file, ctrl_file = \
            [join(mdir, m, 'best.tar') for m in ['vae', 'ctrl_' + memory]]    # CHANGED
        rnn_file = join(mdir, 'mdrnn', 'best.tar') if memory == 'original' \
            else join(mdir, 'rssm_pixel', memory, 'best.tar') if memory.startswith('pixel_') \
            else join(mdir, 'memory', memory, 'best.tar')                     # CHANGED

        assert exists(vae_file) and exists(rnn_file),\
            "Either vae or memory model is untrained."

        vae_state = torch.load(vae_file, map_location={'cuda:0': str(device)})
        print("Loading VAE at epoch {} "
              "with test loss {}".format(
                  vae_state['epoch'], vae_state['precision']))

        self.vae = VAE(3, LSIZE).to(device)
        self.vae.load_state_dict(vae_state['state_dict'])

        # CHANGED: any memory model instead of MDRNNCell
        if memory.startswith('pixel_'):
            # Experiment 9 pixel RSSM: it encodes frames itself, so it replaces the VAE as well
            from models.pixel_rssm_memory import load_pixel_rssm
            self.mdrnn, self.vae, _, rnn_state = load_pixel_rssm(mdir, memory, device)
        elif memory == 'original':
            self.mdrnn, rnn_state = load_original_mdrnn(rnn_file, device)
        else:
            self.mdrnn, rnn_state = load_memory(rnn_file, device)
        print("Loading memory {} at epoch {} "
              "with test loss {}".format(
                  memory, rnn_state['epoch'], rnn_state['precision']))

        self.controller = Controller(LSIZE, RSIZE, ASIZE).to(device)

        # load controller if it was previously saved
        if exists(ctrl_file):
            ctrl_state = torch.load(ctrl_file, map_location={'cuda:0': str(device)}, weights_only=False)  # CHANGED: own checkpoints contain numpy scalars
            print("Loading Controller with reward {}".format(
                ctrl_state['reward']))
            self.controller.load_state_dict(ctrl_state['state_dict'])

        self.env = gym.make('CarRacing-v3')
        self.device = device

        self.time_limit = time_limit

    def get_action_and_transition(self, obs, hidden):
        """ Get action and transition.

        Encode obs to latent using the VAE, then obtain the next recurrent
        state using the memory model and compute the controller
        corresponding action.

        :args obs: current observation (1 x 3 x 64 x 64) torch tensor
        :args hidden: current memory state; hidden[0] is (1 x 256)

        :returns: (action, next_hidden)
            - action: 1D np array
            - next_hidden: next memory state, next_hidden[0] is (1 x 256)
        """
        _, latent_mu, _ = self.vae(obs)
        action = self.controller(latent_mu, hidden[0])
        next_hidden = self.mdrnn.step(action, latent_mu, hidden)    # CHANGED
        # CHANGED: a memory whose state blows up numerically (seen with the KVAE under some controllers) would send
        # NaN actions to the game and crash it; instead the car coasts for that step and the memory is restarted
        if not torch.isfinite(action).all() or not all(torch.isfinite(t).all() for t in next_hidden
                                                       if torch.is_tensor(t) and t.is_floating_point()):
            self.n_memory_resets = getattr(self, 'n_memory_resets', 0) + 1
            if self.n_memory_resets == 1:
                print("warning: memory state not finite, restarting the memory (counted in n_memory_resets)")
            action = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
            next_hidden = self.mdrnn.initial_state(1, self.device)
        return action.squeeze().cpu().numpy(), next_hidden

    def rollout(self, params, render=False):
        """ Execute a rollout and returns minus cumulative reward.

        Load :params: into the controller and execute a single rollout. This
        is the main API of this class.

        :args params: parameters as a single 1D np array

        :returns: minus cumulative reward
        """
        # copy params into the controller
        if params is not None:
            load_parameters(params, self.controller)

        obs = self.env.reset()
        if isinstance(obs, tuple):    # CHANGED: gymnasium returns (obs, info)
            obs = obs[0]

        # This first render is required !
        self.env.render()

        hidden = self.mdrnn.initial_state(1, self.device)    # CHANGED

        cumulative = 0
        i = 0
        while True:
            obs = transform(obs).unsqueeze(0).to(self.device)
            action, hidden = self.get_action_and_transition(obs, hidden)
            out = self.env.step(action)
            if len(out) == 5:         # CHANGED: gymnasium returns 5 values
                obs, reward, terminated, truncated, _ = out
                done = terminated or truncated
            else:
                obs, reward, done, _ = out

            if render:
                self.env.render()

            cumulative += reward
            if done or i > self.time_limit:
                return - cumulative
            i += 1
