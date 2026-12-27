import torch
from torchrl.data.replay_buffers import LazyTensorStorage, ReplayBuffer
from torchrl.data.replay_buffers.samplers import SliceSampler

# To make the code easier to understand, some comments include inline tensor shape annotations using the symbols below.

# | Symbol | Meaning |
# | --- | --- |
# | B | Batch size (e.g., number of parallel environments or replay batch size) |
# | T | Time steps (sequence length) |
# | T_imag | Imagination horizon (time steps in latent rollouts) |
# | A | Action dimension |
# | E | Encoder embedding dimension |
# | F | RSSM feature dimension (S*K + D) |
# | S | Number of stochastic groups |
# | K | Number of discrete categories per stochastic group |
# | D | Deterministic state dimension |
# | G | Number of groups/blocks (e.g., BlockLinear groups) |
# | U | Hidden units (generic intermediate dimension) |
# | H, W | Image height and width |
# | C | Image channels |
# | H_feat, W_feat, C_feat | Intermediate feature map shape (spatial resolution and channels) inside CNN modules |

class Buffer:

    """
    Wrapper around a TorchRL replay buffer used to:
    1. store batched environment transitions grouped by episode,
    2. sample contiguous windows of length T+1,
    3. write updated latent states back into the sampled slots.
    """

    def __init__(self, config):
        self._config = config
        self.device = torch.device(config.device)
        self.storage_device = torch.device(config.storage_device)
        self.batch_size = int(config.batch_size)
        self.batch_length = int(config.batch_length)
        self.num_eps = 0
        self._use_task_switch_targets = False
        self._build_buffer(config)

    def _build_buffer(self, config):
        self._buffer = ReplayBuffer(
            # `ndim=2` means storage is organized as:
            #   [time, environment, ...]
            # This matches the batched `(B, ...)` transitions added below.
            storage=LazyTensorStorage(max_size=config.max_size, device=self.storage_device, ndim=2),
            sampler=SliceSampler(
                # Each sampled item is a contiguous slice from a single episode.
                num_slices=self.batch_size, end_key=None, traj_key="episode", truncated_key=None, strict_length=True
            ),
            prefetch=0,
            batch_size=self.batch_size * (self.batch_length + 1),  # +1 for context
        )

    def reset(self):
        self._build_buffer(self._config)

    def set_task_switch_replay_active(self, active):
        self._use_task_switch_targets = bool(active)

    def add_transition(self, data):

        """
        Add a transition to the buffer.
        """

        # Incoming data is batched over environments: (B, ...).
        # Insert a singleton time dimension so TorchRL can append it as one
        # timestep for all environments at once: (B, ...) -> (B, 1, ...).
        self._buffer.extend(data.unsqueeze(1))

    def sample(self):
        sample_td, info = self._buffer.sample(return_info=True)
        # The sampler returns `batch_size` flattened items. Reshape them back
        # into `B` sequences, each with `T+1` consecutive timesteps.
        sample_td = sample_td.view(-1, self.batch_length + 1)
        src_dev = sample_td.device
        if src_dev.type == "cpu" and self.device.type == "cuda":
            sample_td = sample_td.pin_memory().to(self.device, non_blocking=True)
        elif src_dev != self.device:
            sample_td = sample_td.to(self.device, non_blocking=True)
        # Timestep 0 is only context: it provides the previous latent state needed to initialize the model rollout over the remaining T steps.
        initial = (sample_td["stoch"][:, 0], sample_td["deter"][:, 0])
        data = sample_td[:, 1:]
        # Actions are aligned with the transition they produce, so after
        # dropping the first context state we keep actions from steps 0..T-1.
        data.set_("action", sample_td["action"][:, :-1])
        if self._use_task_switch_targets:
            missing = [key for key in ("task_switch_reward", "task_switch_is_terminal") if key not in data.keys()]
            if missing:
                raise KeyError(
                    "Replay is configured to use task-switch labels, but sampled data is missing "
                    f"{missing}."
                )
            data.set_("reward", data["task_switch_reward"])
            data.set_("is_terminal", data["task_switch_is_terminal"])
        # `info["index"]` carries the sampled storage coordinates. Reshape them
        # like the sampled data, then discard the context timestep because only
        # the T rollout steps will be updated later.
        index = [ind.view(-1, self.batch_length + 1)[:, 1:] for ind in info["index"]]
        return data, index, initial

    def update(self, index, stoch, deter):
        # Collapse `(B, T, ...)` back into the flattened layout expected by the
        # replay buffer advanced indexing.
        index = [ind.reshape(-1) for ind in index]
        stoch = stoch.reshape(-1, *stoch.shape[2:])
        deter = deter.reshape(-1, *deter.shape[2:])
        # Storage is indexed as [time, environment, ...], so `index[1]` selects
        # timesteps and `index[0]` selects the environment within that timestep.
        self._buffer[index[1], index[0]].set_("stoch", stoch)
        self._buffer[index[1], index[0]].set_("deter", deter)

    def count(self):
        # Before the first insert, TorchRL storage has no materialized shape.
        if self._buffer.storage.shape is None:
            return 0
        return self._buffer.storage.shape.numel()
