import torch
from torch import distributions as torchd
from torch import nn

import utils.distributions as dists
from networks import BlockLinear, LambdaLayer
from utils.tools import rpad, weight_init_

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

class RSSM(nn.Module):

    """
    RSSM with:
    - a deterministic hidden state `deter`,
    - a discrete stochastic latent state `stoch`,
    - a posterior model q(z_t | h_t, embed_t) conditioned on encoded observations,
    - a prior model p(z_t | h_t) used for imagination / latent rollout.
    - a deterministic transition core f(h_{t-1}, z_{t-1}, a_{t-1}) -> h_t.
    """

    def __init__(self, config, embed_size, act_dim):
        super().__init__()
        self._stoch = int(config.stoch)
        self._deter = int(config.deter)
        self._hidden = int(config.hidden)
        self._discrete = int(config.discrete)
        act = getattr(torch.nn, config.act)
        self._unimix_ratio = float(config.unimix_ratio)
        self._initial = str(config.initial)
        self._device = torch.device(config.device)
        self._act_dim = act_dim
        self._obs_layers = int(config.obs_layers)
        self._img_layers = int(config.img_layers)
        self._dyn_layers = int(config.dyn_layers)
        self._blocks = int(config.blocks)
        self.flat_stoch = self._stoch * self._discrete
        self.feat_size = self.flat_stoch + self._deter

        # Deterministic transition core f(h_{t-1}, z_{t-1}, a_{t-1}) -> h_t, used for both posterior and prior state updates.
        self._deter_net = Deter(
            self._deter,
            self.flat_stoch,
            act_dim,
            self._hidden,
            blocks=self._blocks,
            dynlayers=self._dyn_layers,
            act=config.act,
        )

        # Posterior network (encoder) q(z_t | h_t, embed_t)
        # combines deterministic state and current observation embedding, then predicts logits for the discrete stochastic latent state.
        self._obs_net = nn.Sequential()
        inp_dim = self._deter + embed_size
        for i in range(self._obs_layers):
            self._obs_net.add_module(f"obs_net_{i}", nn.Linear(inp_dim, self._hidden, bias=True))
            self._obs_net.add_module(f"obs_net_n_{i}", nn.RMSNorm(self._hidden, eps=1e-04, dtype=torch.float32))
            self._obs_net.add_module(f"obs_net_a_{i}", act())
            inp_dim = self._hidden
        self._obs_net.add_module("obs_net_logit", nn.Linear(inp_dim, self._stoch * self._discrete, bias=True))
        self._obs_net.add_module(
            "obs_net_lambda",
            LambdaLayer(lambda x: x.reshape(*x.shape[:-1], self._stoch, self._discrete)),
        )

        # Prior network p(z_t | h_t)
        # predicts latent logits using only the deterministic state, used for imagination and as the KL prior for the posterior.
        self._img_net = nn.Sequential()
        inp_dim = self._deter
        for i in range(self._img_layers):
            self._img_net.add_module(f"img_net_{i}", nn.Linear(inp_dim, self._hidden, bias=True))
            self._img_net.add_module(f"img_net_n_{i}", nn.RMSNorm(self._hidden, eps=1e-04, dtype=torch.float32))
            self._img_net.add_module(f"img_net_a_{i}", act())
            inp_dim = self._hidden
        self._img_net.add_module("img_net_logit", nn.Linear(inp_dim, self._stoch * self._discrete))
        self._img_net.add_module(
            "img_net_lambda",
            LambdaLayer(lambda x: x.reshape(*x.shape[:-1], self._stoch, self._discrete)),
        )
        self.apply(weight_init_)

    def initial(self, batch_size): # h_0, z_0 for a batch of episodes

        """
        Create initial stoch and deter states for a batch of episodes.
        """

        deter = torch.zeros(batch_size, self._deter, dtype=torch.float32, device=self._device) # (B, D)
        stoch = torch.zeros(batch_size, self._stoch, self._discrete, dtype=torch.float32, device=self._device) # (B, S, K)

        return stoch, deter

    def observe(self, embed, action, initial, reset): # z_{1:T} ~ q(z_t | h_t, embed_t)

        """
        Posterior rollout using observations x_{1:T} and actions a_{1:T}.
        """

        L = action.shape[1]
        stoch, deter = initial
        stochs, deters, logits = [], [], []

        for i in range(L):
            # Step through the sequence one transition at a time, updating the latent state with the current observation embedding.
            stoch, deter, logit = self.obs_step(stoch, deter, action[:, i], embed[:, i], reset[:, i]) # (B, S, K), (B, D), (B, S, K)
            stochs.append(stoch)
            deters.append(deter)
            logits.append(logit)

        stochs = torch.stack(stochs, dim=1) # (B, T, S, K)
        deters = torch.stack(deters, dim=1) # (B, T, D)
        logits = torch.stack(logits, dim=1) # (B, T, S, K)

        return stochs, deters, logits

    def obs_step(self, stoch, deter, prev_action, embed, reset, deterministic=False): # z_t ~ q(z_t | f(h_{t-1}, z_{t-1}, a_{t-1}), embed_t)

        """
        Single posterior step.
        First, the deterministic state is updated using the previous stoch, deter, and action. 
        Then the posterior logits are computed from the updated deter and current observation embedding. 
        Finally, the new stoch state is sampled from the posterior distribution.
        """

        # On episode boundaries, clear recurrent state and previous action so the next transition starts from a clean latent state.
        stoch = torch.where(rpad(reset, stoch.dim() - int(reset.dim())), torch.zeros_like(stoch), stoch)
        deter = torch.where(rpad(reset, deter.dim() - int(reset.dim())), torch.zeros_like(deter), deter)
        prev_action = torch.where(
            rpad(reset, prev_action.dim() - int(reset.dim())), torch.zeros_like(prev_action), prev_action
        )

        # Deterministic transition h_t = f(h_{t-1}, z_{t-1}, a_{t-1}).
        deter = self._deter_net(stoch, deter, prev_action) # (B, D)

        # Compute posterior logits from h_t and embed_t, i.e. q(z_t | h_t, embed_t).
        x = torch.cat([deter, embed], dim=-1) # (B, D + E)
        logit = self._obs_net(x) # (B, S, K)

        if deterministic:
            stoch = self.get_dist(logit).mode # (B, S, K)
        else:
            # Sample discrete stochastic state via straight-through Gumbel-Softmax.
            # Corresponds to z_t ~ q(z_t | h_t, embed_t)
            stoch = self.get_dist(logit).rsample() # (B, S, K)

        return stoch, deter, logit

    def imagine_step(self, stoch, deter, prev_action, deterministic=False): # z_t ~ p(z_t | f(h_{t-1}, z_{t-1}, a_{t-1})) 

        """
        Single prior step (no observation), used for imagination.
        """

        deter = self._deter_net(stoch, deter, prev_action) # (B, D)
        stoch, _ = self.prior(deter, deterministic=deterministic) # (B, S, K), (B, S, K) - prior returns stoch and logit, but logit is not needed here

        return stoch, deter

    def prior(self, deter, deterministic=False): # z_t ~ p(z_t | h_t)

        """
        Compute prior distribution parameters and sample stoch.
        The prior is used for imagination and as the KL reference for the posterior.
        It predicts a categorical distribution for each stochastic variable independently from the deterministic state.
        """
        
        logit = self._img_net(deter) # (B, S, K)
        if deterministic:
            stoch = self.get_dist(logit).mode # (B, S, K)
        else:
            stoch = self.get_dist(logit).rsample() # (B, S, K)
        return stoch, logit

    def imagine_with_action(self, stoch, deter, actions): # z_{1:T} ~ p(z_t | f(h_{t-1}, z_{t-1}, a_{t-1}))

        """
        Roll out prior dynamics given a sequence of actions.
        """

        L = actions.shape[1]
        stochs, deters = [], []
        for i in range(L):
            # This produces a latent trajectory entirely from model dynamics.
            stoch, deter = self.imagine_step(stoch, deter, actions[:, i])
            stochs.append(stoch)
            deters.append(deter)
        # We get a sequence of stoch and deterministic states: (B, T, S, K), (B, T, D)
        stochs = torch.stack(stochs, dim=1)
        deters = torch.stack(deters, dim=1)
        return stochs, deters

    def get_feat(self, stoch, deter): # model_state = (h_t, z_t) 

        """
        Flatten stoch state and concatenate with deter state to form full state features.
        State features in dreamer are based on both history (deter) and current state (stoch),
        so the policy can learn to use both for action selection.
        """

        stoch = stoch.reshape(*stoch.shape[:-2], self._stoch * self._discrete) # (B, S*K)
        return torch.cat([stoch, deter], -1) # (B, S*K + D)

    def get_dist(self, logit):

        """
        Wrap the custom one-hot categorical in an Independent distribution so
        log-prob / KL treat the `stoch` categories as one latent vector.
        """

        return torchd.independent.Independent(dists.OneHotDist(logit, unimix_ratio=self._unimix_ratio), 1)

    def kl_loss(self, post_logit, prior_logit, free): # KL(q(z_t | h_t, embed_t) || p(z_t | h_t))
        
        """
        Description: Compute the KL divergence between the posterior and prior distributions.
        Two KL terms are used:
        - representation loss updates the posterior against a stopped-gradient prior,
        - dynamics loss updates the prior against a stopped-gradient posterior.
        """

        kld = dists.kl
        rep_loss = kld(post_logit, prior_logit.detach()).sum(-1)
        dyn_loss = kld(post_logit.detach(), prior_logit).sum(-1)

        # Clipped gradients are not backpropagated using torch.clip (stop-gradient operator)
        rep_loss = torch.clip(rep_loss, min=free)
        dyn_loss = torch.clip(dyn_loss, min=free)

        return dyn_loss, rep_loss

class Deter(nn.Module):

    """
    Deterministic transition core of the RSSM, 
    uses block-wise layers, then applies a GRU-like update.
    """

    def __init__(self, deter, stoch, act_dim, hidden, blocks, dynlayers, act="SiLU"):
        super().__init__()
        self.blocks = int(blocks)
        self.dynlayers = int(dynlayers)
        act = getattr(torch.nn, act)

        # 3 inputs of the recurrent model: stoch (z_{t-1}), deter (h_{t-1}), action (a_{t-1}).
        self._dyn_in0 = nn.Sequential(
            nn.Linear(deter, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32), act()
        )
        self._dyn_in1 = nn.Sequential(
            nn.Linear(stoch, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32), act()
        )
        self._dyn_in2 = nn.Sequential(
            nn.Linear(act_dim, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32), act()
        )
        self._dyn_hid = nn.Sequential()

        in_ch = (3 * hidden + deter // self.blocks) * self.blocks
        for i in range(self.dynlayers):
            self._dyn_hid.add_module(f"dyn_hid_{i}", BlockLinear(in_ch, deter, self.blocks))
            self._dyn_hid.add_module(f"norm_{i}", nn.RMSNorm(deter, eps=1e-04, dtype=torch.float32))
            self._dyn_hid.add_module(f"act_{i}", act())
            in_ch = deter
        self._dyn_gru = BlockLinear(in_ch, 3 * deter, self.blocks)
        self.flat2group = lambda x: x.reshape(*x.shape[:-1], self.blocks, -1)
        self.group2flat = lambda x: x.reshape(*x.shape[:-2], -1)

    def forward(self, stoch, deter, action): # f(stoch_{t-1}, deter_{t-1}, action_{t-1}) -> deter_t

        """
        Deterministic state transition (block-GRU style).
        """

        # (B, S, K), (B, D), (B, A)
        B = action.shape[0]

        # Flatten stochastic state and normalize action magnitude.
        # (B, S*K)
        stoch = stoch.reshape(B, -1)
        action = action / torch.clip(torch.abs(action), min=1.0).detach()
        # (B, U)
        x0 = self._dyn_in0(deter) 
        x1 = self._dyn_in1(stoch)
        x2 = self._dyn_in2(action)

        # Concatenate projected inputs and broadcast over blocks.
        x = torch.cat([x0, x1, x2], -1) # (B, 3*U)
        x = x.unsqueeze(-2).expand(-1, self.blocks, -1)  # (B, G, 3*U)

        # Combine per-block deterministic state with per-block inputs.
        x = self.group2flat(torch.cat([self.flat2group(deter), x], -1)) # (B, G, D/G + 3*U) -> (B, D + 3*U*G)

        x = self._dyn_hid(x) # (B, D)
        x = self._dyn_gru(x) # (B, 3*D)

        # Split GRU-style gates block-wise.
        gates = torch.chunk(self.flat2group(x), 3, dim=-1) # (B, G, 3*D/G)

        reset, cand, update = (self.group2flat(x) for x in gates) # (B, D), (B, D), (B, D)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1)

        return update * cand + (1 - update) * deter
