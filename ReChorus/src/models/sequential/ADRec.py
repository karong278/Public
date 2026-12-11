# -*- coding: UTF-8 -*-
""" ADRec
Reference:
    "Unlocking the Power of Diffusion Models in Sequential Recommendation:
     A Simple and Effective Approach" (Chen, Xu, Jiang, KDD 2025).

This is a port of the official ADRec implementation into the ReChorus framework.
The model is a token-level diffusion model for sequential recommendation:
  - an auto-regressive (causal) transformer encoder (ag_encoder) encodes the history;
  - a denoising network reconstructs the target sequence, with an independent
    (per-token) diffusion schedule and only the last token being denoised at inference.

The diffusion / transformer building blocks below are adapted from the official
ADRec repository (github.com/Nemo-1024/ADRec).
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel


# ============================ transformer building blocks ============================

def generate_square_subsequent_mask(sz: int, device):
    return torch.triu(
        torch.full((sz, sz), float('-inf'), dtype=torch.float32, device=device),
        diagonal=1,
    )


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class LayerNorm(nn.Module):
    """TF-style layer norm (epsilon inside the sqrt)."""
    def __init__(self, hidden_size, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class SublayerConnection(nn.Module):
    def __init__(self, hidden_size, dropout, norm_first=False):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm_first = norm_first

    def forward(self, x, sublayer):
        if self.norm_first:
            return x + self.dropout(sublayer(self.norm(x)))
        else:
            return self.norm(x + self.dropout(sublayer(x)))


class PositionwiseFeedForward(nn.Module):
    def __init__(self, hidden_size, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(hidden_size, hidden_size * 4)
        self.w_2 = nn.Linear(hidden_size * 4, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_normal_(self.w_1.weight)
        nn.init.xavier_normal_(self.w_2.weight)

    def forward(self, hidden):
        hidden = self.w_1(hidden)
        activation = 0.5 * hidden * (
            1 + torch.tanh(math.sqrt(2 / math.pi) * (hidden + 0.044715 * torch.pow(hidden, 3))))
        return self.w_2(self.dropout(activation))


class MultiHeadedAttention(nn.Module):
    def __init__(self, heads, hidden_size, dropout):
        super().__init__()
        assert hidden_size % heads == 0
        self.size_head = hidden_size // heads
        self.num_heads = heads
        self.linear_layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(3)])
        self.w_layer = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(p=dropout)
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_normal_(self.w_layer.weight)
        for l in self.linear_layers:
            nn.init.xavier_normal_(l.weight)

    def forward(self, q, k, v, padding_mask=None, is_causal=False):
        batch_size = q.shape[0]
        q, k, v = [l(x).view(batch_size, -1, self.num_heads, self.size_head).transpose(1, 2)
                   for l, x in zip(self.linear_layers, (q, k, v))]
        corr = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))

        if padding_mask is not None:
            padding_mask = padding_mask.view(batch_size, 1, -1, 1).repeat(
                [1, corr.shape[1], 1, corr.shape[-1]])
            corr = corr.masked_fill(padding_mask == 0, -1e9)
        if is_causal:
            causal_mask = generate_square_subsequent_mask(corr.shape[-1], device=corr.device)
            corr += causal_mask.unsqueeze(0).unsqueeze(0).repeat([corr.shape[0], corr.shape[1], 1, 1])
        prob_attn = F.softmax(corr, dim=-1)
        if self.dropout is not None:
            prob_attn = self.dropout(prob_attn)
        hidden = torch.matmul(prob_attn, v)
        hidden = self.w_layer(hidden.transpose(1, 2).contiguous().view(
            batch_size, -1, self.num_heads * self.size_head))
        return hidden


class TransformerEncoderBlock(nn.Module):
    def __init__(self, hidden_size, attn_heads, dropout, is_causal, norm_first=False):
        super(TransformerEncoderBlock, self).__init__()
        self.attention = MultiHeadedAttention(heads=attn_heads, hidden_size=hidden_size, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size=hidden_size, dropout=dropout)
        self.input_sublayer = SublayerConnection(hidden_size=hidden_size, dropout=dropout, norm_first=norm_first)
        self.output_sublayer = SublayerConnection(hidden_size=hidden_size, dropout=dropout, norm_first=norm_first)
        self.is_causal = is_causal

    def forward(self, hidden, padding_mask):
        hidden = self.input_sublayer(
            hidden, lambda _hidden: self.attention.forward(
                _hidden, _hidden, _hidden, padding_mask=padding_mask, is_causal=self.is_causal))
        hidden = self.output_sublayer(hidden, self.feed_forward)
        return hidden


class TransformerEncoder(nn.Module):
    def __init__(self, hidden_size, attn_heads, dropout, is_causal, num_blocks, norm_first=False):
        super(TransformerEncoder, self).__init__()
        self.hidden_size = hidden_size
        self.transformer_blocks = nn.ModuleList([
            TransformerEncoderBlock(hidden_size, attn_heads, dropout, is_causal, norm_first=norm_first)
            for _ in range(num_blocks)])

    def forward(self, hidden, padding_mask):
        for transformer in self.transformer_blocks:
            hidden = transformer.forward(hidden, padding_mask)
        return hidden


# ============================ diffusion helpers ============================

def _extract_into_tensor(arr, timesteps, broadcast_shape):
    res = torch.from_numpy(np.asarray(arr)).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


def exponential_mapping(x, v):
    norm_v = v.norm(p=2, dim=-1, keepdim=True)
    v_unit = v / (norm_v + 1e-8)
    cos_v = torch.cos(norm_v)
    sin_v = torch.sin(norm_v)
    return cos_v * x + sin_v * v_unit


def space_timesteps(num_timesteps, section_counts):
    if isinstance(section_counts, str):
        section_counts = [int(x) for x in section_counts.split(",")]
    size_per = num_timesteps // len(section_counts)
    extra = num_timesteps % len(section_counts)
    start_idx = 0
    all_steps = []
    for i, section_count in enumerate(section_counts):
        size = size_per + (1 if i < extra else 0)
        if size < section_count:
            raise ValueError(f"cannot divide section of {size} steps into {section_count}")
        frac_stride = 1 if section_count <= 1 else (size - 1) / (section_count - 1)
        cur_idx = 0.0
        taken_steps = []
        for _ in range(section_count):
            taken_steps.append(start_idx + round(cur_idx))
            cur_idx += frac_stride
        all_steps += taken_steps
        start_idx += size
    return set(all_steps)


def betas_for_alpha_bar(num_timesteps, alpha_bar, max_beta=0.999):
    betas = []
    for i in range(num_timesteps):
        t1 = i / num_timesteps
        t2 = (i + 1) / num_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


def get_named_beta_schedule(noise_schedule, num_timesteps):
    if noise_schedule == "trunc_lin":
        scale = 1000 / num_timesteps
        beta_start = scale * 0.0001 + 0.01
        beta_end = scale * 0.02 + 0.01
        if beta_end > 1:
            beta_end = scale * 0.001 + 0.01
        return np.linspace(beta_start, beta_end, num_timesteps, dtype=np.float64)
    elif noise_schedule == "linear":
        scale = 1000 / num_timesteps
        return np.linspace(scale * 0.0001, scale * 0.02, num_timesteps, dtype=np.float64)
    elif noise_schedule == "cosine":
        return betas_for_alpha_bar(num_timesteps, lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2)
    else:
        raise NotImplementedError(f"unknown beta schedule: {noise_schedule}")


class UniformSampler(object):
    def __init__(self, num_timesteps):
        self.num_timesteps = num_timesteps
        self._weights = np.ones([self.num_timesteps])

    def sample(self, batch_size, device):
        w = self._weights
        p = w / np.sum(w)
        indices_np = np.random.choice(len(p), size=(batch_size,), p=p)
        indices = torch.from_numpy(indices_np).long().to(device)
        return indices, None


def create_named_schedule_sampler(name, num_timesteps):
    if name == "uniform":
        return UniformSampler(num_timesteps)
    raise NotImplementedError(f"unknown schedule sampler: {name}")


# ============================ denoiser + diffusion core ============================

class DenoisedModel(nn.Module):
    def __init__(self, hidden_size, dropout, is_causal, lambda_uncertainty, dif_decoder='att'):
        super(DenoisedModel, self).__init__()
        self.hidden_size = hidden_size
        if dif_decoder == 'mlp':
            self.decoder = nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 4), SiLU(),
                nn.Linear(hidden_size * 4, hidden_size), LayerNorm(hidden_size))
        else:
            self.decoder = TransformerEncoder(hidden_size, 4, dropout, is_causal, num_blocks=2, norm_first=False)
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4), SiLU(),
            nn.Linear(hidden_size * 4, hidden_size))
        self.lambda_uncertainty = lambda_uncertainty

    def timestep_embedding(self, timesteps, dim, max_period=10000):
        assert dim % 2 == 0
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half).to(device=timesteps.device)
        args = timesteps.unsqueeze(-1).float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return embedding

    def forward(self, rep_item, x_t, t, mask_seq, mask_tgt, condition=True):
        if condition is not True:  # classifier-free guidance
            rep_item = torch.zeros_like(rep_item)
        t = t.reshape(x_t.shape[0], -1)
        time_emb = self.time_embed(self.timestep_embedding(t, self.hidden_size))
        rep_diffu = rep_item + self.lambda_uncertainty * (x_t + time_emb)
        if isinstance(self.decoder, nn.Sequential):
            rep_diffu = self.decoder(rep_diffu)
        else:
            rep_diffu = self.decoder(rep_diffu, mask_seq)
        return rep_diffu

    def forward_cfg(self, c, x, t, mask_seq, mask_tgt, cfg_scale=1.0):
        cond_eps = self.forward(c, x, t, mask_seq, mask_tgt)
        uncond_eps = self.forward(c, x, t, mask_seq, mask_tgt, condition=False)
        eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        return eps


class DiffusionCore(nn.Module):
    """The ADRec diffusion module (token-level / independent diffusion)."""
    def __init__(self, hidden_size, dropout, is_causal, diffusion_steps, noise_schedule,
                 lambda_uncertainty, rescale_timesteps, independent, cfg_scale, geodesic):
        super(DiffusionCore, self).__init__()
        self.hidden_size = hidden_size
        self.diffusion_steps = diffusion_steps
        self.lambda_uncertainty = lambda_uncertainty
        self.independent_diffusion = independent
        self.cfg_scale = cfg_scale
        self.geodesic = geodesic
        self.rescale_timesteps = rescale_timesteps

        self.use_timesteps = space_timesteps(self.diffusion_steps, [self.diffusion_steps])
        betas = np.array(get_named_beta_schedule(noise_schedule, self.diffusion_steps), dtype=np.float64)
        self.betas = betas
        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)
        self.posterior_mean_coef1 = betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        self.posterior_variance = betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.num_timesteps = int(self.betas.shape[0])

        self.schedule_sampler = create_named_schedule_sampler('uniform', self.num_timesteps)
        self.timestep_map = self.time_map()

        self.net = DenoisedModel(hidden_size, dropout, is_causal, lambda_uncertainty, dif_decoder='att')
        self.ag_encoder = TransformerEncoder(hidden_size, 4, dropout, is_causal, num_blocks=2, norm_first=False)

    def time_map(self):
        timestep_map = []
        for i in range(len(self.alphas_cumprod)):
            if i in self.use_timesteps:
                timestep_map.append(i)
        return timestep_map

    def _scale_timesteps(self, t):
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.num_timesteps)
        return t

    def q_sample(self, x_start, t, noise=None, mask=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        if self.geodesic:
            x_start = F.normalize(x_start, p=2, dim=-1)
        x_t = (_extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
               + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)
        if self.geodesic:
            x_t = exponential_mapping(x_start, x_t)
        if mask is None:
            return x_t
        else:
            mask = torch.broadcast_to(mask.unsqueeze(dim=-1), x_start.shape)
            return torch.where(mask == 0, x_start, x_t)

    def q_posterior_mean_variance(self, x_start, x_t, t):
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t)
        return posterior_mean

    def p_mean_variance(self, rep_item, x_t, t, mask_seq, mask_tag):
        if self.cfg_scale == 1.:
            x_0 = self.net(rep_item, x_t, self._scale_timesteps(t), mask_seq, mask_tag)
        else:
            x_0 = self.net.forward_cfg(rep_item, x_t, self._scale_timesteps(t), mask_seq, mask_tag, self.cfg_scale)
        model_log_variance = np.log(np.append(self.posterior_variance[1], self.betas[1:]))
        model_log_variance = _extract_into_tensor(model_log_variance, t, x_t.shape)
        model_mean = self.q_posterior_mean_variance(x_start=x_0, x_t=x_t, t=t)
        return model_mean, model_log_variance

    def p_sample(self, item_rep, noise_x_t, t, mask_seq, mask_tag):
        model_mean, model_log_variance = self.p_mean_variance(item_rep, noise_x_t, t, mask_seq, mask_tag)
        noise = torch.randn_like(noise_x_t)
        nonzero_mask = (t != 0).float().unsqueeze(-1)
        sample_xt = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
        if self.geodesic:
            sample_xt = F.normalize(sample_xt, p=2, dim=-1)
        return sample_xt

    def denoise_sample(self, seq, tgt, mask_seq, mask_tag):
        seq = self.ag_encoder(seq, mask_seq)
        noise_x_t = torch.randn_like(tgt)
        indices = list(range(self.num_timesteps))[::-1]
        for i in indices:  # reverse iteration from T to 0
            t = torch.tensor([0] * (seq.shape[1] - 1) + [i], device=seq.device).unsqueeze(0).repeat(seq.shape[0], 1)
            noise_x_t = torch.concat([tgt[:, :-1], noise_x_t[:, -1:]], dim=1)
            noise_x_t = self.p_sample(seq, noise_x_t, t, mask_seq, mask_tag)
        return noise_x_t

    def independent_diffuse(self, tgt, mask, is_independent=False):
        if is_independent:
            t, _ = self.schedule_sampler.sample(tgt.shape[0] * tgt.shape[1], tgt.device)
            t = t * mask.reshape(-1).long()
            x_t = self.q_sample(tgt.reshape(-1, tgt.shape[-1]), t, mask=mask.reshape(-1)).reshape(*tgt.shape)
        else:
            t, _ = self.schedule_sampler.sample(tgt.shape[0], tgt.device)
            x_t = self.q_sample(tgt, t, mask=mask)
        return x_t, t

    def forward(self, item_rep, item_tag, mask_seq, mask_tag):
        item_rep = self.ag_encoder(item_rep, mask_seq)
        x_t, t = self.independent_diffuse(item_tag, mask_tag, self.independent_diffusion)
        if self.cfg_scale != 1:
            mask = torch.rand([mask_seq.shape[0], 1, 1], device=item_rep.device) > 0.7
            item_rep = torch.where(mask, torch.zeros_like(item_rep), item_rep)
        denoised_seq = self.net(item_rep, x_t, self._scale_timesteps(t), mask_seq, mask_tag)
        losses = F.mse_loss(denoised_seq, item_tag, reduction='none') * \
            (mask_tag / mask_tag.sum(1, keepdim=True)).unsqueeze(-1)
        losses = losses.sum(1).mean()
        return denoised_seq, losses


# ============================ ReChorus model wrapper ============================

class ADRec(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'diffusion_steps', 'loss_scale']

    @staticmethod
    def parse_model_args(parser):
        parser = SequentialModel.parse_model_args(parser)  # adds num_neg / dropout / test_all / history_max
        parser.add_argument('--emb_size', type=int, default=128,
                            help='Size of embedding vectors.')
        parser.add_argument('--emb_dropout', type=float, default=0.3,
                            help='Dropout probability on item embeddings.')
        parser.add_argument('--diffusion_steps', type=int, default=32,
                            help='Number of diffusion steps.')
        parser.add_argument('--noise_schedule', type=str, default='trunc_lin',
                            help='Noise schedule: trunc_lin / linear / cosine.')
        parser.add_argument('--loss_scale', type=float, default=1.0,
                            help='Weight of the diffusion MSE loss (added to CE loss).')
        parser.set_defaults(dropout=0.1)  # ADRec uses dropout 0.1 (override GeneralModel's 0)
        return parser

    def __init__(self, args, corpus):
        SequentialModel.__init__(self, args, corpus)
        self.emb_size = args.emb_size
        self.emb_dropout = args.emb_dropout
        self.dropout = args.dropout
        self.diffusion_steps = args.diffusion_steps
        self.noise_schedule = args.noise_schedule
        self.loss_scale = args.loss_scale
        self._define_params()

    def _define_params(self):
        self.item_embedding = nn.Embedding(self.item_num, self.emb_size, padding_idx=0)
        self.embed_dropout = nn.Dropout(self.emb_dropout)
        self.hist_norm = LayerNorm(self.emb_size, eps=1e-12)
        self.diffu = DiffusionCore(
            hidden_size=self.emb_size, dropout=self.dropout, is_causal=True,
            diffusion_steps=self.diffusion_steps, noise_schedule=self.noise_schedule,
            lambda_uncertainty=0.001, rescale_timesteps=True, independent=True,
            cfg_scale=1.0, geodesic=False)
        # ReChorus-style embedding init (the diffusion layers keep their own init)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def _build_seq_tag(self, feed_dict):
        history = feed_dict['history_items']  # [B, L] left-padded
        tag = feed_dict['tag']               # [B, L] left-padded
        mask_seq = (history > 0).float()
        mask_tag = (tag > 0).float()
        item_emb = self.hist_norm(self.embed_dropout(self.item_embedding(history)))
        tag_emb = self.item_embedding(tag)
        return item_emb, tag_emb, mask_seq, mask_tag

    def forward(self, feed_dict):
        candidates = feed_dict['item_id']  # [B, 1 + num_neg]
        item_emb, tag_emb, mask_seq, mask_tag = self._build_seq_tag(feed_dict)
        out_seq, dif_loss = self.diffu(item_emb, tag_emb, mask_seq, mask_tag)  # [B, L, D]
        last_item = out_seq[:, -1, :]  # denoised representation of the (last) target
        i_vectors = self.item_embedding(candidates)
        prediction = (last_item[:, None, :] * i_vectors).sum(-1)
        return {'prediction': prediction, 'out_seq': out_seq, 'tag': feed_dict['tag'],
                'dif_loss': dif_loss}

    def inference(self, feed_dict):
        candidates = feed_dict['item_id']
        item_emb, tag_emb, mask_seq, mask_tag = self._build_seq_tag(feed_dict)
        out_seq = self.diffu.denoise_sample(item_emb, tag_emb, mask_seq, mask_tag)
        last_item = out_seq[:, -1, :]
        i_vectors = self.item_embedding(candidates)
        prediction = (last_item[:, None, :] * i_vectors).sum(-1)
        return {'prediction': prediction}

    def loss(self, out_dict):
        out_seq = out_dict['out_seq']  # [B, L, D]
        tag = out_dict['tag']          # [B, L]
        scores = torch.matmul(out_seq, self.item_embedding.weight.t())  # [B, L, N]
        ce_loss = F.cross_entropy(scores.reshape(-1, scores.shape[-1]), tag.reshape(-1), ignore_index=0)
        dif_loss = out_dict['dif_loss']
        return ce_loss + self.loss_scale * dif_loss

    class Dataset(SequentialModel.Dataset):
        def _get_feed_dict(self, index):
            feed_dict = super()._get_feed_dict(index)
            history = feed_dict['history_items']  # numpy array of valid history items
            positive = int(self.data['item_id'][index])
            tag = np.concatenate([history[1:], [positive]]).astype(np.int64)
            feed_dict['tag'] = tag
            return feed_dict
