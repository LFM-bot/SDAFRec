import math

import torch
import torch.nn.functional as F
from src.model.abstract_recommeder import AbstractRecommender
import torch
import torch.nn as nn

from src.model.recoble_module import TransformerEncoder, MMTransformerEncoderV2
from src.utils.utils import HyperParamDict, EmbNormalize

import torch
import torch.nn as nn


class AdaIN(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x, target_mu, target_sigma):

        target_mu = target_mu.squeeze()
        target_sigma = target_sigma.squeeze()


        var, mean = torch.var_mean(x, dim=[1, 2], keepdim=True, unbiased=False)
        std = torch.sqrt(var + self.eps)


        x_norm = (x - mean) / std


        target_mu = target_mu.view(-1, 1, 1)
        target_sigma = target_sigma.view(-1, 1, 1)


        return x_norm * target_sigma + target_mu


class SimpleGate(nn.Module):
    def __init__(self, dim=1):
        super(SimpleGate, self).__init__()
        self.dim = dim

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=self.dim)
        return x1 * x2


class TokenAttention(torch.nn.Module):


    def __init__(self, input_shape):
        super(TokenAttention, self).__init__()
        self.attention_layer = nn.Sequential(
            torch.nn.Linear(input_shape, input_shape),
            SimpleGate(dim=2),
            torch.nn.Linear(int(input_shape / 2), 1),
        )

    def forward(self, inputs):
        scores = self.attention_layer(inputs).view(-1, inputs.size(1))

        scores = scores.unsqueeze(1)
        outputs = torch.matmul(scores, inputs).squeeze(1)


        return outputs, scores


class CollaborativeGuidedSpectralFilter(nn.Module):
    def __init__(self, hidden_size, max_len=50, num_bands=2, kernel_size=7,
                 hidden_dropout_prob=0.0, layer_norm_eps=1e-12,
                 initializer_range=0.02):
        super(CollaborativeGuidedSpectralFilter, self).__init__()
        self.hidden_size = hidden_size
        self.max_len = max_len
        self.num_bands = num_bands
        self.initializer_range = initializer_range

        self.guidance_conv = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size, kernel_size=kernel_size,
                      padding=kernel_size // 2, padding_mode='reflect'),
            nn.BatchNorm1d(hidden_size),
        )
        self.base_filter = nn.Parameter(torch.empty(num_bands, max_len, hidden_size))
        self.input_ln = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.guide_ln = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.output_ln = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.ffn_ln = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(hidden_dropout_prob),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.base_filter, mean=0.0, std=self.initializer_range)
        conv = self.guidance_conv[0]
        nn.init.normal_(conv.weight, mean=0.0, std=self.initializer_range)
        if conv.bias is not None:
            nn.init.zeros_(conv.bias)

    def _base_filter_for_length(self, length):
        if length == self.base_filter.size(1):
            return self.base_filter
        if length < self.base_filter.size(1):
            return self.base_filter[:, :length, :]
        return F.interpolate(self.base_filter.permute(0, 2, 1), size=length,
                             mode='linear', align_corners=False).permute(0, 2, 1)

    def forward(self, modality_emb, id_guidance_emb):
        B, L, D = modality_emb.shape
        x = self.input_ln(modality_emb)
        guide = self.guide_ln(id_guidance_emb)


        guidance = self.guidance_conv(guide.transpose(1, 2)).transpose(1, 2)
        guidance = torch.sigmoid(guidance)


        spectrum = torch.fft.fft(x, dim=1, norm='ortho')
        power = spectrum.real.pow(2) + spectrum.imag.pow(2)

        base_filter = self._base_filter_for_length(L)
        modulated_filter = guidance.unsqueeze(1) * base_filter.unsqueeze(0)

        k_idx = torch.arange(1, self.num_bands + 1, device=modality_emb.device,
                             dtype=modality_emb.dtype)
        weights = torch.cos((2 * k_idx - 1) * math.pi / (2 * self.num_bands))
        weights = weights.view(1, self.num_bands, 1, 1)

        filtered_power = (power.unsqueeze(1) * modulated_filter * weights).sum(dim=1)
        filtered_spectrum = torch.complex(filtered_power, torch.zeros_like(filtered_power))
        filtered_emb = torch.fft.ifft(filtered_spectrum, dim=1, norm='ortho').real

        out = self.output_ln(modality_emb + self.dropout(filtered_emb))
        out = self.ffn_ln(out + self.dropout(self.ffn(out)))
        return out


class MDoE4SR_V2_1(AbstractRecommender):
    def __init__(self, config, additional_data_dict):
        super(MDoE4SR_V2_1, self).__init__(config)
        self.embed_size = config.embed_size
        self.tem = config.temperature
        self.initializer_range = config.initializer_range
        self.layer_norm_eps = config.layer_norm_eps
        self.lamda = config.lamda
        self.beta = config.beta

        self.noise_sigma = float(getattr(config, 'noise_sigma', 0.0))


        self.num_expert = config.num_expert
        self.n_layers = config.n_layers
        self.kernel_size = config.kernel_size
        self.num_bands = config.num_bands
        self.freq_dropout_prob = config.freq_dropout_prob

        self.id_embedding_table = nn.Embedding(self.num_items, self.embed_size, padding_idx=0)
        self.id_position_embedding = nn.Embedding(self.max_len, self.embed_size)
        self.id_layer_norm = nn.LayerNorm(self.embed_size, eps=self.layer_norm_eps)
        self.id_input_dropout = nn.Dropout(config.hidden_dropout)
        self.emb_norm_layer = EmbNormalize(config.l2_norm, l2_norm_eps=1e-12)
        self.trm_encoder = TransformerEncoder(
            n_layers=config.num_blocks,
            n_heads=config.num_heads,
            hidden_size=self.embed_size,
            inner_size=config.ffn_hidden,
            hidden_dropout_prob=config.hidden_dropout,
            attn_dropout_prob=config.attn_dropout,
            hidden_act='gelu',
            layer_norm_eps=self.layer_norm_eps
        )


        self.text_attention = TokenAttention(self.embed_size)
        self.image_attention = TokenAttention(self.embed_size)

        self.id2text_proj = nn.Linear(self.embed_size, self.embed_size)
        self.id2image_proj = nn.Linear(self.embed_size, self.embed_size)

        self.text_gate = nn.Sequential(
            nn.Linear(self.embed_size, self.embed_size),
            nn.SiLU(),
            nn.Linear(self.embed_size, self.num_expert),
        )

        self.image_gate = nn.Sequential(
            nn.Linear(self.embed_size, self.embed_size),
            nn.SiLU(),
            nn.Linear(self.embed_size, self.num_expert),
        )

        text_expert_list, image_expert_list = [], []
        for i in range(self.num_expert):
            text_expert_list.append(
                CollaborativeGuidedSpectralFilter(
                    hidden_size=self.embed_size, max_len=self.max_len,
                    num_bands=self.num_bands, kernel_size=self.kernel_size,
                    hidden_dropout_prob=config.hidden_dropout,
                    layer_norm_eps=self.layer_norm_eps,
                    initializer_range=self.initializer_range))
            image_expert_list.append(
                CollaborativeGuidedSpectralFilter(
                    hidden_size=self.embed_size, max_len=self.max_len,
                    num_bands=self.num_bands, kernel_size=self.kernel_size,
                    hidden_dropout_prob=config.hidden_dropout,
                    layer_norm_eps=self.layer_norm_eps,
                    initializer_range=self.initializer_range))

        self.text_experts = nn.ModuleList(text_expert_list)
        self.image_experts = nn.ModuleList(image_expert_list)


        self.fuse_gate = nn.Sequential(nn.Linear(self.embed_size * 3, self.embed_size),
                                       nn.GELU(),
                                       nn.Linear(self.embed_size, 1))
        self.fuse_expert = MMTransformerEncoderV2(
            n_layers=config.num_blocks,
            n_heads=config.num_heads,
            hidden_size=self.embed_size * 3,
            inner_size=config.ffn_hidden * 3,
            hidden_dropout_prob=config.hidden_dropout,
            attn_dropout_prob=config.attn_dropout,
            hidden_act='gelu',
            layer_norm_eps=self.layer_norm_eps
        )
        self.mm_position_embedding = nn.Embedding(self.max_len, self.embed_size * 3)
        self.mm_layer_norm = nn.LayerNorm(self.embed_size * 3, eps=self.layer_norm_eps)
        self.mm_input_dropout = nn.Dropout(config.hidden_dropout)


        self.mapping_IS_MLP_mu = nn.Sequential(
            nn.Linear(self.num_items, self.embed_size),
            nn.SiLU(),

            nn.Linear(self.embed_size, 1),
        )
        self.mapping_IS_MLP_sigma = nn.Sequential(
            nn.Linear(self.num_items, self.embed_size),
            nn.SiLU(),

            nn.Linear(self.embed_size, 1),
        )
        self.mapping_T_MLP_mu = nn.Sequential(
            nn.Linear(self.num_items, self.embed_size),
            nn.SiLU(),

            nn.Linear(self.embed_size, 1),
        )
        self.mapping_T_MLP_sigma = nn.Sequential(
            nn.Linear(self.num_items, self.embed_size),
            nn.SiLU(),

            nn.Linear(self.embed_size, 1),
        )
        self.adaIN = AdaIN()

        self.apply(self._init_weights)
        self.prepare_multimodal_embedding(additional_data_dict)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.weight.data.fill_(1.)
            module.bias.data.zero_()
        elif isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def prepare_multimodal_embedding(self, additional_data_dict: dict):

        text_feat = additional_data_dict['raw_text_feature']
        text_feat = torch.tensor(text_feat, dtype=torch.float32).to(self.dev)
        assert text_feat.shape[0] == self.num_items - 1


        img_feat = additional_data_dict['raw_img_feature']
        img_feat = torch.tensor(img_feat, dtype=torch.float32).to(self.dev)
        assert img_feat.shape[0] == self.num_items - 1


        raw_text_dim, raw_img_dim = text_feat.shape[-1], img_feat.shape[-1]
        self.text_proj = nn.Linear(raw_text_dim, self.embed_size)
        self.image_proj = nn.Linear(raw_img_dim, self.embed_size)


        text_feat_padded = torch.cat([torch.zeros(1, raw_text_dim).to(self.dev), text_feat], dim=0)
        image_feat_padded = torch.cat([torch.zeros(1, raw_img_dim).to(self.dev), img_feat], dim=0)
        self.text_embedding_table = nn.Embedding.from_pretrained(text_feat_padded, padding_idx=0)
        self.image_embedding_table = nn.Embedding.from_pretrained(image_feat_padded, padding_idx=0)
        self.text_embedding_table.weight.requires_grad = False
        self.image_embedding_table.weight.requires_grad = False

    def _add_relative_noise(self, emb, item_seq):

        if self.noise_sigma <= 0.0 or self.training:
            return emb

        norm = emb.norm(dim=-1, keepdim=True)

        eps = torch.randn_like(emb)


        eps = eps / math.sqrt(emb.size(-1))
        noise = self.noise_sigma * norm * eps

        pad_mask = (item_seq == 0).unsqueeze(-1)
        noise = noise.masked_fill(pad_mask, 0.0)
        return emb + noise

    def item_multimodal_encoding(self, item_seq):
        id_embedding = self.id_embedding_table(item_seq)
        text_embedding = self.text_proj(self.text_embedding_table(item_seq))
        image_embedding = self.image_proj(self.image_embedding_table(item_seq))


        text_embedding = self._add_relative_noise(text_embedding, item_seq)
        image_embedding = self._add_relative_noise(image_embedding, item_seq)

        return id_embedding, text_embedding, image_embedding

    def calc_loss(self, data_dict: dict):
        target = data_dict['target']
        logits, unimodal_loss, align_loss = self.inner_forward(data_dict)
        multimodal_loss = self.cross_entropy(logits, target)

        final_loss = multimodal_loss + self.lamda * unimodal_loss + self.beta * align_loss

        return final_loss

    @torch.no_grad()
    def extract_spectral(self, data_dict):

        item_seq, seq_len, target = self.load_basic_SR_data(data_dict)
        id_embedding, text_embedding, image_embedding =            self.item_multimodal_encoding(item_seq)


        input_id_embedding = self.id_emb_preprocess(item_seq, id_embedding)
        attn_mask = self.get_attention_mask(item_seq)
        raw_collaborative_emb = self.trm_encoder(
            input_id_embedding, attn_mask, output_all_encoded_layers=False)[-1]
        collaborative_emb = raw_collaborative_emb[:, -1, :].unsqueeze(1)            .expand(-1, item_seq.size(1), -1)


        text_atn_feature, _ = self.text_attention(text_embedding)
        text_gate_score = self.text_gate(text_atn_feature)
        text_moe_feature = 0
        for i in range(self.num_expert):
            tmp = self.text_experts[i](text_embedding, raw_collaborative_emb)
            text_moe_feature = text_moe_feature +                tmp * text_gate_score[:, i].unsqueeze(1).unsqueeze(1)


        image_atn_feature, _ = self.image_attention(image_embedding)
        image_gate_score = self.image_gate(image_atn_feature)
        image_moe_feature = 0
        for i in range(self.num_expert):
            tmp = self.image_experts[i](image_embedding, raw_collaborative_emb)
            image_moe_feature = image_moe_feature +                tmp * image_gate_score[:, i].unsqueeze(1).unsqueeze(1)

        return {
            'item_seq':     item_seq.detach().cpu(),
            'raw_text':     text_embedding.detach().cpu(),
            'flt_text':     text_moe_feature.detach().cpu(),
            'raw_image':    image_embedding.detach().cpu(),
            'flt_image':    image_moe_feature.detach().cpu(),
            'id_embedding': id_embedding.detach().cpu(),
        }

    def forward(self, data_dict):
        logits, _, _ = self.inner_forward(data_dict)

        return logits

    def inner_forward(self, data_dict):
        item_seq, seq_len, target = self.load_basic_SR_data(data_dict)


        id_embedding, text_embedding, image_embedding = self.item_multimodal_encoding(item_seq)

        input_id_embedding = self.id_emb_preprocess(item_seq, id_embedding)
        attn_mask = self.get_attention_mask(item_seq)
        raw_collaborative_emb = self.trm_encoder(input_id_embedding, attn_mask, output_all_encoded_layers=False)[-1]
        collaborative_emb = raw_collaborative_emb[:, -1, :].unsqueeze(1).expand(-1, item_seq.size(1), -1)


        text_atn_feature, _ = self.text_attention(text_embedding)
        text_gate_score = self.text_gate(text_atn_feature)

        text_moe_feature = 0
        for i in range(self.num_expert):
            text_expert = self.text_experts[i]
            tmp_text_feature = text_expert(text_embedding, raw_collaborative_emb)
            text_moe_feature += tmp_text_feature * text_gate_score[:, i].unsqueeze(1).unsqueeze(1)


        image_atn_feature, _ = self.image_attention(image_embedding)
        image_gate_score = self.image_gate(image_atn_feature)
        image_moe_feature = 0
        for i in range(self.num_expert):
            image_expert = self.image_experts[i]
            tmp_image_feature = image_expert(image_embedding, raw_collaborative_emb)
            image_moe_feature += tmp_image_feature * image_gate_score[:, i].unsqueeze(1).unsqueeze(1)


        text_candidate = self.text_proj(self.text_embedding_table.weight)
        image_candidate = self.image_proj(self.image_embedding_table.weight)
        text_only_logits = self.emb_norm_layer(text_moe_feature[:, -1]) @ self.emb_norm_layer(
            text_candidate).t() / self.tem
        image_only_logits = self.emb_norm_layer(image_moe_feature[:, -1]) @ self.emb_norm_layer(
            image_candidate).t() / self.tem


        text_only_output = text_only_logits
        image_only_output = image_only_logits

        text_mu = self.mapping_T_MLP_mu(torch.sigmoid(text_only_output).clone().detach())
        text_sigma = self.mapping_T_MLP_sigma(
            torch.sigmoid(text_only_output).clone().detach()
        )

        img_mu = self.mapping_IS_MLP_mu(
            torch.sigmoid(image_only_output).clone().detach()
        )
        img_sigma = self.mapping_IS_MLP_sigma(
            torch.sigmoid(image_only_output).clone().detach()
        )

        text_moe_feature = self.adaIN(text_moe_feature, text_mu, text_sigma)
        image_moe_feature = self.adaIN(image_moe_feature, img_mu, img_sigma)

        mm_input_feature = torch.cat([text_moe_feature,
                                      image_moe_feature,
                                      id_embedding], dim=-1)

        mm_input_feature = self.mm_emb_preprocess(item_seq, mm_input_feature)
        final_mm_feature = self.fuse_expert(mm_input_feature, attn_mask, output_all_encoded_layers=False)[-1]
        final_mm_feature = self.emb_norm_layer(final_mm_feature[:, -1])

        gate_input = torch.cat([text_moe_feature.mean(1), image_moe_feature.mean(1),
                                raw_collaborative_emb.mean(1)], dim=-1)
        fusion_factor = self.fuse_gate(gate_input)

        text_candidate = self.emb_norm_layer(self.text_proj(self.text_embedding_table.weight))
        image_candidate = self.emb_norm_layer(self.image_proj(self.image_embedding_table.weight))
        id_candidate = self.emb_norm_layer(self.id_embedding_table.weight)

        text_logits = final_mm_feature[:, :self.embed_size] @ text_candidate.t() / self.tem
        image_logits = final_mm_feature[:, self.embed_size: self.embed_size * 2] @ image_candidate.t() / self.tem
        id_logits = final_mm_feature[:, self.embed_size * 2:] @ id_candidate.t() / self.tem
        logits = self._compute_dynamic_fused_logits(text_logits, image_logits, id_logits, fusion_factor)

        unimodal_loss = (self.cross_entropy(text_only_logits, target) +                         self.cross_entropy(image_only_logits, target)) / 2.

        align_loss = self._compute_alignment_loss(
            fusion_factor, text_only_logits, image_only_logits, target
        )

        return logits, unimodal_loss, align_loss

    def id_emb_preprocess(self, item_seq, input_embedding):

        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.id_position_embedding(position_ids)


        processed_embedding = input_embedding + position_embedding
        processed_embedding = self.id_layer_norm(processed_embedding)
        processed_embedding = self.id_input_dropout(processed_embedding)

        return processed_embedding

    def mm_emb_preprocess(self, item_seq, input_embedding):

        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.mm_position_embedding(position_ids)


        processed_embedding = input_embedding + position_embedding
        processed_embedding = self.mm_layer_norm(processed_embedding)
        processed_embedding = self.mm_input_dropout(processed_embedding)

        return processed_embedding

    def get_attention_mask(self, item_seq, bidirectional=False):
        attention_mask = (item_seq != 0)
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        if not bidirectional:
            extended_attention_mask = torch.tril(extended_attention_mask.expand((-1, -1, item_seq.size(-1), -1)))
        extended_attention_mask = torch.where(extended_attention_mask, 0., -10000.)
        return extended_attention_mask

    def _compute_dynamic_fused_logits(self, text_logits, img_logits, id_logits, fusion_factor):
        modality_logits = torch.stack([text_logits, img_logits], dim=-1)
        agg_logits = (modality_logits * F.softmax(modality_logits * fusion_factor.unsqueeze(-1), dim=-1)).sum(
            dim=-1)
        agg_logits = (id_logits + agg_logits * 2) / 3
        return agg_logits

    def _compute_alignment_loss(self, fusion_factor, text_only_logits,
                                image_only_logits, target):

        rank_text = self._compute_rank(text_only_logits, target)
        rank_image = self._compute_rank(image_only_logits, target)

        y = torch.sign(rank_image - rank_text).detach()
        f = fusion_factor.squeeze(-1)

        align_loss = F.relu(0 - y * f).mean()
        return align_loss

    def _compute_rank(self, logits, target):

        with torch.no_grad():
            target_score = logits.gather(1, target.unsqueeze(1))
            rank = (logits > target_score).sum(dim=1).float()
        return rank


def MDoE4SR_V2_1_config():
    parser = HyperParamDict('MDoE4SR_V2_1 default hyper-parameters')
    parser.add_argument('--model', default='MDoE4SR_V2_1', type=str)
    parser.add_argument('--model_type', default='Knowledge', choices=['Sequential', 'Knowledge'])
    parser.add_argument('--embed_size', default=64, type=int)
    parser.add_argument('--lamda', default=1., type=float)
    parser.add_argument('--beta', default=0.1, type=float, help='weight for fusion-factor alignment loss')

    parser.add_argument('--num_expert', default=2, type=int)
    parser.add_argument('--n_layers', default=2, type=int)
    parser.add_argument('--kernel_size', default=7, type=int)
    parser.add_argument('--num_bands', default=6, type=int)
    parser.add_argument('--freq_dropout_prob', default=0.4, type=float)
    parser.add_argument('--l2_norm', default=False, type=bool)
    parser.add_argument('--temperature', default=1., type=float)
    parser.add_argument('--ffn_hidden', default=256, type=int, help='hidden dim for feed forward network')
    parser.add_argument('--num_blocks', default=2, type=int, help='number of transformer block')
    parser.add_argument('--num_heads', default=2, type=int, help='number of head for multi-head attention')
    parser.add_argument('--hidden_dropout', default=0.5, type=float, help='hidden state dropout rate')
    parser.add_argument('--attn_dropout', default=0.5, type=float, help='dropout rate for attention')
    parser.add_argument('--layer_norm_eps', default=1e-12, type=float, help='transformer layer norm eps')
    parser.add_argument('--initializer_range', default=0.02, type=float, help='transformer params initialize range')
    parser.add_argument('--loss_type', default='CE', type=str, choices=['CE', 'BPR', 'BCE', 'CUSTOM'])


    parser.add_argument('--noise_sigma', default=0.0, type=float,
                        help='relative std of Gaussian noise added to text/'
                             'image embeddings at test time (0 = disabled)')
    return parser


if __name__ == '__main__':
    pass
