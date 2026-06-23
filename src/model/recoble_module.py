import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as fn

def activation_layer(activation_name='relu', emb_dim=None):

    if activation_name is None:
        activation = None
    elif isinstance(activation_name, str):
        if activation_name.lower() == 'sigmoid':
            activation = nn.Sigmoid()
        elif activation_name.lower() == 'tanh':
            activation = nn.Tanh()
        elif activation_name.lower() == 'relu':
            activation = nn.ReLU()
        elif activation_name.lower() == 'leakyrelu':
            activation = nn.LeakyReLU()
        elif activation_name.lower() == 'dice':
            activation = Dice(emb_dim)
        elif activation_name.lower() == 'none':
            activation = None
    elif issubclass(activation_name, nn.Module):
        activation = activation_name()
    else:
        raise NotImplementedError("activation function {} is not implemented".format(activation_name))

    return activation

class Dice(nn.Module):


    def __init__(self, emb_size):
        super(Dice, self).__init__()

        self.sigmoid = nn.Sigmoid()
        self.alpha = torch.zeros((emb_size,))

    def forward(self, score):
        self.alpha = self.alpha.to(score.device)
        score_p = self.sigmoid(score)

        return self.alpha * (1 - score_p) * score + score_p * score

class MultiHeadAttention(nn.Module):


    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps):
        super(MultiHeadAttention, self).__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (hidden_size, n_heads)
            )

        self.num_attention_heads = n_heads
        self.attention_head_size = int(hidden_size / n_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.sqrt_attention_head_size = math.sqrt(self.attention_head_size)

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        self.softmax = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(attn_dropout_prob)

        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer).permute(0, 2, 1, 3)
        key_layer = self.transpose_for_scores(mixed_key_layer).permute(0, 2, 3, 1)
        value_layer = self.transpose_for_scores(mixed_value_layer).permute(0, 2, 1, 3)


        attention_scores = torch.matmul(query_layer, key_layer)

        attention_scores = attention_scores / self.sqrt_attention_head_size


        attention_scores = attention_scores + attention_mask


        attention_probs = self.softmax(attention_scores)


        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states

class FeedForward(nn.Module):


    def __init__(self, hidden_size, inner_size, hidden_dropout_prob, hidden_act, layer_norm_eps):
        super(FeedForward, self).__init__()
        self.dense_1 = nn.Linear(hidden_size, inner_size)
        self.intermediate_act_fn = self.get_hidden_act(hidden_act)

        self.dense_2 = nn.Linear(inner_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def get_hidden_act(self, act):
        ACT2FN = {
            "gelu": self.gelu,
            "relu": fn.relu,
            "swish": self.swish,
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
        }
        return ACT2FN[act]

    def gelu(self, x):

        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, input_tensor):
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states

class TransformerLayer(nn.Module):


    def __init__(
            self, n_heads, hidden_size, intermediate_size, hidden_dropout_prob, attn_dropout_prob, hidden_act,
            layer_norm_eps
    ):
        super(TransformerLayer, self).__init__()
        self.multi_head_attention = MultiHeadAttention(
            n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps
        )
        self.feed_forward = FeedForward(hidden_size, intermediate_size, hidden_dropout_prob, hidden_act, layer_norm_eps)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.multi_head_attention(hidden_states, attention_mask)
        feedforward_output = self.feed_forward(attention_output)
        return feedforward_output

class TransformerEncoder(nn.Module):


    def __init__(
            self,
            n_layers=2,
            n_heads=2,
            hidden_size=64,
            inner_size=256,
            hidden_dropout_prob=0.5,
            attn_dropout_prob=0.5,
            hidden_act='gelu',
            layer_norm_eps=1e-12
    ):

        super(TransformerEncoder, self).__init__()
        layer = TransformerLayer(
            n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps
        )
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):

        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers

class MMTransformerEncoderV2(TransformerEncoder):

    def __init__(
            self,
            n_layers=2,
            n_heads=2,
            hidden_size=64,
            inner_size=256,
            hidden_dropout_prob=0.5,
            attn_dropout_prob=0.5,
            hidden_act='gelu',
            layer_norm_eps=1e-12,
            max_len=50,
            pool_factor=5,
    ):
        super(TransformerEncoder, self).__init__()
        layer = MMTransformerLayerV2(
            n_heads=n_heads,
            hidden_size=hidden_size,
            intermediate_size=inner_size,
            hidden_dropout_prob=hidden_dropout_prob,
            attn_dropout_prob=attn_dropout_prob,
            hidden_act=hidden_act,
            layer_norm_eps=layer_norm_eps,
            max_len=max_len,
            pool_factor=pool_factor,
        )
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

class TiedLinear(nn.Module):

    def __init__(self, source_linear: nn.Linear, bias: bool = True):
        super().__init__()
        self.source = source_linear
        if bias:
            self.bias = nn.Parameter(torch.zeros(source_linear.in_features))
        else:
            self.register_parameter('bias', None)

    def forward(self, x):

        return fn.linear(x, self.source.weight.t(), self.bias)

class MMTransformerLayerV2(nn.Module):


    def __init__(
            self, n_heads, hidden_size, intermediate_size, hidden_dropout_prob, attn_dropout_prob, hidden_act,
            layer_norm_eps, max_len=50, pool_factor=5,
    ):
        super(MMTransformerLayerV2, self).__init__()

        self.multi_head_attention = MultiHeadAttention(
            n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps
        )
        self.feed_forward = FeedForward(hidden_size, intermediate_size, hidden_dropout_prob, hidden_act,
                                        layer_norm_eps)


        assert max_len % pool_factor == 0,            f'max_len ({max_len}) must be divisible by pool_factor ({pool_factor})'
        self.pool_factor = pool_factor
        self.pooled_len = max_len // pool_factor
        per_modality_dim = hidden_size // 3
        self.per_modality_dim = per_modality_dim


        self.l_pool = nn.Conv1d(
            in_channels=per_modality_dim, out_channels=per_modality_dim,
            kernel_size=pool_factor, stride=pool_factor,
        )
        self.l_unpool = nn.ConvTranspose1d(
            in_channels=per_modality_dim, out_channels=per_modality_dim,
            kernel_size=pool_factor, stride=pool_factor,
        )
        self.mm_gate = nn.Parameter(torch.zeros(1))


        mm_dim = per_modality_dim * self.pooled_len
        assert mm_dim % n_heads == 0,            f'mm_dim (D*L_pooled = {mm_dim}) must be divisible by n_heads ({n_heads})'
        self.mm_dim = mm_dim


        self.bottleneck_norm = nn.LayerNorm(mm_dim, eps=layer_norm_eps)

        self.mm_multi_head_attention = MultiHeadAttention(
            n_heads, mm_dim, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps
        )


        self.mm_out_proj = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.mm_out_proj.weight)
        nn.init.zeros_(self.mm_out_proj.bias)

    def forward(self, hidden_states, attention_mask):

        B, L, D_3 = hidden_states.size()
        D = D_3 // 3
        L_pooled = self.pooled_len


        attention_output = self.multi_head_attention(hidden_states, attention_mask)


        mm_seq = hidden_states.reshape(B, L, 3, D).permute(0, 2, 3, 1).contiguous()


        mm_seq_flat = mm_seq.reshape(B * 3, D, L)
        mm_seq_pooled = self.l_pool(mm_seq_flat)


        mm_z = mm_seq_pooled.reshape(B, 3, self.mm_dim)


        mm_z = self.bottleneck_norm(mm_z)
        mm_attention_mask = torch.zeros((B, 1, 3, 3), device=attention_mask.device, dtype=mm_z.dtype)
        mm_z = self.mm_multi_head_attention(mm_z, mm_attention_mask)


        mm_decoded_seq = mm_z.reshape(B * 3, D, L_pooled)
        mm_unpooled = self.l_unpool(mm_decoded_seq)
        mm_attention_output = mm_unpooled.reshape(B, 3, D, L).permute(0, 3, 1, 2).reshape(B, L, D_3)


        mm_residual = self.mm_out_proj(mm_attention_output)


        merged = attention_output + self.mm_gate * mm_residual
        fuse_output = self.feed_forward(merged)

        return fuse_output
