import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import List

class VanillaVAE(nn.Module):
    def __init__(self, in_channels: int, latent_dim: int, **kwargs):
        super().__init__()
        self.latent_dim = latent_dim
        
        # ------------------ Encoder ------------------
        self.encoder = nn.Sequential(
            # Layer 1: 3x3卷积 (1,1536) → (1,768)
            nn.Sequential(
                nn.Conv1d(in_channels, 32, kernel_size=3, stride=2, padding=1),
                nn.LayerNorm(768),
                nn.LeakyReLU()
            ),
            # Layer 2: 3x3卷积 (1,768) → (1,384)
            nn.Sequential(
                nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.LayerNorm(384),
                nn.LeakyReLU()
            ),
            # Layer 3: 3x3卷积 (1,384) → (1,192)
            nn.Sequential(
                nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.LayerNorm(192),
                nn.LeakyReLU()
            ),
            # Layer 4: 3x3卷积 (1,192) → (1,96)
            nn.Sequential(
                nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.LayerNorm(96),
                nn.LeakyReLU()
            )
        )
        
        # 编码器输出维度: 256 * 96 = 24,576
        self.encoder_output_dim = 256 * 96
        self.fc_mu = nn.Sequential(
            nn.Linear(self.encoder_output_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.LeakyReLU()
        )
        
        # ------------------ Decoder ------------------
        self.decoder_input = nn.Linear(self.latent_dim, self.encoder_output_dim)
        
        self.decoder = nn.Sequential(
            # Layer 1: 反卷积 (1,96) → (1,192)
            nn.Sequential(
                nn.ConvTranspose1d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.LayerNorm(192),
                nn.LeakyReLU()
            ),
            # Layer 2: 反卷积 (1,192) → (1,384)
            nn.Sequential(
                nn.ConvTranspose1d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.LayerNorm(384),
                nn.LeakyReLU()
            ),
            # Layer 3: 反卷积 (1,384) → (1,768)
            nn.Sequential(
                nn.ConvTranspose1d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.LayerNorm(768),
                nn.LeakyReLU()
            ),
            # Layer 4: 反卷积 (1,768) → (1,1536)
            nn.Sequential(
                nn.ConvTranspose1d(32, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.Tanh()
            )
        )

    def encode(self, x: Tensor) -> List[Tensor]:
        # 输入形状: (batch_size, 1, 1536)
        x = self.encoder(x)  # 输出形状: (batch_size, 256, 96)
        x = torch.flatten(x, start_dim=1)  # 展平为 (batch_size, 256 * 96)
        mu = self.fc_mu(x)
        return mu

    def decode(self, z: Tensor) -> Tensor:
        x = self.decoder_input(z)
        x = x.view(-1, 256, 96)  # 恢复编码器输出形状
        x = self.decoder(x)  # 输出形状: (batch_size, 1, 1536)
        return x

    def forward(self, input: torch.Tensor) -> List[torch.Tensor]:
        # 输入形状: (batch_size, 1, 1536)
        mu = self.encode(input)
        return self.decode(mu)
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def loss_function(self, *args, **kwargs) -> dict:
        recons = args[0]
        input = args[1]
        recons_loss = F.mse_loss(recons, input)
        return recons_loss
    
    def sample(self, num_samples: int, current_device: int, **kwargs) -> torch.Tensor:
        z = torch.randn(num_samples, self.latent_dim)
        z = z.to(current_device)
        samples = self.decode(z)
        return samples

    def generate(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward(x)

class AutoEncoderModel(nn.Module):
    def __init__(self, in_channels: int, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim
        
        # ------------------ Encoder ------------------
        self.encoder = nn.Sequential(
            # Layer 1: 3x3卷积 (1,1536) → (1,768)
            nn.Sequential(
                nn.Conv1d(in_channels, 32, kernel_size=3, stride=2, padding=1),
                nn.LayerNorm(768),
                nn.LeakyReLU()
            ),
            # Layer 2: 3x3卷积 (1,768) → (1,384)
            nn.Sequential(
                nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.LayerNorm(384),
                nn.LeakyReLU()
            ),
            # Layer 3: 3x3卷积 (1,384) → (1,192)
            nn.Sequential(
                nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.LayerNorm(192),
                nn.LeakyReLU()
            ),
            # Layer 4: 3x3卷积 (1,192) → (1,96)
            nn.Sequential(
                nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.LayerNorm(96),
                nn.LeakyReLU()
            )
        )
        
        # 编码器输出维度: 256 * 96 = 24,576
        self.encoder_output_dim = 256 * 96
        self.fc_mu = nn.Sequential(
            nn.Linear(self.encoder_output_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.LeakyReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x.unsqueeze(1))
        x = torch.flatten(x, start_dim=1)
        return self.fc_mu(x).unsqueeze(1)

def extract_encoder_weights(pretrained_path):
    pretrained_dict = torch.load(pretrained_path, map_location="cpu")
    if "state_dict" in pretrained_dict:
        pretrained_dict = pretrained_dict["state_dict"]

    encoder_dict = {}
    for key, value in pretrained_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if key.startswith("encoder.") or key.startswith("fc_mu."):
            encoder_dict[key] = value

    if not encoder_dict:
        raise RuntimeError(
            "No encoder.* or fc_mu.* weights were found in %s" % pretrained_path
        )
    return encoder_dict

class MultiLayerCrossAttention(nn.Module):
    """多层交叉注意力模块，支持堆叠多个交叉注意力层"""
    def __init__(self, num_layers=3, query_dim=768, key_dim=768, hidden_dim=512, num_heads=8):
        super().__init__()
        self.layers = nn.ModuleList([
            self._build_single_layer(query_dim, key_dim, hidden_dim, num_heads)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(query_dim)

    def _build_single_layer(self, query_dim, key_dim, hidden_dim, num_heads):
        """单层交叉注意力结构（含残差连接）"""
        return nn.ModuleDict({
            "attn": nn.MultiheadAttention(
                embed_dim=query_dim,
                kdim=key_dim,
                vdim=key_dim,
                num_heads=num_heads,
                batch_first=True
            ),
            "norm1": nn.LayerNorm(query_dim),
            "ffn": nn.Sequential(
                nn.Linear(query_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, query_dim)
            ),
            "norm2": nn.LayerNorm(query_dim),
        })

    def forward(self, query, key_value, mask=None):
        """
        Args:
            query: (batch, n_cand, 768)
            key_value: (batch, n_yuyan, 2048)
            mask: (batch, n_cand)
        """
        for layer in self.layers:
            # 残差连接1：交叉注意力
            residual = query
            attn_output, _ = layer["attn"](
                query=query,
                key=key_value,
                value=key_value,
                key_padding_mask=~mask.bool() if mask is not None else None
            )
            query = layer["norm1"](residual + attn_output)

            # 残差连接2：前馈网络
            residual = query
            query = layer["norm2"](residual + layer["ffn"](query))

        return self.final_norm(query)

class ConditionalVAE(nn.Module):
    def __init__(self, pred_horizon=3, num_cross_attn_layers=3):
        super().__init__()
        if pred_horizon < 1:
            raise ValueError('pred_horizon must be >= 1')
        # self.auto_encoder = auto_encoder if auto_encoder is not None else AutoEncoderModel(in_channels=1, latent_dim=256)
        # # self.auto_encoder.eval()

        self.num_hidden = 768
        self.pred_horizon = pred_horizon

        self.encoder_base = nn.Sequential(
            nn.Linear(768, self.num_hidden),
            nn.LayerNorm(self.num_hidden),
            nn.ReLU(),
            nn.Linear(self.num_hidden, self.num_hidden),
            nn.LayerNorm(self.num_hidden),
            nn.ReLU(),
        )

        # 多层交叉注意力模块（替换单层）
        self.cross_attn = MultiLayerCrossAttention(
            num_layers=num_cross_attn_layers,  # 层数（例如3层）
            query_dim=768,
            key_dim=768,
            hidden_dim=512,
            num_heads=8
        )

        self.encoder_post = nn.Sequential(
            nn.Linear(self.num_hidden, self.num_hidden),  # 输入维度调整为交叉注意力输出维度
            nn.LayerNorm(self.num_hidden),
            nn.ReLU(),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(self.num_hidden + 768, self.num_hidden),
            nn.LayerNorm(self.num_hidden),
            nn.ReLU(),
            nn.Linear(self.num_hidden, self.num_hidden),
            nn.LayerNorm(self.num_hidden),
            nn.ReLU(),
            nn.Linear(self.num_hidden, self.num_hidden),
            nn.Linear(self.num_hidden, self.pred_horizon * self.num_hidden)
        )

        # Add mu and log_var layers for reparameterization
        self.mu = nn.Linear(self.num_hidden, self.num_hidden)
        self.log_var = nn.Linear(self.num_hidden, self.num_hidden)

    def reparameterize(self, mu, log_var):
        if not self.training:
            return mu
        # Compute the standard deviation from the log variance
        std = torch.exp(0.5 * log_var)
        # Generate random noise using the same shape as std
        eps = torch.randn_like(std)
        # Return the reparameterized sample
        return mu + eps * std

    def condition_on_label(self, z, y):
        y = y.unsqueeze(1)
        return torch.cat((z, y), dim=2)

    def forward(self, x, lang_feat, lang_mask, condition_fts):
        # padded_x = F.pad(x, (0, 768), "constant", 0)
        x_encoded = self.encoder_base(x).unsqueeze(1)
        
        # 使用新变量存储注意力输出
        x_attn_out = self.cross_attn(
            query=x_encoded,
            key_value=lang_feat,
            mask=lang_mask
        )
        
        # 使用新变量存储后处理输出
        x_processed = self.encoder_post(x_attn_out)
        
        mu = self.mu(x_processed)
        log_var = self.log_var(x_processed)
        z = self.reparameterize(mu, log_var)
        
        # 使用新变量存储最终输出
        decoder_input = self.condition_on_label(z, condition_fts)
        decoded = self.decoder(decoder_input)
        decoded = decoded.reshape(
            x.size(0), self.pred_horizon, self.num_hidden
        )
        
        return decoded, mu, log_var


class SPMConditionalVAE(nn.Module):
    """DUET world model conditioned by destination semantics.

    The state predicted by this module lives in DUET's 768-dimensional graph
    space.  The semantic bottleneck follows the SPM implementation described in
    the experiment report: the selected-view semantic and destination semantic
    are projected to 256 dimensions, concatenated, and fused before attending
    back into the language-conditioned state.
    """

    def __init__(
        self,
        view_feat_size=768,
        room_type_feat_size=2048,
        state_dim=768,
        semantic_dim=256,
        pred_horizon=1,
        num_cross_attn_layers=3,
    ):
        super().__init__()
        if pred_horizon < 1:
            raise ValueError('pred_horizon must be >= 1')

        self.view_feat_size = view_feat_size
        self.room_type_feat_size = room_type_feat_size
        self.state_dim = state_dim
        self.semantic_dim = semantic_dim
        self.pred_horizon = pred_horizon

        # Standard DUET R2R features are already 768-dimensional.  Keeping the
        # identity path also makes reconstruction targets stationary.
        if view_feat_size == state_dim:
            self.state_adapter = nn.Identity()
        else:
            self.state_adapter = nn.Sequential(
                nn.Linear(view_feat_size, state_dim),
                nn.LayerNorm(state_dim),
                nn.ReLU(),
            )

        self.encoder_base = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.LayerNorm(state_dim),
            nn.ReLU(),
            nn.Linear(state_dim, state_dim),
            nn.LayerNorm(state_dim),
            nn.ReLU(),
        )
        self.language_cross_attn = MultiLayerCrossAttention(
            num_layers=num_cross_attn_layers,
            query_dim=state_dim,
            key_dim=state_dim,
            hidden_dim=512,
            num_heads=8,
        )
        self.encoder_post = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.LayerNorm(state_dim),
            nn.ReLU(),
        )

        self.view_semantic_projection = nn.Sequential(
            nn.Linear(view_feat_size, semantic_dim),
            nn.ReLU(),
            nn.Linear(semantic_dim, semantic_dim),
        )
        self.room_semantic_projection = nn.Sequential(
            nn.Linear(room_type_feat_size, semantic_dim),
            nn.ReLU(),
            nn.Linear(semantic_dim, semantic_dim),
        )
        self.spm = nn.Sequential(
            nn.Linear(semantic_dim * 2, semantic_dim),
            nn.ReLU(),
            nn.Linear(semantic_dim, semantic_dim),
        )
        self.spm_cross_attn = MultiLayerCrossAttention(
            num_layers=num_cross_attn_layers,
            query_dim=state_dim,
            key_dim=semantic_dim,
            hidden_dim=512,
            num_heads=8,
        )
        self.condition_fusion = nn.Sequential(
            nn.Linear(state_dim * 2, state_dim),
            nn.LayerNorm(state_dim),
            nn.ReLU(),
        )

        self.mu = nn.Linear(state_dim, state_dim)
        self.log_var = nn.Linear(state_dim, state_dim)
        self.decoder = nn.Sequential(
            nn.Linear(state_dim * 2, state_dim),
            nn.LayerNorm(state_dim),
            nn.ReLU(),
            nn.Linear(state_dim, state_dim),
            nn.LayerNorm(state_dim),
            nn.ReLU(),
            nn.Linear(state_dim, pred_horizon * state_dim),
        )

    def encode_state_target(self, view_fts):
        """Convert raw panorama features to the CVAE reconstruction space."""
        return self.state_adapter(view_fts)

    def reparameterize(self, mu, log_var):
        if not self.training:
            return mu
        std = torch.exp(0.5 * log_var)
        return mu + torch.randn_like(std) * std

    def _semantic_target(self, target_visual_fts, target_room_type_fts):
        if target_visual_fts is not None:
            target = self.view_semantic_projection(target_visual_fts.detach())
        elif target_room_type_fts is not None:
            target = self.room_semantic_projection(target_room_type_fts.detach())
        else:
            raise ValueError(
                'SPMConditionalVAE requires target_visual_fts or '
                'target_room_type_fts'
            )
        return F.normalize(target, p=2, dim=-1)

    def forward(
        self,
        selected_view_fts,
        lang_feat,
        lang_mask,
        pre_action_embed,
        target_visual_fts=None,
        target_room_type_fts=None,
    ):
        if selected_view_fts.dim() == 3:
            selected_view_fts = selected_view_fts.squeeze(1)
        if pre_action_embed.dim() == 2:
            pre_action_embed = pre_action_embed.unsqueeze(1)

        state = self.encode_state_target(selected_view_fts)
        query = self.encoder_base(state).unsqueeze(1)
        language_state = self.language_cross_attn(
            query=query,
            key_value=lang_feat,
            mask=lang_mask,
        )
        language_state = self.encoder_post(language_state)

        view_semantic = self.view_semantic_projection(
            selected_view_fts.detach()
        ).unsqueeze(1)
        view_semantic = F.normalize(view_semantic, p=2, dim=-1)
        target_semantic = self._semantic_target(
            target_visual_fts,
            target_room_type_fts,
        )
        if target_semantic.dim() == 2:
            target_semantic = target_semantic.unsqueeze(1)
        z_sp = self.spm(torch.cat([view_semantic, target_semantic], dim=-1))

        semantic_state = self.spm_cross_attn(
            query=language_state,
            key_value=z_sp,
        )
        condition = self.condition_fusion(
            torch.cat([language_state, semantic_state], dim=-1)
        )

        mu = self.mu(condition)
        log_var = self.log_var(condition)
        z = self.reparameterize(mu, log_var)
        decoded = self.decoder(torch.cat([z, pre_action_embed], dim=-1))
        decoded = decoded.reshape(
            selected_view_fts.size(0), self.pred_horizon, self.state_dim
        )
        return decoded, mu, log_var



# # Define a loss function that combines binary cross-entropy and Kullback-Leibler divergence
# def loss_function(recon_x, x, mu, logvar):
#     # Compute the binary cross-entropy loss between the reconstructed output and the input data
#     BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction="sum")
#     # Compute the Kullback-Leibler divergence between the learned latent variable distribution and a standard Gaussian distribution
#     KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
#     # Combine the two losses by adding them together and return the result
#     return BCE + KLD

# # Forward pass
# encoded, decoded, mu, log_var = model(data)

# # Compute the loss and perform backpropagation
# KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
# loss = criterion(decoded, data) + 3 * KLD
# optimizer.zero_grad()
# loss.backward()
# optimizer.step()
