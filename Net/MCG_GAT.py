import torch
import torch.nn as nn
import torch.nn.functional as F
import MCG_Relationship

class MCG_GAT_layer(nn.Module):
    """
    Combined layer: includes "intra-sample update + inter-sample update" as one complete GAT layer
    """

    def __init__(self, in_dim, hidden_dim, dropout=0.1, residual=True, deviation_type='l2', num_nodes=160):
        super(MCG_GAT_layer, self).__init__()
        self.residual = residual
        self.dropout = dropout
        # Deviation metric for the individual (deviation) vector, paper Sec.3.3 default: L2
        self.deviation_type = deviation_type

        # ========== Submodule 1: Intra-sample GAT update ==========
        self.intra_linear = nn.Linear(in_dim, hidden_dim)
        self.intra_ln = nn.LayerNorm(hidden_dim)

        # ========== Submodule 2: Inter-sample GAT update ==========
        self.inter_linear = nn.Linear(hidden_dim, hidden_dim)
        self.inter_ln = nn.LayerNorm(hidden_dim)

        # ========== Residual connection adaptation (across combined layers) ==========
        if residual and in_dim != hidden_dim:
            self.residual_linear = nn.Linear(in_dim, hidden_dim)
        else:
            self.residual_linear = nn.Identity()
        
        # ========== Buffer for storing healthy sample information ==========
        # [1, num_nodes, hidden_dim] stores the sum of x_intra for all y==0 samples
        self.register_buffer('healthy_sum_buffer', torch.zeros(1, num_nodes, hidden_dim))
        # [1] stores the count of y==0 samples
        self.register_buffer('healthy_count_buffer', torch.zeros(1))

    def _gcn_norm(self, adj):
        """GAT symmetric normalization: adapted for 0-1 binary connectivity matrix"""
        # Stability fix: similarity/conv-based priors can contain negative entries.
        # Negative edge weights make node degree <= 0, and pow(neg, -0.5) => NaN.
        # Treat negative entries as no-edge and clamp degree to a safe minimum.
        adj = F.relu(adj)
        N = adj.shape[-1]
        I = torch.eye(N, device=adj.device, dtype=adj.dtype)
        adj_hat = adj + I  # Add self-loop
        deg = torch.sum(adj_hat, dim=-1)  # Calculate degree
        deg_inv_sqrt = torch.pow(torch.clamp(deg, min=1e-4), -0.5)
        deg_inv_sqrt = torch.diag_embed(deg_inv_sqrt)
        adj_norm = torch.matmul(torch.matmul(deg_inv_sqrt, adj_hat), deg_inv_sqrt)
        return adj_norm

    def forward(self, x, x_healthy, adj_intra, adj_inter, y=None, healthy_update=0):
        """
        Single combined layer forward pass: intra-sample update → inter-sample update
        Args:
            x: Input features [B,160,D_in]
            adj_intra: Intra-sample 0-1 connectivity matrix [B,160,160]
            adj_inter: Inter-sample 0-1 connectivity matrix [B,B]
            y: Label tensor with shape [B], used for healthy update mode
            healthy_update: Mode flag, 0 or 1, enables healthy update when set to 1
        Returns:
            out: Combined layer output features [B,160,D_hidden]
            individual: Distance vector between each sample and healthy reference [B, 160], None if conditions not met
        """
        B, N, D = x.shape  # B=batch, N=160, D=in_dim
        residual = self.residual_linear(x)  # Baseline value for residual connection
        # ========== Step 1: Intra-sample GAT update ==========
        # 1. Normalize intra-sample connectivity matrix
        adj_intra_norm = self._gcn_norm(adj_intra)  # [B,160,160]
        # 2. Feature transformation + neighborhood aggregation
        x_intra = self.intra_linear(x)  # [B,160,hidden_dim]
        x_intra = torch.bmm(adj_intra_norm, x_intra)  # [B,160,hidden_dim]
        # 3. Normalization + activation + Dropout
        x_intra = self.intra_ln(x_intra)
        x_intra = F.relu(x_intra)
        x_intra = F.dropout(x_intra, p=self.dropout, training=self.training)
        
        # If y is not None and healthy_update is 1, calculate and store healthy sample information
        if y is not None and healthy_update == 1:
            # Find all indices where y==0
            healthy_mask = (y == 0)  # [B], bool
            healthy_count = healthy_mask.sum()  # Record count
            if healthy_count > 0:
                # Extract all x_intra where y==0 and sum them
                healthy_features = x_intra[healthy_mask]  # [num_healthy, 160, hidden_dim]
                healthy_sum = torch.sum(healthy_features, dim=0, keepdim=True)  # [1, 160, hidden_dim]
                
                # Store in class buffer
                self.healthy_sum_buffer += healthy_sum
                self.healthy_count_buffer += healthy_count
        
        # Calculate distance between each sample and healthy reference to get individual vector
        individual = None
        if self.healthy_count_buffer[0] > 0:
            # Calculate healthy reference mean: [1, 160, hidden_dim]
            healthy_mean = self.healthy_sum_buffer / (self.healthy_count_buffer + 1e-8)

            # Paper Eq.(7): deviation vector via L2 distance per patch (default setting)
            # x_intra: [B, 160, hidden_dim], healthy_mean: [1, 160, hidden_dim]
            if self.deviation_type == 'l2':
                individual = torch.norm(x_intra - healthy_mean, p=2, dim=-1)  # [B, 160]
            else:
                # Optional cosine-distance alternative
                x_norm = torch.clamp(torch.norm(x_intra, p=2, dim=-1, keepdim=True), min=1e-8)
                healthy_norm = torch.clamp(torch.norm(healthy_mean, p=2, dim=-1, keepdim=True), min=1e-8)
                cosine_sim = torch.sum(x_intra * healthy_mean, dim=-1) / (x_norm.squeeze(-1) * healthy_norm.squeeze(-1))
                individual = 1.0 - cosine_sim  # cosine distance

        # ========== Step 2: Inter-sample GAT update ==========
        # 1. Dimension transformation: [B,160,D] → [160,B,D]
        if healthy_update == 0:
            x_intra = torch.concat([x_intra, x_healthy], dim=0)
        x_reshaped = x_intra.permute(1, 0, 2)  # [160,B,hidden_dim]
        # 2. Normalize inter-sample connectivity matrix + expand dimensions
        adj_inter_norm = self._gcn_norm(adj_inter)  # [B,B]
        # adj_inter_expand = adj_inter_norm.unsqueeze(0).repeat(N, 1, 1)  # [160,B,B]
        # 3. Feature transformation + cross-sample aggregation
        x_inter = self.inter_linear(x_reshaped)  # [160,B,hidden_dim]
        x_inter = torch.bmm(adj_inter_norm, x_inter)  # [160,B,hidden_dim]
        # 4. Restore dimensions + normalization + activation + Dropout
        x_inter = x_inter.permute(1, 0, 2)  # [B,160,hidden_dim]
        x_inter = self.inter_ln(x_inter)
        x_inter = F.relu(x_inter)
        x_inter = F.dropout(x_inter, p=self.dropout, training=self.training)

        # ========== Combined layer residual connection ==========
        if healthy_update == 0:
            out = x_inter[:-1, :, :] + residual
        else:
            out = x_inter + residual

        return out, individual


class MCG_GAT(nn.Module):
    """
    Stacked GAT: allows defining the total number of "intra-sample + inter-sample" combined layers
    """

    def __init__(self,
                 in_dim=128,
                 hidden_dim=128,
                 num_classes=10,
                 num_layers=3,  # Core parameter: total number of combined layers (each layer = intra-sample + inter-sample)
                 dropout=0.1,
                 residual=True,
                 deviation_type='l2',
                 router_norm=True,
                 router_mode='original',
                 num_patches=80):
        super(MCG_GAT, self).__init__()
        self.router_norm = router_norm
        self.router_mode = router_mode
        self.num_patches = num_patches  # 每模态 patch 数，总节点数为 2*num_patches
        P = num_patches
        self.Relationship = MCG_Relationship.GraphRelationship(num_patches=P)

        # ========== Stack multiple combined layers ==========
        self.gcn_layers = nn.ModuleList()
        # First layer: in_dim → hidden_dim
        self.gcn_layers.append(MCG_GAT_layer(in_dim, hidden_dim, 0., residual, deviation_type, num_nodes=2 * P))
        # Subsequent layers: hidden_dim → hidden_dim (stack num_layers-1 layers)
        for _ in range(num_layers - 1):
            self.gcn_layers.append(MCG_GAT_layer(hidden_dim, hidden_dim, 0., residual, deviation_type, num_nodes=2 * P))

        # ========== Initial graph A_original (paper Eq.5) ==========
        # Nodes 0-(P-1): MRI patches; P-(2P-1): PET patches.
        # Intra-modal fully connected; inter-modal edges only at spatially aligned positions.
        A_original = torch.zeros(2 * P, 2 * P)
        A_original[:P, :P] = 1.0   # MRI intra-modal fully connected
        A_original[P:, P:] = 1.0   # PET intra-modal fully connected
        idx = torch.arange(P)
        A_original[idx, idx + P] = 1.0   # cross-modal aligned positions
        A_original[idx + P, idx] = 1.0
        self.register_buffer('A_original', A_original)

        # ========== Classification head ==========
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 * num_layers, hidden_dim),  # Concatenate mean + max pooling
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        # ========== Router selection ==========
        self.router = nn.Sequential(
            nn.Linear(2 * P * num_layers, 128),  # Concatenate mean + max pooling
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_layers),
            nn.Softmax(dim=-1)
        )
        if router_mode == 'gate':
            # 门控路由使用各层池化特征，并通过 sigmoid 生成独立门控权重
            self.router_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2 * num_layers, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_layers),
                nn.Sigmoid()
            )

    def reset_healthy_buffers(self):
        """Reset healthy-reference accumulators before constructing a new prototype."""
        for layer in self.gcn_layers:
            layer.healthy_sum_buffer.zero_()
            layer.healthy_count_buffer.zero_()

    def forward(self, x, y=None, healthy_update=1, return_internals=False):
        """
        Forward propagation: execute "intra-sample + inter-sample" updates layer by layer → pooling → classification
        Args:
            x: Input features [B,160,128]
            adj_intra: Intra-sample 0-1 connectivity matrix [B,160,160]
            adj_inter: Inter-sample 0-1 connectivity matrix [B,B]
        Returns:
            logits: Classification predictions [B,num_classes]
        """
        B = x.shape[0]  # Get batch size

        out = x
        individuals = []
        pools = []
        loss_healthy = 0.0
        internals = {'hemi_priors': [], 'cmar_priors': [], 'adj_intra': []} if return_internals else None
        # Execute combined layers sequentially (each layer = intra-sample update + inter-sample update)
        for layer in self.gcn_layers:
            x1 = out[:, :self.num_patches, :]
            x2 = out[:, self.num_patches:, :]
            x_healthy = layer.healthy_sum_buffer / layer.healthy_count_buffer
            x1_healthy = x_healthy[:, :self.num_patches, :]
            x2_healthy = x_healthy[:, self.num_patches:, :]
            hemi = self.Relationship.HemisphereRelationship(x1, x2)
            cmar = self.Relationship.InterSubjectRelationship(x1, x2)
            adj_intra = self.A_original.unsqueeze(0) + hemi + cmar  # [b, 160, 160], Eq.(5)
            if return_internals:
                internals['hemi_priors'].append(hemi.detach())
                internals['cmar_priors'].append(cmar.detach())
                internals['adj_intra'].append(adj_intra.detach())
            if healthy_update == 1:
                adj_inter, loss_healthy_ = self.Relationship.PerNodeRelationship(x1, x2)
                out, individual = layer(out, x_healthy, adj_intra, adj_inter, y, healthy_update)  # 每轮都是“样本内→样本间”
                continue
            else:
                adj_inter, loss_healthy_ = self.Relationship.PerNodeRelationship(x1, x2, x1_healthy, x2_healthy, y)         # [160, b, b]

            out, individual = layer(out, x_healthy, adj_intra, adj_inter, y, healthy_update)  # 每轮都是“样本内→样本间”
            individuals.append(individual)
            pool_mean = torch.mean(out, dim=1)  # [B,hidden_dim]
            pool_max = torch.max(out, dim=1)[0]  # [B,hidden_dim]
            pool_feature = torch.cat([pool_mean, pool_max], dim=1)  # [B,2*hidden_dim]
            pools.append(pool_feature)
            loss_healthy += loss_healthy_

        if healthy_update == 1:
            return

        individuals = torch.stack(individuals, dim=1)  # [B, num_layers, 160]
        pools = torch.stack(pools, dim=1)  # [B, num_layers, 2*hidden_dim]
        if self.router_mode == 'gate':
            # 以各层池化特征为路由输入，生成 sigmoid 独立门控权重
            w_individuals = self.router_gate(pools.reshape(B, -1))  # [B, num_layers]
        else:
            if self.router_norm:
                # 按层对偏差向量进行幅值归一
                individuals_n = individuals / (individuals.mean(dim=-1, keepdim=True) + 1e-8)
            else:
                individuals_n = individuals
            w_individuals = self.router(individuals_n.view(B, -1))  # [B, num_layers]
        # w_individuals: [B, num_layers] -> [B, num_layers, 1] for broadcasting
        w_individuals_expanded = w_individuals.unsqueeze(-1)  # [B, num_layers, 1]
        # Weighted pooling features
        weighted_pools = pools * w_individuals_expanded  # [B, num_layers, 2*hidden_dim]
        # Concatenate all weighted pooling features
        pool_feature = weighted_pools.view(B, -1)  # [B, num_layers * 2 * hidden_dim]
        
        # ========== Classification ==========
        logits = self.classifier(pool_feature)

        if return_internals:
            internals.update({
                'individuals': individuals,          # [B,3,160] 各层patch级L2偏差
                'router_weights': w_individuals,     # [B,3]
                'pools': pools,                      # [B,3,256] 未加权池化
                'weighted_pool_feature': pool_feature,                    # [B,768] router加权拼接
                'unweighted_pool_feature': pools.reshape(B, -1),          # [B,768] 无router对比
            })
            return logits, loss_healthy, internals
        return logits, loss_healthy



