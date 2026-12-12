from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class GraphRelationship(nn.Module):
    def __init__(self, similarity_type: str = 'cosine', temperature: float = 1, num_patches: int = 80):
        """
        Initialize GraphRelationship class for computing similarity matrices between two sets of vectors
        Args:
            similarity_type: Similarity computation type, supports 'cosine' (cosine similarity), 'dot' (dot product), 'euclidean' (normalized Euclidean distance)
            temperature: Temperature parameter for loss calculation
            num_patches: patches per modality; total node count = 2*num_patches
        """
        super(GraphRelationship, self).__init__()
        self.similarity_type = similarity_type
        self.temperature = temperature
        self.P = num_patches
        H = num_patches // 2  # hemisphere split (patch axis-0 layers {0,1} vs {2,3})
        self.H = H
        # Registered as buffers so they follow model.cuda()/cpu() automatically
        self.register_buffer('diag_mask_P', torch.eye(num_patches, dtype=torch.float32))
        self.register_buffer('diag_mask_H', torch.eye(H, dtype=torch.float32))

        # Add two convolutional layers for processing similarity matrices
        self.conv_sim_mat1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),  # [B,1,80,80] -> [B,16,80,80]
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=5, padding=2)  # [B,16,80,80] -> [B,1,80,80]
        )
        self.conv_sim_mat2 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),  # [B,1,80,80] -> [B,16,80,80]
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=5, padding=2)  # [B,16,80,80] -> [B,1,80,80]
        )

        # Add two convolutional layers for processing cross-subject relationship sub-matrices
        self.conv_top_right = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),  # [B,1,80,80] -> [B,16,80,80]
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=5, padding=2)  # [B,16,80,80] -> [B,1,80,80]
        )
        self.conv_bottom_left = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),  # [B,1,80,80] -> [B,16,80,80]
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=5, padding=2)  # [B,16,80,80] -> [B,1,80,80]
        )

    def _compute_similarity(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor with shape [B, 80, 128]
               - B: batch size
               - 80: number of vectors in each group
               - 128: feature dimension of each vector
        Returns:
            final_matrix: Final 80×80 matrix, only diagonals of top-right/bottom-left 40×40 sub-matrices have values, shape [B, 80, 80]
        """

        batch_size = x.shape[0]
        N = x.shape[1]
        device = x.device
        dtype = x.dtype

        x = x.reshape(batch_size, 2, N // 2, -1)

        # Step 1: Split dimension 1 into two groups of vectors, getting two tensors of [B, 40, 128]
        x1 = x[:, 0, :, :]  # 第一组：[B, 40, 128]
        x2 = x[:, 1, :, :]  # 第二组：[B, 40, 128]

        # Step 2: Compute 40×40 similarity matrix (core logic)
        if self.similarity_type == 'cosine':
            # Cosine similarity: (x1 · x2) / (||x1|| * ||x2||)
            x1_norm = F.normalize(x1, p=2, dim=-1)  # [B, 40, 128]
            x2_norm = F.normalize(x2, p=2, dim=-1)  # [B, 40, 128]
            similarity_matrix = torch.bmm(x1_norm, x2_norm.transpose(1, 2))  # [B,40,40]

        elif self.similarity_type == 'dot':
            # Dot product similarity: directly compute vector inner product
            similarity_matrix = torch.bmm(x1, x2.transpose(1, 2))  # [B, 40, 40]

        elif self.similarity_type == 'euclidean':
            # Euclidean distance (normalized to 0-1 range, smaller distance means higher similarity)
            x1_expand = x1.unsqueeze(2)  # [B, 40, 1, 128]
            x2_expand = x2.unsqueeze(1)  # [B, 1, 40, 128]
            euclidean_dist = torch.norm(x1_expand - x2_expand, p=2, dim=-1)  # [B,40,40]
            # 归一化到0-1（距离越小，相似度越接近1）
            max_dist = euclidean_dist.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
            similarity_matrix = 1 - (euclidean_dist / (max_dist + 1e-8))  # Add small value to avoid division by zero

        else:
            raise ValueError(f"不支持的相似度类型 {self.similarity_type}，可选：cosine/dot/euclidean")

        # Step 3: Keep only the main diagonal of 40×40 matrix (set others to zero)
        diag_40 = similarity_matrix #* self.diag_mask_40  # [B,40,40]

        return diag_40

    def HemisphereRelationship(self, x_input1: torch.Tensor, x_input2: torch.Tensor) -> torch.Tensor:
        """
        Forward propagation: compute similarity matrices of two tensors, concatenate to 80×80 main diagonal
        Args:
            x_input1: First input tensor, shape [B,80,128]
            x_input2: Second input tensor, shape [B,80,128]
        Returns:
            combined_sim_mat: Concatenated similarity matrix, shape [B,80,80] (main diagonal contains two 40×40 matrices)
        """
        # Step 1: Compute 80×80 similarity matrices for two inputs separately
        sim_mat1 = self._compute_similarity(x_input1)  # [B,40,40]
        sim_mat2 = self._compute_similarity(x_input2)  # [B,40,40]

        # Step 1.5: Process similarity matrices through convolutional layers
        # Adjust dimensions to [B,1,40,40] to fit Conv2d input
        sim_mat1 = sim_mat1.unsqueeze(1)  # [B,1,40,40]
        sim_mat2 = sim_mat2.unsqueeze(1)  # [B,1,40,40]

        # Process through respective convolutional layers, keeping size unchanged
        sim_mat1 = self.conv_sim_mat1(sim_mat1)  # [B,1,40,40]
        sim_mat2 = self.conv_sim_mat2(sim_mat2)  # [B,1,40,40]

        # Restore dimensions to [B,40,40]
        sim_mat1 = sim_mat1.squeeze(1)  # [B,40,40]
        sim_mat2 = sim_mat2.squeeze(1)  # [B,40,40]

        P, H = self.P, self.H
        final_matrix1 = torch.zeros(x_input1.shape[0], P, P, device=x_input1.device, dtype=x_input1.dtype)
        final_matrix1[:, 0:H, H:P] = sim_mat1 * self.diag_mask_H
        final_matrix1[:, H:P, 0:H] = sim_mat1 * self.diag_mask_H
        final_matrix2 = torch.zeros(x_input1.shape[0], P, P, device=x_input1.device, dtype=x_input1.dtype)
        final_matrix2[:, 0:H, H:P] = sim_mat2 * self.diag_mask_H
        final_matrix2[:, H:P, 0:H] = sim_mat2 * self.diag_mask_H

        # Step 2: Create 2P×2P zero matrix (same device and data type as input)
        batch_size = x_input1.shape[0]
        combined_sim_mat = torch.zeros(
            batch_size, 2 * P, 2 * P,
            device=x_input1.device,
            dtype=x_input1.dtype
        )

        # Step 3: Place two similarity matrices at main diagonal positions
        combined_sim_mat[:, 0:P, 0:P] = final_matrix1
        combined_sim_mat[:, P:2 * P, P:2 * P] = final_matrix2

        return combined_sim_mat

    def InterSubjectRelationship(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x1: First input tensor, shape [B,80,128]
            x2: Second input tensor, shape [B,80,128]
        Returns:
            cross_sim_mat: Global similarity matrix, shape [B,160,160]
        """

        # Merge all vectors from two tensors (optional: if computing pairwise similarity of x1+x2's 80 vectors, use this)
        combined_vec = torch.cat([x1, x2], dim=1)  # 全局80+80=160维

        # 4. Compute 80×80 global similarity matrix
        if self.similarity_type == 'cosine':
            # Cosine similarity: L2 normalization followed by matrix multiplication
            vec_norm = F.normalize(combined_vec, p=2, dim=-1)  # [B,80,128]
            cross_sim_mat = torch.bmm(vec_norm, vec_norm.transpose(1, 2))  # [B,80,80]

        elif self.similarity_type == 'dot':
            # Dot product similarity: direct matrix multiplication
            cross_sim_mat = torch.bmm(combined_vec, combined_vec.transpose(1, 2))  # [B,80,80]

        elif self.similarity_type == 'euclidean':
            # Euclidean distance: broadcast computation of all vector pair distances, normalize to 0-1
            vec_expand1 = combined_vec.unsqueeze(2)  # [B,80,1,128]
            vec_expand2 = combined_vec.unsqueeze(1)  # [B,1,80,128]
            euclidean_dist = torch.norm(vec_expand1 - vec_expand2, p=2, dim=-1)  # [B,80,80]
            # Normalize by batch (avoid distance range differences across batches)
            max_dist = euclidean_dist.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
            cross_sim_mat = 1 - (euclidean_dist / (max_dist + 1e-8))  # Smaller distance, higher similarity

        else:
            raise ValueError(f"不支持的相似度类型 {self.similarity_type}，可选：cosine/dot/euclidean")

        final_mat = torch.zeros_like(cross_sim_mat)  # [B,2P,2P]

        # Split into 4 P×P sub-matrices, keep only main diagonals of top-right/bottom-left sub-matrices
        P = self.P
        # Extract top-right sub-matrix (0:P, P:2P), keep only its main diagonal
        top_right = cross_sim_mat[:, 0:P, P:2 * P]  # [B,P,P]
        bottom_left = cross_sim_mat[:, P:2 * P, 0:P]  # [B,P,P]

        # Process sub-matrices through convolutional layers, keeping size unchanged
        # Adjust dimensions to [B,1,P,P] to fit Conv2d input
        top_right = top_right.unsqueeze(1)  # [B,1,P,P]
        bottom_left = bottom_left.unsqueeze(1)  # [B,1,P,P]

        # Process through respective convolutional layers
        top_right = self.conv_top_right(top_right)  # [B,1,P,P]
        bottom_left = self.conv_bottom_left(bottom_left)  # [B,1,P,P]

        # Restore dimensions to [B,P,P]
        top_right = top_right.squeeze(1)  # [B,P,P]
        bottom_left = bottom_left.squeeze(1)  # [B,P,P]

        top_right_diag = top_right * self.diag_mask_P  # Keep only diagonal
        bottom_left_diag = bottom_left * self.diag_mask_P  # Keep only diagonal

        # Fill processed sub-matrices back into final matrix
        final_mat[:, 0:P, P:2 * P] = top_right_diag  # Top-right sub-matrix (only diagonal has values)
        final_mat[:, P:2 * P, 0:P] = bottom_left_diag  # Bottom-left sub-matrix (only diagonal has values)

        return final_mat

    def _perNodeRelationship(self, x: torch.Tensor, x_healthy: torch.Tensor = None, y: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        """
        Compute similarity matrices between samples within batch for each N dimension
        Args:
            x: Input tensor with shape [B, N, 128]
               - B: batch size
               - N: number of nodes/vectors
               - 128: feature dimension
            x_healthy: Optional healthy control samples, shape [1, N, 128], concatenated to x if provided
            y: Label tensor with shape [B], used to generate negative sample mask (assuming non-zero indicates negative/pathological samples)
        Returns:
            node_batch_sim: Batch similarity matrix for each N, shape [N, B', B'], where B' is the concatenated batch size
            neg_neg_mask: Negative-negative sample mask, shape [B', B'], 1 indicates both are negative samples, 0 otherwise
            loss_healthy: Healthy consistency loss scalar value, returned if y is provided, otherwise 0
        """
        # If x_healthy is provided, concatenate it to x
        if x_healthy is not None:
            x = torch.cat([x, x_healthy], dim=0)  # [B+1, N, 128]
            # If labels exist, also extend labels (mark healthy samples as 0)
            if y is not None:
                healthy_label = torch.zeros(1, device=y.device, dtype=y.dtype)
                y = torch.cat([y, healthy_label], dim=0)  # [B+1]

        B, N, C = x.shape  # B: batch (may have increased), N: number of nodes, C: feature dimension (128)
        device = x.device
        dtype = x.dtype

        # Initialize output matrix [N, B, B]
        node_batch_sim = torch.zeros(N, B, B, device=device, dtype=dtype)
        # Generate negative-negative sample mask
        neg_neg_mask = None
        n_neg = 0
        if y is not None:
            # Assume non-zero indicates negative samples (pathological samples)
            neg_mask = (y == 0).float()  # [B], 0表示负样本
            n_neg = torch.sum(neg_mask)
            # Outer product to get B×B mask, 1 indicates both are negative samples
            neg_neg_mask = torch.outer(neg_mask, neg_mask)  # [B, B]

        loss_healthy = 0.0

        # Iterate through each N dimension (each node)
        for n in range(N):
            # Extract features of all batches for this node [B, 128]
            node_feat = x[:, n, :]  # [B, 128]

            # Compute pairwise sample similarity within batch for this node
            if self.similarity_type == 'cosine':
                # Cosine similarity: normalize then compute B×B similarity matrix
                feat_norm = F.normalize(node_feat, p=2, dim=-1)  # [B, 128]
                sim_mat = torch.mm(feat_norm, feat_norm.T)  # [B, B]

            elif self.similarity_type == 'dot':
                # Dot product similarity: directly compute inner product
                sim_mat = torch.mm(node_feat, node_feat.T)  # [B, B]

            elif self.similarity_type == 'euclidean':
                # Euclidean distance: broadcast computation of B×B distance matrix, normalize to 0-1
                feat_expand1 = node_feat.unsqueeze(1)  # [B, 1, 128]
                feat_expand2 = node_feat.unsqueeze(0)  # [1, B, 128]
                euclidean_dist = torch.norm(feat_expand1 - feat_expand2, p=2, dim=-1)  # [B, B]
                # Normalize to 0-1 (smaller distance, similarity closer to 1)
                max_dist = euclidean_dist.max() + 1e-8  # Add small value to avoid division by zero
                sim_mat = 1 - (euclidean_dist / max_dist)

            else:
                raise ValueError(f"不支持的相似度类型 {self.similarity_type}，可选：cosine/dot/euclidean")

            # Store batch similarity matrix of this node into output
            node_batch_sim[n] = sim_mat

            # If neg_neg_mask is provided, compute loss
            if neg_neg_mask is not None:
                # Divide similarity by temperature and take exponent
                exp_sim = torch.exp(sim_mat / self.temperature)  # [B, B]

                # Denominator: sum of all elements
                denominator = torch.sum((exp_sim / 2)) - B / 2

                # Numerator: sum of all elements after multiplying by mask
                numerator = (torch.sum((exp_sim * neg_neg_mask)) - n_neg) / 2

                # Compute negative log value, avoid division by zero and log(0)
                if denominator > 0 and numerator > 0:
                    loss_healthy -= torch.log(numerator / (denominator + 1e-8) + 1e-8)

        # Average loss across all nodes
        if N > 0:
            loss_healthy = loss_healthy / N

        return node_batch_sim, loss_healthy

    def PerNodeRelationship(self, x1: torch.Tensor, x2: torch.Tensor, x1_healthy: torch.Tensor = None,
                            x2_healthy: torch.Tensor = None, y: torch.Tensor = None):
        """
        Compute node-level inter-sample relationships
        Args:
            x1: First input tensor, shape [B, N, 128]
            x2: Second input tensor, shape [B, N, 128]
            x1_healthy: Optional healthy control sample 1, shape [1, N, 128]
            x2_healthy: Optional healthy control sample 2, shape [1, N, 128]
            y: Label tensor with shape [B], used to generate negative sample mask
        Returns:
            node_batch_sim: Concatenated node similarity matrix, shape [2*N, B', B']
            neg_neg_mask: Negative-negative sample mask, shape [B', B'], returned if y is provided, otherwise None
            loss_healthy: Healthy consistency loss scalar value
        """
        node_batch_sim1, loss1 = self._perNodeRelationship(x1, x1_healthy, y)
        node_batch_sim2, loss2 = self._perNodeRelationship(x2, x2_healthy, y)
        node_batch_sim = torch.cat((node_batch_sim1, node_batch_sim2), dim=0)

        # Average the two losses
        loss_healthy = (loss1 + loss2) / 2.0

        return node_batch_sim, loss_healthy


