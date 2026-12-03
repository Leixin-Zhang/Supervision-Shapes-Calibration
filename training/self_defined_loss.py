import torch
import torch.nn as nn
import torch.nn.functional as F



class CELoss(nn.Module):
    def __init__(self, reduction="mean", temperature=1.0):
        super().__init__()
        self.reduction = reduction
        self.temperature = temperature

    def forward(self, logits, target):

        loss = F.cross_entropy(
            logits / self.temperature,
            target,
            reduction=self.reduction
        )

        return loss


class BinaryCELoss(nn.Module):
    """
    Binary cross-entropy for soft binary targets.

    logits: (N,), (N, 1), or any shape that flattens to N
    target_prob: positive-class probabilities in [0, 1]
    """

    def __init__(self, reduction="mean", temperature=1.0):
        super().__init__()
        self.reduction = reduction
        self.temperature = temperature

    def forward(self, logits, target_prob):
        logits = (logits / self.temperature).reshape(-1)
        target_prob = target_prob.float().reshape(-1)

        return F.binary_cross_entropy_with_logits(
            logits,
            target_prob,
            reduction=self.reduction
        )
    
class KLDivergenceLoss(nn.Module):
    """
    KL divergence loss for soft target distributions.
    """

    def __init__(self, reduction="batchmean",temperature=1.0):
        super().__init__()
        self.kl = nn.KLDivLoss(reduction=reduction)
        self.temperature = temperature
    def forward(self, logits, target_dist):
        """
        logits:      (N, K) raw model outputs
        target_dist: (N, K), rows sum to 1
        """
        log_probs = F.log_softmax(logits/self.temperature, dim=1)
        loss = self.kl(log_probs, target_dist)
        return loss



class OrdinalCumulativeCE(nn.Module):
    def __init__(self, reduction="mean", eps=1e-7,temperature=1.0):
        super().__init__()
        self.reduction = reduction
        self.eps = eps
        self.temperature = temperature
    def forward(self, logits, target_dist):
        probs = F.softmax(logits/self.temperature, dim=1)

        pred_cum = 1.0 - torch.cumsum(probs, dim=1)[:, :-1]
        target_cum = 1.0 - torch.cumsum(target_dist, dim=1)[:, :-1]
        target_cum = torch.clamp(target_cum, 0.0, 1.0)

        pred_cum = torch.clamp(pred_cum, self.eps, 1.0 - self.eps)

        loss = F.binary_cross_entropy(
            pred_cum,
            target_cum,
            reduction=self.reduction
        )
        return loss

class OrdinalCumulativeKL(nn.Module):
    """
    KL divergence on cumulative probabilities
    for ordinal / Likert labels.

    Uses K-1 thresholds:
        P(y > k), k=0,...,K-2
    """

    def __init__(self,
                 reduction="batchmean",
                 temperature=1.0,
                 eps=1e-7):
        super().__init__()

        self.kl = nn.KLDivLoss(reduction=reduction)
        self.temperature = temperature
        self.eps = eps

    def forward(self, logits, target_dist):
        """
        logits:      (N, K)
        target_dist: (N, K), rows sum to 1
        """

        pred_probs = F.softmax(
            logits / self.temperature,
            dim=1
        )
        # -----------------------------------
        # cumulative probabilities
        # P(y > k)
        # shape: (N, K-1)
        # -----------------------------------
        pred_cum = 1.0 - torch.cumsum(pred_probs, dim=1)[:, :-1]
        target_cum = 1.0 - torch.cumsum(target_dist, dim=1)[:, :-1]
        pred_cum = torch.clamp(pred_cum, self.eps, 1.0 - self.eps)

        pred_pair = torch.stack([1.0 - pred_cum,pred_cum],dim=-1)
        target_pair = torch.stack([1.0 - target_cum,target_cum],dim=-1)

        # log probs for KL
        log_pred_pair = torch.log(pred_pair)

        # ---------------------------------
        # KL over all thresholds
        # ---------------------------------
        loss = self.kl(
            log_pred_pair,
            target_pair
        )

        return loss

class EMDLoss(nn.Module):
    """
    Earth Mover's Distance (1D ordinal) loss for k classes.
    Target must be a probability distribution.

    Cramer distance
    """
    def __init__(self, squared=False,temperature=1.0):
        """
        squared=False : |CDF_p - CDF_q|
        squared=True  : (CDF_p - CDF_q)^2
        """
        super().__init__()
        self.squared = squared
        self.temperature = temperature
    def forward(self, logits, target_dist):
        """
        logits:      (N, k)
        target_dist: (N, k), rows sum to 1
        """
        # predicted distribution
        probs = F.softmax(logits/self.temperature, dim=1)

        # CDFs
        cdf_pred = torch.cumsum(probs, dim=1)
        cdf_true = torch.cumsum(target_dist, dim=1)

        diff = cdf_pred - cdf_true

        if self.squared:
            loss = torch.sum(diff ** 2, dim=1)
        else:
            loss = torch.sum(torch.abs(diff), dim=1)

        return loss.mean()
   



# class ContrastiveCumulativeLoss(nn.Module):

#     def __init__(self, temperature=1, lambda_contrast=1):
#         super().__init__()
#         self.temperature = temperature
#         self.lambda_contrast = lambda_contrast
#         self.kl = nn.KLDivLoss(reduction='batchmean')

#         self.eps =1e-7
#     # -------------------------------------------------
#     # main loss
#     # -------------------------------------------------
#     def forward(self, logits, target_p, head_rep):

#         B, K = logits.shape

#         # =================================================
#         # 1. CUMULATIVE ORDINAL LOSS (MAIN)
#         # =================================================

#         pred_probs = F.softmax(
#             logits,
#             dim=1
#         )
#         # -----------------------------------
#         # cumulative probabilities
#         # P(y > k)
#         # shape: (N, K-1)
#         # -----------------------------------
#         pred_cum = 1.0 - torch.cumsum(pred_probs, dim=1)[:, :-1]
#         target_cum = 1.0 - torch.cumsum(target_p, dim=1)[:, :-1]
#         pred_cum = torch.clamp(pred_cum, self.eps, 1.0 - self.eps)

#         pred_pair = torch.stack([1.0 - pred_cum,pred_cum],dim=-1)
#         target_pair = torch.stack([1.0 - target_cum,target_cum],dim=-1)

#         # log probs for KL
#         log_pred_pair = torch.log(pred_pair)

#         # ---------------------------------
#         # KL over all thresholds
#         # ---------------------------------
#         loss = self.kl(
#             log_pred_pair,
#             target_pair
#         )

#         # =================================================
#         # 2. CONTRASTIVE STRUCTURE LOSS
#         # =================================================
#         h = F.normalize(head_rep, dim=-1)

#         sim = torch.matmul(h, h.transpose(1, 2)) / self.temperature  # (B,K,K)

#         log_sim = F.log_softmax(sim, dim=-1)

#         pos_weight = target_p / (target_p.sum(dim=-1, keepdim=True) + 1e-8)

#         loss_contrast = -(pos_weight.unsqueeze(1) * log_sim).sum(dim=-1).mean()

#         # =================================================
#         # 3. TOTAL
#         # =================================================
#         loss = loss + self.lambda_contrast * loss_contrast

#         return loss
# # class ContrastiveHeadLoss(nn.Module):

#     def __init__(self, temperature=1, lambda_contrast=0.1):
#         super().__init__()
#         self.temperature = temperature
#         self.lambda_contrast = lambda_contrast

#     def forward(self, logits, target_p, head_rep):

#         """
#         logits:     (B, K)  from model final output
#         target_p:   (B, K)  soft label distribution
#         head_rep:   (B, K, D)
#         """

#         # =====================================================
#         # 1. MAIN LOSS: KL on logits (MOST IMPORTANT)
#         # =====================================================
#         log_probs = F.log_softmax(logits, dim=-1)

#         loss_kl = F.kl_div(
#             log_probs,
#             target_p,
#             reduction="batchmean"
#         )

#         # =====================================================
#         # 2. CONTRASTIVE STRUCTURE LOSS (within sample)
#         # =====================================================
#         h = F.normalize(head_rep, dim=-1)

#         sim = torch.matmul(h, h.transpose(1, 2))  # (B,K,K)
#         sim = sim / self.temperature

#         log_sim = F.log_softmax(sim, dim=-1)

#         # soft supervision from target distribution
#         pos_weight = target_p / (target_p.sum(dim=-1, keepdim=True) + 1e-8)

#         loss_contrast = -(pos_weight.unsqueeze(1) * log_sim).sum(dim=-1).mean()

#         # =====================================================
#         # 3. FINAL
#         # =====================================================
#         loss = loss_kl + self.lambda_contrast * loss_contrast

#         return loss
# # class ContrastiveHeadLoss(nn.Module):
#     def __init__(self, alpha=0.1, beta=0.05, temperature=1.0):
#         super().__init__()
#         self.alpha = alpha
#         self.beta = beta
#         self.temperature = temperature

#     def forward(self, logits, target_p, head_rep):

#         # =====================================================
#         # 1. KL loss (distribution learning)
#         # =====================================================
#         log_probs = F.log_softmax(logits / self.temperature, dim=-1)

#         loss_kl = F.kl_div(
#             log_probs,
#             target_p,
#             reduction="batchmean"
#         )

#         # =====================================================
#         # 2. head representation loss (FIXED)
#         # =====================================================
#         loss_head = self.head_loss(head_rep)

#         return loss_kl + self.alpha * loss_head

#     def head_loss(self, head_rep):

#         """
#         head_rep: (B, K, D)
#         K = Likert classes
#         """

#         B, K, D = head_rep.shape

#         # -------------------------------------------------
#         # 1. normalize
#         # -------------------------------------------------
#         head_rep = F.normalize(head_rep, dim=-1)

#         # -------------------------------------------------
#         # 2. sample-wise similarity (NO broadcast bug)
#         # -------------------------------------------------
#         sim = torch.matmul(head_rep, head_rep.transpose(1, 2))  # (B,K,K)

#         # -------------------------------------------------
#         # 3. FIXED ordinal prior (NOT batch dependent)
#         # -------------------------------------------------
#         rank = torch.arange(K, device=head_rep.device).float()

#         rank_diff = rank.unsqueeze(1) - rank.unsqueeze(0)

#         sim_target = torch.exp(-rank_diff.abs() / 1.0)  # (K,K)

#         # normalize per row (important for stability)
#         sim_target = sim_target / sim_target.sum(dim=-1, keepdim=True)

#         # -------------------------------------------------
#         # 4. FIX: expand correctly to batch (NO warning)
#         # -------------------------------------------------
#         sim_target = sim_target.unsqueeze(0).expand(B, -1, -1)

#         # -------------------------------------------------
#         # 5. loss
#         # -------------------------------------------------
#         loss = F.mse_loss(sim, sim_target)

#         # -------------------------------------------------
#         # 6. smoothness (VERY important, stabilizes training)
#         # -------------------------------------------------
#         smoothness = torch.mean(
#             (head_rep[:, 1:] - head_rep[:, :-1]).pow(2)
#         )

#         loss = loss + self.beta * smoothness

#         return loss
# class ContrastiveHeadLoss(nn.Module):

#     def __init__(self, alpha=0.1, temperature=0.1):
#         super().__init__()
#         self.alpha = alpha
#         self.temperature = temperature

#     def forward(self, logits, target_p, head_rep):

#         # =====================================================
#         # 1. Distribution loss (correct)
#         # =====================================================
#         log_probs = F.log_softmax(logits, dim=-1)

#         loss_kl = F.kl_div(
#             log_probs,
#             target_p,
#             reduction="batchmean"
#         )

#         # =====================================================
#         # 2. Contrastive head loss (FIXED)
#         # =====================================================
#         loss_head = self.head_loss(head_rep, target_p)

#         # =====================================================
#         # combine
#         # =====================================================
#         return loss_kl + self.alpha * loss_head

#     def head_loss(self, head_rep, target_p):

#         """
#         head_rep: (B, K, D)
#         target_p: (B, K) distribution over Likert bins
#         """

#         # normalize
#         head_rep = F.normalize(head_rep, dim=-1)

#         # -------------------------------------------------
#         # step 1: compute pairwise similarity
#         # -------------------------------------------------
#         sim = torch.matmul(head_rep, head_rep.transpose(1, 2))  # (B,K,K)

#         # -------------------------------------------------
#         # step 2: convert target distribution into ORDER matrix
#         # instead of absolute difference
#         # -------------------------------------------------

#         # expected rank distance (soft rank embedding)
#         rank = torch.arange(target_p.size(-1), device=target_p.device).float()

#         # expected position of each sample
#         expected_rank = (target_p * rank).sum(dim=-1, keepdim=True)  # (B,1)

#         rank_diff = expected_rank.unsqueeze(2) - expected_rank.unsqueeze(1)

#         sim_target = torch.exp(-rank_diff.abs())

#         # -------------------------------------------------
#         # step 3: normalize both sides
#         # -------------------------------------------------
#         sim = sim / self.temperature

#         loss = F.mse_loss(sim, sim_target)

#         return loss

# class Contrastive_Head_Loss(nn.Module):
#     def __init__(self,alpha=0.1):

#         super().__init__()
#         self.alpha = alpha
#         self.kl = nn.KLDivLoss(reduction='batchmean')

#     def forward(self, logits, target_p, head_rep):

#         # =====================================
#         # KL loss
#         # =====================================
#         log_probs = F.log_softmax(logits, dim=1)

#         loss_kl = self.kl(log_probs, target_p)

#         # =====================================
#         # Head representation loss
#         # =====================================
#         loss_head = self.head_loss(head_rep, target_p)

#         # =====================================
#         # Combined
#         # =====================================
#         total_loss = loss_kl + self.alpha * loss_head

#         return total_loss
    

#     def head_loss(self, head_rep, target_p):

#         # ---------------------------------
#         # head_rep:
#         # list[(B,D)] -> (B,K,D)
#         # ---------------------------------
#         # print(type(head_rep))
#         # print(head_rep.shape)
#         # head_rep = torch.stack(head_rep, dim=1)

#         # normalize embeddings
#         head_rep = F.normalize(head_rep, dim=-1)

#         # ---------------------------------
#         # pairwise cosine similarity
#         # (B,K,K)
#         # ---------------------------------
#         sim_head = torch.matmul(
#             head_rep,
#             head_rep.transpose(1, 2)
#         )

#         # ---------------------------------
#         # target similarity
#         # (B,K,K)
#         # ---------------------------------
#         sim_target = 1.0 - torch.abs(
#             target_p.unsqueeze(2)
#             - target_p.unsqueeze(1)
#         )

#         # ---------------------------------
#         # loss
#         # ---------------------------------
#         loss_head = F.mse_loss(
#             sim_head,
#             sim_target
#         )

#         return loss_head


# class MeanVarLoss(nn.Module):
#     """
#     EMD (CDF-based) + Mean + Variance loss for ordinal distributions.
#     Supports dynamic weight w_var in forward.
#     """

#     def __init__(
#         self,
#         squared=False,
#         temperature=1.0,
#         w_mean: float = 1.0,
#         w_var: float = 1.0
#     ):
#         super().__init__()
#         self.squared = squared
#         self.temperature = temperature
#         self.w_mean = w_mean        # mean loss 权重
#         self.default_w_var = w_var  # var loss 默认权重
#         self.mse = nn.MSELoss()

#     def forward(self, logits, target_dist, var_target=None, w_var=None):
#         """
#         logits:      (N, K)
#         target_dist: (N, K), rows sum to 1
#         var_target:  (N,) or (N,1)
#         w_var:       dynamic weight for variance loss
#         """

#         # 使用默认权重
#         if w_var is None:
#             w_var = self.default_w_var

#         # ---- predicted distribution ----
#         probs = F.softmax(logits / self.temperature, dim=1)
#         N, K = probs.shape
#         likert = torch.arange(K, device=probs.device).float()

#         # ---- Mean ----
#         pred_mean = (probs * likert).sum(dim=1)
#         target_mean = (target_dist * likert).sum(dim=1)
#         loss_mean = self.mse(pred_mean, target_mean)

#         total_loss =  self.w_mean * loss_mean

#         # ---- Variance ----
       
#         pred_var = (probs * (likert - pred_mean.unsqueeze(1))**2).sum(dim=1)

#         if var_target.dim() > 1:
#             var_target = var_target.squeeze(-1)

#         max_var = ((K - 1) ** 2) / 4.0
#         pred_var = pred_var / max_var
#         var_target = var_target / max_var

#         loss_var = self.mse(pred_var, var_target)

#         total_loss = total_loss + w_var * loss_var

#         return total_loss


# class EMDMeanVarLoss(nn.Module):
#     """
#     EMD (CDF-based) + Mean + Variance loss for ordinal distributions.
#     Supports dynamic weight w_var in forward.
#     """

#     def __init__(
#         self,
#         squared=False,
#         temperature=1.0,
#         w_mean: float = 3.0,
#         w_var: float = 0.0
#     ):
#         super().__init__()
#         self.squared = squared
#         self.temperature = temperature
#         self.w_mean = w_mean        # mean loss 权重
#         self.default_w_var = w_var  # var loss 默认权重
#         self.mse = nn.MSELoss()

#     def forward(self, logits, target_dist, var_target=None, w_var=None):
#         """
#         logits:      (N, K)
#         target_dist: (N, K), rows sum to 1
#         var_target:  (N,) or (N,1)
#         w_var:       dynamic weight for variance loss
#         """

#         if w_var is None:
#             w_var = self.default_w_var

#         # ---- predicted distribution ----
#         probs = F.softmax(logits / self.temperature, dim=1)
#         N, K = probs.shape
#         likert = torch.arange(K, device=probs.device).float()

#         # ---- EMD (CDF loss) ----
#         cdf_pred = torch.cumsum(probs, dim=1)
#         cdf_true = torch.cumsum(target_dist, dim=1)
#         diff = cdf_pred - cdf_true
#         if self.squared:
#             loss_emd = torch.sum(diff ** 2, dim=1).mean()
#         else:
#             loss_emd = torch.sum(torch.abs(diff), dim=1).mean()

#         # ---- Mean ----
#         pred_mean = (probs * likert).sum(dim=1)
#         target_mean = (target_dist * likert).sum(dim=1)
#         loss_mean = self.mse(pred_mean, target_mean)

#         total_loss = loss_emd + self.w_mean * loss_mean

#         # ---- Variance ----
#         if var_target is not None:
#             pred_var = (probs * (likert - pred_mean.unsqueeze(1))**2).sum(dim=1)

#             if var_target.dim() > 1:
#                 var_target = var_target.squeeze(-1)

#             max_var = ((K - 1) ** 2) / 4.0
#             pred_var = pred_var / max_var
#             var_target = var_target / max_var

#             loss_var = self.mse(pred_var, var_target)

#             total_loss = total_loss + w_var * loss_var

#         return total_loss

# class HuberEMDLoss(nn.Module):
#     """
#     Huber-style EMD loss for ordinal distributions.
#     Small CDF errors -> squared (Cramér)
#     Large CDF errors -> absolute (EMD)
#     """
#     def __init__(self, delta=0.1,temperature=1.0):
#         """
#         delta: boundary between squared and absolute
#         """
#         super().__init__()
#         self.delta = delta
#         self.temperature = temperature
#     def forward(self, logits, target_dist):
#         """
#         logits:      (N, K)
#         target_dist: (N, K), rows sum to 1
#         """
#         # Predicted distribution
#         probs = F.softmax(logits/self.temperature, dim=1)

#         # CDFs
#         cdf_pred = torch.cumsum(probs, dim=1)
#         cdf_true = torch.cumsum(target_dist, dim=1)

#         diff = cdf_pred - cdf_true
#         abs_diff = torch.abs(diff)

#         # Huber on CDF differences
#         loss_per_bin = torch.where(
#             abs_diff < self.delta,
#             0.5 * (diff ** 2) / self.delta,
#             abs_diff - 0.5 * self.delta
#         )
#         # Sum over bins, mean over batch
#         loss = torch.sum(loss_per_bin, dim=1).mean()

#         return loss


# # class KLVarLoss(nn.Module):
#     """
#     KL divergence for soft target distributions + variance MSE.
#     Supports dynamic weight w_var in forward.
#     """
#     def __init__(self, reduction="batchmean", temperature=1.0, w_var=0.0):
#         super().__init__()
#         self.kl = nn.KLDivLoss(reduction=reduction)
#         self.mse = nn.MSELoss()
#         self.temperature = temperature
#         self.default_w_var = w_var  # 默认权重

#     def forward(self, logits, target_dist, var_target=None, w_var=None):
#         # 使用默认权重（如果forward没有传入）
#         if w_var is None:
#             w_var = self.default_w_var

#         # ---- KL loss ----
#         log_probs = F.log_softmax(logits / self.temperature, dim=1)
#         loss_kl = self.kl(log_probs, target_dist)

#         total_loss = loss_kl

#         # ---- 如果有 Var 任务 ----
#         if var_target is not None:
#             pred_probs = log_probs.exp()
#             N, K = pred_probs.shape
#             likert_values = torch.arange(K, device=pred_probs.device).float()

#             # mean & variance
#             mean = (pred_probs * likert_values).sum(dim=1)
#             pred_var = (pred_probs * (likert_values - mean.unsqueeze(1))**2).sum(dim=1)

#             if var_target.dim() > 1:
#                 var_target = var_target.squeeze(-1)

#             # normalize variance
#             max_var = ((K - 1) ** 2) / 4.0
#             pred_var = pred_var / max_var
#             var_target = var_target / max_var

#             loss_var = self.mse(pred_var, var_target)

#             total_loss = loss_kl + w_var * loss_var

#         return total_loss

# class KLVarLoss(nn.Module):
#     """
#     KL divergence loss for soft target distributions + variance MSE
#     """
#     def __init__(self, reduction="batchmean", temperature=1.0, w_var=1.0):
#         super().__init__()
#         self.kl = nn.KLDivLoss(reduction=reduction)
#         self.mse = nn.MSELoss()
#         self.temperature = temperature
#         self.w_var = w_var

#     def forward(self, logits, target_dist, var_target):
#         # ---- KL loss ----
#         log_probs = F.log_softmax(logits / self.temperature, dim=1)
#         loss_kl = self.kl(log_probs, target_dist)

#         # ---- predicted distribution ----
#         pred_probs = log_probs.exp()
#         N, K = pred_probs.shape
#         likert_values = torch.arange(K, device=pred_probs.device).float()

#         # ---- mean & variance ----
#         mean = (pred_probs * likert_values).sum(dim=1)
#         pred_var = (pred_probs * (likert_values - mean.unsqueeze(1))**2).sum(dim=1)

#         if var_target.dim() > 1:
#             var_target = var_target.squeeze(-1)

#         # ---- normalize variance ----
#         max_var = ((K - 1) ** 2) / 4.0
#         pred_var = pred_var / max_var
#         var_target = var_target / max_var

#         loss_var = self.mse(pred_var, var_target)

#         # ---- total loss ----
#         total_loss = loss_kl + self.w_var * loss_var

#         return total_loss



