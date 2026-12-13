import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import torch.nn.utils.spectral_norm as sn

from model.basenet import network_dict
from utils import globalvar as gl
from torchmin import minimize

class Embedding(nn.Module):

    def __init__(self, in_dim=1024, z_dim=256):
        super(Embedding, self).__init__()
        self.z_dim = z_dim
        self.bn = nn.BatchNorm1d(in_dim)
        self.linear = nn.Linear(in_dim, self.z_dim)

        self.z_norm_history = []
        self.max_history_len = 100

    def forward(self, hyper_net, z):

        z = self.bn(z)
        z = F.relu(self.linear(z))
        z = torch.mean(z, dim=0)

        z_norm = torch.norm(z)
        max_z_norm = 10.0

        if z_norm > max_z_norm:
            z = z * (max_z_norm / (z_norm + 1e-8))

        self.z_norm_history.append(z_norm.item())
        if len(self.z_norm_history) > self.max_history_len:
            self.z_norm_history.pop(0)

        w, b = hyper_net(z.view(-1, self.z_dim))
        return [w, b]

class HyperNetwork(nn.Module):

    def __init__(self, out_size, in_size, z_dim=256):
        super(HyperNetwork, self).__init__()
        self.z_dim = z_dim
        self.out_size = out_size
        self.in_size = in_size

        self.w1 = Parameter(torch.Tensor(self.z_dim, self.out_size * self.in_size))
        self.b1 = Parameter(torch.Tensor(self.out_size * self.in_size))
        self.w2 = Parameter(torch.Tensor(self.z_dim, self.out_size))
        self.b2 = Parameter(torch.Tensor(self.out_size))

        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)
        nn.init.constant_(self.b1, 0)
        nn.init.constant_(self.b2, 0)

    def forward(self, z):

        h_final = torch.matmul(z, self.w1) + self.b1

        w = h_final.view(self.in_size, self.out_size)
        w = torch.tanh(w / 10.0) * 10.0

        b_output = torch.matmul(z, self.w2) + self.b2
        b = torch.tanh(b_output / 5.0) * 5.0

        return [w, b]

def logits_to_dirichlet(logits):
    logits = torch.clamp(logits, min=-10, max=10)
    evidence = torch.exp(logits)
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    probs = alpha / S
    uncertainty = alpha.size(1) / S
    return alpha, S, probs, uncertainty

class EDL_Loss(nn.Module):

    def __init__(self, num_classes):
        super(EDL_Loss, self).__init__()
        self.num_classes = num_classes

    def forward(self, logits, labels=None):
        eps = 1e-10
        alpha, total_alpha, _, _ = logits_to_dirichlet(logits)

        if labels is None:
            labels = torch.max(alpha, dim=1)[1]

        one_hot_y = torch.eye(logits.shape[1]).cuda()
        one_hot_y = one_hot_y[labels]
        one_hot_y.requires_grad = False

        loss_nll = torch.sum(one_hot_y * (torch.log(total_alpha + eps) - torch.log(alpha + eps))) / logits.shape[0]

        uniform_beta = torch.ones((1, logits.shape[1])).cuda()
        uniform_beta.requires_grad = False
        total_uniform_beta = torch.sum(uniform_beta, dim=1)
        new_alpha = one_hot_y + (1.0 - one_hot_y) * alpha
        new_total_alpha = torch.sum(new_alpha, dim=1)

        loss_KL = torch.sum(
            torch.lgamma(new_total_alpha + eps) - torch.lgamma(total_uniform_beta + eps) -
            torch.sum(torch.lgamma(new_alpha + eps), dim=1) +
            torch.sum((new_alpha - 1) * (torch.digamma(new_alpha + eps) -
                                         torch.digamma(new_total_alpha.unsqueeze(1) + eps)), dim=1)
        ) / logits.shape[0]

        return loss_nll, loss_KL

class MODEL_Enhanced(nn.Module):

    def __init__(self, basenet, n_class, bottleneck_dim, z_dim=256, use_edl=True, use_mi=True):
        super(MODEL_Enhanced, self).__init__()
        self.basenet = network_dict[basenet]()
        self.basenet_type = basenet
        self._in_features = self.basenet.len_feature()
        self.n_class = n_class
        self.z_dim = z_dim
        self.use_edl = use_edl
        self.use_mi = use_mi

        if self.basenet_type.lower() not in ['resnet18']:
            self.bottleneck = nn.Sequential(
                nn.Linear(self._in_features, bottleneck_dim),
                nn.BatchNorm1d(bottleneck_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5)
            )
            self.bottleneck[0].weight.data.normal_(0, 0.005)
            self.bottleneck[0].bias.data.fill_(0.1)

            self.hyper = HyperNetwork(
                out_size=n_class,
                in_size=bottleneck_dim,
                z_dim=z_dim
            )
            self.embed = Embedding(in_dim=bottleneck_dim, z_dim=z_dim)

            self.fc_static = nn.Sequential(
                sn(nn.Linear(bottleneck_dim, bottleneck_dim)),
                nn.LeakyReLU(),
                nn.Dropout(0.5),
                sn(nn.Linear(bottleneck_dim, n_class))
            )
            self.fc_static[0].weight.data.normal_(0, 0.01)
            self.fc_static[0].bias.data.fill_(0.0)
            self.fc_static[-1].weight.data.normal_(0, 0.01)
            self.fc_static[-1].bias.data.fill_(0.0)

        else:
            print(f'Using shallower net: {basenet}')
            self.fc_static = nn.Linear(self._in_features, n_class)
            self.hyper = HyperNetwork(out_size=n_class, in_size=self._in_features, z_dim=z_dim)
            self.embed = Embedding(in_dim=self._in_features, z_dim=z_dim)

        if self.use_edl:
            self.edl_criterion = EDL_Loss(n_class)

    def forward(self, source, target, label_src, domain_label):
        DEVICE = gl.get_value('DEVICE')

        source_features = self.basenet(source)
        target_features = self.basenet(target) if target is not None else None

        if self.basenet_type.lower() not in ['resnet18']:
            source_features = self.bottleneck(source_features)
            if target_features is not None:
                target_features = self.bottleneck(target_features)

            source_norm = torch.norm(source_features, dim=1, keepdim=True)
            max_feature_norm = 30.0
            source_scale = torch.clamp(
                max_feature_norm / (source_norm + 1e-8),
                max=1.0
            )
            source_features = source_features * source_scale

            if target_features is not None:
                target_norm = torch.norm(target_features, dim=1, keepdim=True)
                target_scale = torch.clamp(
                    max_feature_norm / (target_norm + 1e-8),
                    max=1.0
                )
                target_features = target_features * target_scale

        w, b = self.embed(self.hyper, source_features)
        source_logits_dynamic = torch.matmul(source_features, w) + b
        source_logits_dynamic = torch.clamp(source_logits_dynamic, min=-20, max=20)

        source_logits_static = self.fc_static(source_features)
        source_logits_static = torch.clamp(source_logits_static, min=-20, max=20)

        source_logits = source_logits_dynamic

        if target_features is not None:
            with torch.no_grad():
                w_tar, b_tar = self.embed(self.hyper, target_features)
                target_logits = torch.matmul(target_features, w_tar) + b_tar
                target_logits = torch.clamp(target_logits, min=-20, max=20)

                if self.use_edl:
                    _, _, target_softmax, _ = logits_to_dirichlet(target_logits)
                else:
                    target_softmax = F.softmax(target_logits, dim=1)
                target_prob, target_pseudolabel = torch.max(target_softmax, 1)

        if self.use_mi and target_features is not None:
            label = torch.cat((label_src, target_pseudolabel), dim=0)
            mi_loss = MI(source_features, target_features, label, domain_label)
        else:
            mi_loss = torch.tensor(0.0, device=DEVICE, requires_grad=True)

        return source_logits, mi_loss

    def get_bottleneck_features(self, inputs):
        features = self.basenet(inputs)
        if self.basenet_type.lower() not in ['resnet18']:
            return self.bottleneck(features)
        return features

    def get_fc_features(self, inputs, return_uncertainty=False):
        features = self.basenet(inputs)
        if self.basenet_type.lower() not in ['resnet18']:
            features = self.bottleneck(features)

        w, b = self.embed(self.hyper, features)
        logits = torch.matmul(features, w) + b
        logits = torch.clamp(logits, min=-10, max=10)

        if self.use_edl:
            _, _, probs, uncertainty = logits_to_dirichlet(logits)
            if return_uncertainty:
                return probs, uncertainty
            return probs

        if return_uncertainty:
            probs = F.softmax(logits, dim=1)
            uncertainty = logits.new_zeros((logits.size(0), 1))
            return probs, uncertainty

        return logits

def pairwise_distances(x, y, power=2, sum_dim=2):
    n = x.size(0)
    m = y.size(0)
    d = x.size(1)
    x = x.unsqueeze(1).expand(n, m, d)
    y = y.unsqueeze(0).expand(n, m, d)
    dist = torch.pow(x - y, power).sum(sum_dim)
    return dist

def MI(source_features, target_features, y, l, sigma=None, lamda=1e-2):

    DEVICE = gl.get_value('DEVICE')
    if sigma is None:
        pairwise_dist = torch.cdist(source_features, source_features, p=2) ** 2
        sigma = torch.median(pairwise_dist[pairwise_dist != 0])

    X = torch.cat((source_features, target_features), dim=0)
    X_norm = torch.sum(X ** 2, axis=-1).to(DEVICE)
    l = torch.squeeze(l, -1)
    Deltay = (y[:, None] == y) * 1.0
    Deltal = (l[:, None] == l) * 1.0
    K_W = torch.exp(-(X_norm[:, None] + X_norm[None, :] - 2 * torch.mm(X, X.T)) / sigma) * Deltay

    def Obj(theta):
        div = torch.mean(torch.matmul(K_W * Deltal, theta)) - torch.mean(
            torch.exp(torch.matmul(theta * K_W, Deltal) - 1))
        reg = lamda * torch.matmul(theta, theta)
        return -div + reg

    theta_0 = torch.zeros(X.shape[0], device=DEVICE)
    result = minimize(Obj, theta_0, method='l-bfgs')
    theta_hat = result.x
    div = torch.mean(torch.matmul(K_W * Deltal, theta_hat)) - torch.mean(
        torch.exp(torch.matmul(theta_hat * K_W, Deltal) - 1))
    return div
