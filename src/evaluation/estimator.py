import re

import numpy as np
import torch
from tqdm import tqdm

from src.evaluation.metrics import Metric, get_full_sort_score
from src.utils.utils import tensor_to_device


class Estimator:
    def __init__(self, config):
        self.popularity = None
        self.config = config
        self.metrics = config.metric
        self.k_list = config.k
        self.dev = config.device
        self.metric_res_dict = {}
        self.eval_loss = 0.0
        self.max_k = max(self.k_list)
        self.eval_mode = config.eval_mode
        self.mask_history = config.mask_history
        self.test_device = config.test_device
        self.neg_size = 0
        if self.eval_mode != 'full':
            self.neg_size = int(re.findall(r'\d+', self.eval_mode)[0])
            self.eval_mode = self.eval_mode[:3]
        self.group_eval = bool(getattr(config, 'group_by_freq', False))
        self.freq_bin_edges = [0, 10, 20, 30, 40, 50, 60, 70]
        self.freq_group_labels = ['[0,10)', '[10,20)', '[20,30)', '[30,40)', '[40,50)', '[50,60)', '[60,70)', '[70,+inf)']
        self.num_freq_groups = len(self.freq_group_labels)
        self.item_freq = None
        self.group_metric_res = None
        self.group_sample_count = None
        self._reset_metrics()

    def _reset_metrics(self):
        for metric in self.metrics:
            for k in self.k_list:
                self.metric_res_dict[f'{metric}@{k}'] = 0.0
        self.eval_loss = 0.0
        if self.group_eval:
            self.group_metric_res = [{f'{m}@{k}': 0.0 for m in self.metrics for k in self.k_list} for _ in range(self.num_freq_groups)]
            self.group_sample_count = [0 for _ in range(self.num_freq_groups)]

    def load_item_popularity(self, pop):
        self.popularity = torch.tensor(pop, dtype=torch.float, device=self.dev)

    def load_item_freq(self, freq_list):
        self.item_freq = torch.tensor(freq_list, dtype=torch.long, device=self.dev)

    @torch.no_grad()
    def evaluate(self, eval_loader, model):
        if self.test_device == 'cpu':
            return self.evaluate_on_cpu(eval_loader, model)
        return self.evaluate_on_gpu(eval_loader, model)

    @torch.no_grad()
    def test(self, eval_loader, model):
        if self.test_device == 'cpu':
            return self.test_on_cpu(eval_loader, model)
        return self.test_on_gpu(eval_loader, model)

    @torch.no_grad()
    def evaluate_on_gpu(self, eval_loader, model):
        model.eval()
        self._reset_metrics()
        eval_sample_size = len(eval_loader.dataset)
        eval_iter = tqdm(enumerate(eval_loader), total=len(eval_loader), desc='do evaluation...')
        for _, batch_dict in eval_iter:
            tensor_to_device(batch_dict, self.dev)
            logits = model(batch_dict)
            model_loss = model.get_loss(batch_dict, logits)
            logits = self.neg_sample_select(batch_dict, logits)
            self.calc_metrics(logits, batch_dict['target'])
            self.eval_loss += model_loss.item()
        for metric in self.metrics:
            for k in self.k_list:
                self.metric_res_dict[f'{metric}@{k}'] /= float(eval_sample_size)
        return self.metric_res_dict, self.eval_loss / float(len(eval_loader))

    @torch.no_grad()
    def evaluate_on_cpu(self, eval_loader, model):
        return self.test_on_cpu(eval_loader, model), 0.0

    @torch.no_grad()
    def test_on_gpu(self, test_loader, model):
        model.eval()
        self._reset_metrics()
        test_sample_size = len(test_loader.dataset)
        test_iter = tqdm(enumerate(test_loader), total=len(test_loader), desc='do test...')
        for _, batch_dict in test_iter:
            tensor_to_device(batch_dict, self.dev)
            logits = model(batch_dict)
            logits = self.neg_sample_select(batch_dict, logits)
            target = batch_dict['target']
            self.calc_metrics(logits, target)
            if self.group_eval:
                self._calc_metrics_grouped(logits, target)
        for metric in self.metrics:
            for k in self.k_list:
                self.metric_res_dict[f'{metric}@{k}'] /= float(test_sample_size)
        if self.group_eval:
            for g in range(self.num_freq_groups):
                count = self.group_sample_count[g]
                if count == 0:
                    continue
                for key in self.group_metric_res[g]:
                    self.group_metric_res[g][key] /= float(count)
            self.metric_res_dict['__grouped__'] = {'labels': list(self.freq_group_labels), 'sample_count': list(self.group_sample_count), 'per_group': self.group_metric_res}
        return self.metric_res_dict

    @torch.no_grad()
    def test_on_cpu(self, eval_loader, model):
        model.eval()
        self._reset_metrics()
        pred_list = None
        answer_list = None
        eval_iter = tqdm(enumerate(eval_loader), total=len(eval_loader), desc='do evaluation...')
        for i, batch_dict in eval_iter:
            tensor_to_device(batch_dict, self.dev)
            rating_pred = model(batch_dict).cpu().data.numpy().copy()
            if self.mask_history:
                item_history = batch_dict['item_seq'].cpu().numpy()
                rating_pred[item_history > 0] = 0
            ind = np.argpartition(rating_pred, -50)[:, -50:]
            arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
            arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
            batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]
            if i == 0:
                pred_list = batch_pred_list
                answer_list = batch_dict['target'].cpu().data.numpy()
            else:
                pred_list = np.append(pred_list, batch_pred_list, axis=0)
                answer_list = np.append(answer_list, batch_dict['target'].cpu().data.numpy(), axis=0)
        result = get_full_sort_score(answer_list, pred_list)
        for metric in self.metrics:
            for k in self.k_list:
                self.metric_res_dict[f'{metric}@{k}'] = result[f'{metric.lower()}@{k}']
        return self.metric_res_dict

    def calc_metrics(self, prediction, target):
        _, topk_index = torch.topk(prediction, self.max_k, -1)
        topk_score = torch.gather(prediction, index=topk_index, dim=-1)
        idx_sorted = torch.argsort(topk_score, dim=-1, descending=True)
        top_k_item_sorted = torch.gather(topk_index, index=idx_sorted, dim=-1)
        for metric in self.metrics:
            for k in self.k_list:
                self.metric_res_dict[f'{metric}@{k}'] += getattr(Metric, f'{metric.upper()}')(top_k_item_sorted, target, k)

    def _target_to_group_id(self, target):
        freqs = self.item_freq[target]
        edges = torch.tensor(self.freq_bin_edges[1:], device=freqs.device, dtype=freqs.dtype)
        gid = torch.bucketize(freqs, edges, right=False)
        return torch.clamp(gid, max=self.num_freq_groups - 1)

    def _calc_metrics_grouped(self, prediction, target):
        _, topk_index = torch.topk(prediction, self.max_k, -1)
        topk_score = torch.gather(prediction, index=topk_index, dim=-1)
        idx_sorted = torch.argsort(topk_score, dim=-1, descending=True)
        top_k_item_sorted = torch.gather(topk_index, index=idx_sorted, dim=-1)
        gid = self._target_to_group_id(target)
        for g in range(self.num_freq_groups):
            mask = (gid == g)
            n_g = int(mask.sum().item())
            if n_g == 0:
                continue
            self.group_sample_count[g] += n_g
            sub_pred = top_k_item_sorted[mask]
            sub_tgt = target[mask]
            for metric in self.metrics:
                for k in self.k_list:
                    self.group_metric_res[g][f'{metric}@{k}'] += getattr(Metric, f'{metric.upper()}')(sub_pred, sub_tgt, k)

    def neg_sample_select(self, data_dict, prediction):
        if self.mask_history:
            item_seq = data_dict['item_seq']
            prediction = torch.scatter(prediction, -1, item_seq, -1e7)
        if self.eval_mode == 'full':
            return prediction
        item_seq, target = data_dict['item_seq'], data_dict['target']
        target = target.unsqueeze(-1)
        mask_item = torch.cat([item_seq, target], dim=-1)
        if self.eval_mode == 'uni':
            sample_prob = torch.ones_like(prediction, device=self.dev) / prediction.size(-1)
        elif self.eval_mode == 'pop':
            if self.popularity.size(0) != prediction.size(-1):
                self.popularity = torch.cat([self.popularity, torch.zeros((1,), device=self.dev)], -1)
            sample_prob = self.popularity.unsqueeze(0).repeat(prediction.size(0), 1)
        else:
            raise KeyError(f'Invalid eval_model: {self.eval_mode}')
        sample_prob = sample_prob.scatter(dim=-1, index=mask_item, value=0.0)
        neg_item = torch.multinomial(sample_prob, self.neg_size)
        rank_item = torch.cat([neg_item, target], dim=-1)
        mask = torch.ones_like(prediction, device=self.dev).bool()
        mask = mask.scatter(dim=-1, index=rank_item, value=False)
        return torch.masked_fill(prediction, mask, 0.0)
