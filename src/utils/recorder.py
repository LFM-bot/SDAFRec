import datetime
import logging
import os
import time as t

import torch


class Recorder:
    def __init__(self, config):
        self.epoch = 0
        self.model_name = config.model
        self.dataset = config.dataset
        self.run_mark = config.mark
        self.log_path = config.log_save
        self.metrics = config.metric
        self.k_list = config.k
        self.batch_loss_rec = 0.0
        self.metric_records = {}
        self.time_record = {'train': 0.0, 'eval': 0.0}
        self.decimal_round = 4
        self.mark = config.mark
        self.model_saved = config.model_saved
        self.device = config.device
        self.early_stop = False
        self.core_metric = config.valid_metric
        self.patience = int(config.patience)
        self.best_metric_rec = {'epoch': 0, 'score': 0.0}
        self.step_2_stop = self.patience
        self.block_size = 6
        self.half_underline = self.block_size * len(self.metrics) * len(self.k_list)
        self._recoder_init(config)

    def reset(self):
        self.epoch = 0

    def _recoder_init(self, config):
        self._init_log()
        self._init_record()
        self._model_saving_init(config)

    def _model_saving_init(self, config):
        os.makedirs(config.save, exist_ok=True)
        timestamp = datetime.datetime.strftime(datetime.datetime.now(), '%Y-%m-%d_%H-%M-%S')
        if self.model_saved is None:
            self.model_saved = os.path.join(config.save, f'{config.model}-{self.dataset}-{self.mark}-{timestamp}.pth')
        logging.info(f'model save at: {self.model_saved}')

    def _init_log(self):
        save_path = os.path.join(self.log_path, self.dataset)
        os.makedirs(save_path, exist_ok=True)
        log_model_name = self.model_name + f'-{self.run_mark}' if len(self.run_mark) > 0 else self.model_name
        log_file = os.path.join(save_path, f'{log_model_name}_1.log')
        for i in range(100):
            if not os.path.isfile(log_file):
                break
            log_file = os.path.join(save_path, f'{log_model_name}_{i + 2}.log')
        logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, datefmt='%Y-%m-%d %H:%M:%S', filename=log_file, filemode='w')
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter('%(asctime)s %(levelname)-8s %(message)s'))
        logging.getLogger('').addHandler(console)
        logging.info(f'log save at : {log_file}')

    def _init_record(self):
        for metric in self.metrics:
            for k in self.k_list:
                self.metric_records[f'{metric}@{k}'] = []
        assert self.core_metric in self.metric_records.keys()

    def save_model(self, model):
        torch.save(model.state_dict(), self.model_saved)

    def load_best_model(self, model):
        model.load_state_dict(torch.load(self.model_saved, map_location=self.device))

    def epoch_restart(self):
        self.batch_loss_rec = 0.0
        self.epoch += 1

    def save_batch_loss(self, batch_loss):
        self.batch_loss_rec += batch_loss

    def tik_start(self):
        self._clock = t.time()

    def tik_end(self, mode='train'):
        self.time_record[mode] = t.time() - self._clock

    def _save_best_result(self, metric_res, model):
        for metric, score in metric_res.items():
            if metric in self.metric_records:
                self.metric_records[metric].append(score)
        self.early_stop_check(metric_res.get(self.core_metric), model)

    def early_stop_check(self, core_metric_res, model):
        if core_metric_res > self.best_metric_rec.get('score'):
            self.best_metric_rec['score'] = core_metric_res
            self.best_metric_rec['epoch'] = self.epoch
            self.step_2_stop = self.patience
            self.save_model(model)
        else:
            self.step_2_stop -= 1
            logging.info(f'EarlyStopping Counter: {self.patience - self.step_2_stop} out of {self.patience}')
        if self.step_2_stop == 0:
            self.early_stop = True

    def train_log_verbose(self, num_batch):
        training_loss = self.batch_loss_rec / num_batch
        logging.info('-' * self.half_underline + f'----Epoch {self.epoch}----' + '-' * self.half_underline)
        logging.info('Training Time :[%.1f s]\tTraining Loss = %.4f' % (self.time_record['train'], training_loss))

    def log_verbose_and_save(self, metric_score, eval_loss, model):
        res_str = ''
        for metric, score in metric_score.items():
            if metric == '__grouped__':
                continue
            res_str += f'{metric}:{round(score, self.decimal_round):1.4f}\t'
        eval_time = round(self.time_record['eval'], 1)
        eval_loss = '**' if eval_loss <= 0 else round(eval_loss, 4)
        logging.info(f'Evaluation Time:[{eval_time} s]\t  Eval Loss   = {eval_loss}')
        logging.info(res_str)
        self._save_best_result(metric_score, model)

    def report_best_res(self):
        best_epoch = self.best_metric_rec['epoch']
        logging.info('-' * self.half_underline + 'Best Evaluation' + '-' * self.half_underline)
        logging.info(f'Best Result at Epoch: {best_epoch}\t Early Stop at Patience: {self.patience}')
        if best_epoch <= 0:
            return
        res_str = ''
        for metric, metric_res_list in self.metric_records.items():
            res_str += f'{metric}:{round(metric_res_list[best_epoch - 1], self.decimal_round):1.4f}\t'
        logging.info(res_str)

    def report_test_result(self, test_metric_res):
        grouped = test_metric_res.pop('__grouped__', None) if isinstance(test_metric_res, dict) else None
        res_str = ''
        for metric, score in test_metric_res.items():
            res_str += f'{metric}:{round(score, self.decimal_round):1.4f}\t'
        logging.info('-' * self.half_underline + '-----Test Results------' + '-' * self.half_underline)
        logging.info(res_str)
        if grouped is not None:
            self._report_grouped_test_result(grouped)

    def _report_grouped_test_result(self, grouped):
        labels = grouped['labels']
        counts = grouped['sample_count']
        per_group = grouped['per_group']
        metric_keys = [f'{m}@{k}' for m in self.metrics for k in self.k_list]
        logging.info('-' * self.half_underline + '--Test Results by Item Frequency--' + '-' * self.half_underline)
        logging.info(f'{"freq_group":<12} {"#samples":>8}  ' + '  '.join([f'{mk:>12}' for mk in metric_keys]))
        for g, label in enumerate(labels):
            count = counts[g]
            row = f'{label:<12} {count:>8d}  '
            if count == 0:
                row += '  '.join([f'{"--":>12}' for _ in metric_keys])
            else:
                row += '  '.join([f'{round(per_group[g][mk], self.decimal_round):>12.4f}' for mk in metric_keys])
            logging.info(row)
