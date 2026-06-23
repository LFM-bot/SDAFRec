import logging
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import src.model as model
from src.dataset.data_processor import DataProcessor
from src.dataset.dataset import load_specified_dataset
from src.evaluation.estimator import Estimator
from src.train.config import config_override, experiment_hyper_load
from src.utils.recorder import Recorder
from src.utils.utils import set_seed, tensor_to_device


class Trainer:
    def __init__(self, config):
        self.config = config
        self.model_name = config.model
        self._config_override(self.model_name, config)
        self.training_model = None
        self.train_batch = self.config.train_batch
        self.eval_batch = self.config.eval_batch
        self.lr = self.config.learning_rate
        self.l2 = self.config.l2
        self.epoch_num = self.config.epoch_num
        self.dev = torch.device(self.config.device)
        self.do_test = self.config.split_type == 'valid_and_test'
        self.do_test_with_eval = self.config.do_test_with_eval and self.do_test
        self.mm_gate_log_path = None
        self.mm_gate_log_warned = False
        set_seed(self.config.seed)
        self.data_processor = DataProcessor(self.config)
        self.estimator = Estimator(self.config)
        self.recorder = Recorder(self.config)
        self.data_dict, self.additional_data_dict = self.data_processor.prepare_data()
        self.estimator.load_item_popularity(self.data_processor.popularity)
        if getattr(self.config, 'group_by_freq', False):
            self.estimator.load_item_freq(self.data_processor.item_freq_count)

    def start_training(self):
        self.train()

    def train(self):
        SpecifiedDataSet = load_specified_dataset(self.model_name, self.config)
        train_dataset = SpecifiedDataSet(self.config, self.data_dict['train'], self.additional_data_dict)
        train_loader = DataLoader(train_dataset, batch_size=self.train_batch, collate_fn=train_dataset.collate_fn, shuffle=True)
        eval_dataset = SpecifiedDataSet(self.config, self.data_dict['eval'], self.additional_data_dict, mode='eval')
        eval_loader = DataLoader(eval_dataset, batch_size=self.eval_batch, collate_fn=eval_dataset.collate_fn, shuffle=False)
        tensor_to_device(self.additional_data_dict, self.dev)
        self.training_model = self._load_model()
        opt = torch.optim.AdamW(filter(lambda x: x.requires_grad, self.training_model.parameters()), betas=(0.9, 0.98), lr=self.lr, weight_decay=self.l2)
        self.recorder.reset()
        self.experiment_setting_verbose(self.training_model)
        self._init_mm_gate_log()
        logging.info('Start training...')
        for epoch in range(self.epoch_num):
            self.training_model.train()
            self.recorder.epoch_restart()
            self.recorder.tik_start()
            train_iter = tqdm(enumerate(train_loader), total=len(train_loader), desc='training')
            for step, batch_dict in train_iter:
                batch_dict['epoch'] = epoch
                batch_dict['step'] = step
                tensor_to_device(batch_dict, self.dev)
                loss = self.training_model.calc_loss(batch_dict)
                if torch.is_tensor(loss) and loss.requires_grad:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    self.recorder.save_batch_loss(loss.item())
            self.recorder.tik_end()
            self.recorder.train_log_verbose(len(train_loader))
            self._log_mm_gate(epoch)
            self.recorder.tik_start()
            eval_metric_result, eval_loss = self.estimator.evaluate(eval_loader, self.training_model)
            self.recorder.tik_end(mode='eval')
            self.recorder.log_verbose_and_save(eval_metric_result, eval_loss, self.training_model)
            if self.do_test_with_eval:
                self.recorder.report_test_result(self.test_model(self.data_dict['test']))
            if self.recorder.early_stop:
                break
        self.recorder.report_best_res()
        if self.do_test:
            self.recorder.report_test_result(self.test_model(self.data_dict['test']))
            self._maybe_run_noise_sweep()
            self._maybe_export_spectral_features()

    def _iter_mm_gates(self):
        if self.training_model is None:
            return []
        gates = []
        for name, module in self.training_model.named_modules():
            if hasattr(module, 'mm_gate'):
                gate = module.mm_gate.detach().float().cpu().view(-1)
                gates.append((name if name else '<root>', gate))
        return gates

    def _init_mm_gate_log(self):
        if not bool(getattr(self.config, 'log_mm_gate', False)):
            return
        gates = self._iter_mm_gates()
        if not gates:
            logging.warning('[mm_gate] no module with `mm_gate` found -- skipping.')
            self.mm_gate_log_warned = True
            return
        ds_name = getattr(self.config, 'dataset', 'unknown')
        mark = str(getattr(self.config, 'mark', '') or 'run').replace(os.sep, '_')
        out_dir = os.path.join(getattr(self.config, 'log_save', 'log'), ds_name)
        os.makedirs(out_dir, exist_ok=True)
        self.mm_gate_log_path = os.path.join(out_dir, f'mm_gate_{mark}.csv')
        with open(self.mm_gate_log_path, 'w', encoding='utf-8') as fw:
            fw.write('epoch,module,mean,std,min,max\n')
        logging.info(f'[mm_gate] logging alpha/mm_gate to {self.mm_gate_log_path}')
        self._log_mm_gate(epoch=-1)

    def _log_mm_gate(self, epoch):
        if not bool(getattr(self.config, 'log_mm_gate', False)) or self.mm_gate_log_path is None:
            return
        rows = []
        for name, gate in self._iter_mm_gates():
            rows.append(f'{epoch},{name},{gate.mean().item():.8f},{gate.std(unbiased=False).item():.8f},{gate.min().item():.8f},{gate.max().item():.8f}\n')
        with open(self.mm_gate_log_path, 'a', encoding='utf-8') as fw:
            fw.writelines(rows)

    def _maybe_export_spectral_features(self):
        if not bool(getattr(self.config, 'export_spectral', False)) or not hasattr(self.training_model, 'extract_spectral'):
            return
        max_seqs = int(getattr(self.config, 'export_spectral_max_seqs', 1024))
        SpecifiedDataSet = load_specified_dataset(self.model_name, self.config)
        test_dataset = SpecifiedDataSet(self.config, self.data_dict['test'], self.additional_data_dict, mode='test')
        loader = DataLoader(test_dataset, batch_size=self.eval_batch, collate_fn=test_dataset.collate_fn, shuffle=False)
        self.recorder.load_best_model(self.training_model)
        self.training_model.eval()
        buf = {'item_seq': [], 'raw_text': [], 'flt_text': [], 'raw_image': [], 'flt_image': [], 'id_embedding': []}
        n = 0
        with torch.no_grad():
            for batch_dict in loader:
                tensor_to_device(batch_dict, self.dev)
                out = self.training_model.extract_spectral(batch_dict)
                take = min(out['item_seq'].shape[0], max_seqs - n)
                for key, value in out.items():
                    buf[key].append(value[:take].numpy())
                n += take
                if n >= max_seqs:
                    break
        stacked = {key: np.concatenate(value, axis=0) for key, value in buf.items() if value}
        ds_name = getattr(self.config, 'dataset', 'unknown')
        out_dir = os.path.join('log', ds_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f'spectral_{ds_name}.npz')
        np.savez(out_path, **stacked)
        logging.info(f'[spectral_export] wrote {n} sequences -> {out_path}')

    def _maybe_run_noise_sweep(self):
        sweep_arg = getattr(self.config, 'noise_sigma_sweep', None)
        if sweep_arg in (None, ''):
            return
        sigmas = [float(s) for s in str(sweep_arg).replace(',', ' ').split() if s]
        if not sigmas or not hasattr(self.training_model, 'noise_sigma'):
            return
        original_sigma = float(self.training_model.noise_sigma)
        try:
            for sigma in sigmas:
                self.training_model.noise_sigma = float(sigma)
                logging.info(f'[noise_sweep] re-evaluating with noise_sigma = {sigma}')
                self.recorder.report_test_result(self.test_model(self.data_dict['test']))
        finally:
            self.training_model.noise_sigma = original_sigma

    def _load_model(self):
        Model = getattr(model, self.model_name)
        return Model(self.config, self.additional_data_dict).to(self.dev)

    def _config_override(self, model_name, cmd_config):
        self.model_config = getattr(model, f'{model_name}_config')()
        self.config = config_override(self.model_config, cmd_config)
        self.config.model_type = self.config.model_type.upper()
        self.config.graph_type = [g_type.upper() for g_type in self.config.graph_type]

    def experiment_setting_verbose(self, model_obj):
        logging.info('[1] Model Hyper-Parameter '.ljust(47, '-'))
        model_param_set = self.model_config.keys()
        for arg in vars(self.config):
            if arg in model_param_set:
                logging.info(f'{arg}: {getattr(self.config, arg)}')
        logging.info('[2] Experiment Hyper-Parameter '.ljust(47, '-'))
        hyper_types, exp_setting = experiment_hyper_load(self.config)
        for i, hyper_type in enumerate(hyper_types):
            logging.info((f'[2-{i + 1}] ' + hyper_type.lower() + ' hyper-parameter ').ljust(47, '-'))
            for hyper, value in exp_setting[hyper_type].items():
                logging.info(f'{hyper}: {value}')
        self.data_processor.data_log_verbose(3)
        logging.info('[1] Model Architecture '.ljust(47, '-'))
        logging.info(f'total parameters: {model_obj.calc_total_params()}')
        logging.info(model_obj)

    def test_model(self, test_data_pair=None):
        SpecifiedDataSet = load_specified_dataset(self.model_name, self.config)
        test_dataset = SpecifiedDataSet(self.config, test_data_pair, self.additional_data_dict, mode='test')
        test_loader = DataLoader(test_dataset, batch_size=self.eval_batch, collate_fn=test_dataset.collate_fn, shuffle=False)
        self.recorder.load_best_model(self.training_model)
        self.training_model.eval()
        return self.estimator.test(test_loader, self.training_model)

    def start_test(self):
        tensor_to_device(self.additional_data_dict, self.dev)
        self.training_model = self._load_model()
        self.experiment_setting_verbose(self.training_model)
        self.recorder.report_test_result(self.test_model(self.data_dict['test']))
        self._maybe_export_spectral_features()


def load_trainer(config):
    if config.model != 'MDoE4SR_V2_1':
        raise KeyError(f'Unsupported model: {config.model}')
    return Trainer(config)
