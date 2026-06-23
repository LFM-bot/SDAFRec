import copy
import logging
import os

import numpy as np


class DataProcessor:
    def __init__(self, config):
        self.config = config
        self.model_name = config.model
        self.dataset = config.dataset
        self.data_aug = config.data_aug
        self.item_id_pad = config.item_id_pad
        self.sep = config.separator
        self.data_path = None
        self.train_data = None
        self.eval_data = None
        self.test_data = None
        self.do_data_split = True
        self.popularity = None
        self.split_type = config.split_type
        self.split_mode = config.split_mode
        self.eval_ratio = 0.2
        self.max_item = 0
        self.num_items = 0
        self.num_users = 0
        self.seq_avg_len = 0.0
        self.total_seq_len = 0.0
        self.density = 0.0
        self.sparsity = 0.0
        self.item_freq_count = None
        self._init_data_processor()

    def _init_data_processor(self):
        if self.split_mode == 'PS':
            self.do_data_split = False
        elif self.split_mode.split('@')[0] == 'LS_R':
            self.eval_ratio = float(self.split_mode.split('@')[-1])
            self.split_mode = 'LS_R'
        self._set_data_path()

    def prepare_data(self):
        if self.do_data_split:
            seq_data_list = self._load_row_data()
            self._train_test_split(seq_data_list)
        else:
            self._load_pre_split_data()
        data_dict = {'train': self.train_data, 'eval': self.eval_data, 'test': self.test_data, 'raw_train': self.row_train_data}
        extra_data_dict = self._prepare_additional_data()
        self.set_user_item_info()
        self._compute_train_item_freq()
        return data_dict, extra_data_dict

    def _prepare_additional_data(self):
        additional_data_dict = {}
        additional_data_dict['raw_text_feature'] = np.load(os.path.join(self.data_path, 'item_text_feat.npy'))
        additional_data_dict['raw_img_feature'] = np.load(os.path.join(self.data_path, 'item_image_feat.npy'))
        return additional_data_dict

    def set_user_item_info(self):
        self.config.num_items = self.num_items
        self.config.num_users = self.num_users

    def _set_data_path(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        self.data_path = os.path.join(root, 'dataset', self.dataset)

    def _read_seq_data(self, file_path):
        data_list = []
        with open(file_path, 'r', encoding='utf-8') as fr:
            for line in fr.readlines():
                item_seq = list(map(int, line.strip().split(self.sep)))
                item_seq = [item + self.item_id_pad for item in item_seq]
                self.max_item = max(self.max_item, max(item_seq))
                self.total_seq_len += float(len(item_seq))
                self.num_users += 1
                data_list.append(item_seq)
        return data_list

    def _load_row_data(self):
        seq_data_list = self._read_seq_data(os.path.join(self.data_path, f'{self.dataset}.seq'))
        self._set_statistic(seq_data_list)
        return seq_data_list

    def _set_statistic(self, seq_data_list):
        self.seq_avg_len = round(float(self.total_seq_len) / self.num_users, 4)
        self.density = round(float(self.total_seq_len) / self.num_users / self.max_item, 4)
        self.sparsity = 1 - self.density
        self.num_users = int(self.num_users)
        self.num_items = int(self.max_item + 1)
        self.popularity = [0.0 for _ in range(self.num_items)]
        for item_seq in seq_data_list:
            for item in item_seq:
                self.popularity[item] += 1.0
        self.popularity = [p / self.total_seq_len for p in self.popularity]

    def _compute_train_item_freq(self):
        train_pair = getattr(self, 'row_train_data', None) or self.train_data
        if train_pair is None:
            return
        train_x, train_y = train_pair
        freq = [0 for _ in range(self.num_items)]
        for seq in train_x:
            for item in seq:
                if 0 <= item < self.num_items:
                    freq[item] += 1
        for target in train_y:
            if isinstance(target, (list, tuple, np.ndarray)):
                for item in target:
                    if 0 <= int(item) < self.num_items:
                        freq[int(item)] += 1
            elif 0 <= int(target) < self.num_items:
                freq[int(target)] += 1
        self.item_freq_count = freq

    def _load_pre_split_data(self):
        train_data_list = self._read_seq_data(os.path.join(self.data_path, f'{self.dataset}.train'))
        eval_data_list = self._read_seq_data(os.path.join(self.data_path, f'{self.dataset}.eval'))
        train_x = [seq[:-1] for seq in train_data_list if len(seq) > 1]
        train_y = [seq[-1] for seq in train_data_list if len(seq) > 1]
        eval_x = [seq[:-1] for seq in eval_data_list if len(seq) > 1]
        eval_y = [seq[-1] for seq in eval_data_list if len(seq) > 1]
        self.row_train_data = copy.deepcopy(train_x), copy.deepcopy(train_y)
        self._data_augmentation(train_x, train_y)
        if self.split_type == 'valid_and_test':
            test_data_list = self._read_seq_data(os.path.join(self.data_path, f'{self.dataset}.test'))
            test_x = [seq[:-1] for seq in test_data_list if len(seq) > 1]
            test_y = [seq[-1] for seq in test_data_list if len(seq) > 1]
            self.test_data = (test_x, test_y)
            test_seq = [seq + [target] for seq, target in zip(test_x, test_y)]
        self.train_data = (train_x, train_y)
        self.eval_data = (eval_x, eval_y)
        all_data_list = [seq + [target] for seq, target in zip(train_x, train_y)]
        all_data_list.extend([seq + [target] for seq, target in zip(eval_x, eval_y)])
        if self.split_type == 'valid_and_test':
            all_data_list.extend(test_seq)
        self._set_statistic(all_data_list)

    def _train_test_split(self, seq_data_list):
        if self.split_type == 'valid_only':
            train_x, train_y, eval_x, eval_y = self._leave_one_out_split(seq_data_list)
        elif self.split_mode == 'LS':
            train_x = [item_seq[:-3] for item_seq in seq_data_list if len(item_seq) > 3]
            train_y = [item_seq[-3] for item_seq in seq_data_list if len(item_seq) > 3]
            eval_x = [item_seq[:-2] for item_seq in seq_data_list if len(item_seq) > 2]
            eval_y = [item_seq[-2] for item_seq in seq_data_list if len(item_seq) > 2]
            test_x = [item_seq[:-1] for item_seq in seq_data_list if len(item_seq) > 1]
            test_y = [item_seq[-1] for item_seq in seq_data_list if len(item_seq) > 1]
            self.test_data = (test_x, test_y)
        else:
            train_x, train_y, test_x, test_y = self._leave_one_out_split(seq_data_list)
            eval_x, eval_y, test_x, test_y = self._split_by_ratio(test_x, test_y)
            self.test_data = (test_x, test_y)
        self.row_train_data = (copy.deepcopy(train_x), copy.deepcopy(train_y))
        self._data_augmentation(train_x, train_y)
        self.train_data = (train_x, train_y)
        self.eval_data = (eval_x, eval_y)

    def _leave_one_out_split(self, seq_data):
        train_x = [item_seq[:-2] for item_seq in seq_data if len(item_seq) > 2]
        train_y = [item_seq[-2] for item_seq in seq_data if len(item_seq) > 2]
        eval_x = [item_seq[:-1] for item_seq in seq_data if len(item_seq) > 1]
        eval_y = [item_seq[-1] for item_seq in seq_data if len(item_seq) > 1]
        return train_x, train_y, eval_x, eval_y

    def _split_by_ratio(self, test_x, test_y):
        eval_size = int(len(test_y) * self.eval_ratio)
        index = np.arange(len(test_y))
        np.random.shuffle(index)
        eval_index = index[:eval_size]
        test_index = index[eval_size:]
        return [test_x[i] for i in eval_index], [test_y[i] for i in eval_index], [test_x[i] for i in test_index], [test_y[i] for i in test_index]

    def _data_augmentation(self, train_x, train_y):
        if not self.data_aug:
            return
        aug_train_x = [item_seq[:last] for item_seq in train_x for last in range(1, len(item_seq))]
        aug_train_y = [item_seq[next_i] for item_seq in train_x for next_i in range(1, len(item_seq))]
        train_x.extend(aug_train_x)
        train_y.extend(aug_train_y)

    def data_log_verbose(self, order):
        logging.info(f'[{order}] Data Statistic '.ljust(47, '-'))
        logging.info(f'dataset: {self.dataset}')
        logging.info(f'user number: {self.num_users}')
        logging.info(f'item number: {self.max_item}')
        logging.info(f'average seq length: {self.seq_avg_len}')
        logging.info(f'density: {self.density} sparsity: {self.sparsity}')
        if self.split_type == 'valid_only':
            logging.info(f'train samples: {len(self.train_data[0])}\teval samples: {len(self.eval_data[0])}')
        else:
            logging.info(f'train samples: {len(self.train_data[0])}\teval samples: {len(self.eval_data[0])}\ttest samples: {len(self.test_data[0])}')
