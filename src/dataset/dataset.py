import torch
from torch.utils.data import Dataset, default_collate


def load_specified_dataset(model_name, config):
    if model_name == 'MDoE4SR_V2_1':
        return SequentialDataset
    raise KeyError(f'Unsupported model: {model_name}')


class BaseSequentialDataset(Dataset):
    def __init__(self, config, data_pair, additional_data_dict=None, mode='train'):
        super(BaseSequentialDataset, self).__init__()
        assert mode in ['train', 'eval', 'test']
        self.batch_dict = {}
        self.num_users = config.num_users
        self.num_items = config.num_items
        self.config = config
        self.mode = mode
        self.dataset = config.dataset
        self.max_len = config.max_len
        self.item_seq = data_pair[0]
        self.label = data_pair[1]

    def __len__(self):
        return len(self.item_seq)

    def collate_fn(self, x):
        item_seq, seq_len, target = default_collate(x)
        self.batch_dict['item_seq'] = item_seq
        self.batch_dict['seq_len'] = seq_len
        self.batch_dict['target'] = target
        return self.batch_dict


class SequentialDataset(BaseSequentialDataset):
    def __init__(self, config, data_pair, additional_data_dict=None, mode='train'):
        super(SequentialDataset, self).__init__(config, data_pair, additional_data_dict, mode)

    def __getitem__(self, index):
        item_seq = self.item_seq[index]
        target = self.label[index]
        length = len(item_seq) if len(item_seq) < self.max_len else self.max_len
        item_seq = (self.max_len - length) * [0] + item_seq[-self.max_len:]
        assert len(item_seq) == self.max_len
        return torch.tensor(item_seq, dtype=torch.long), torch.tensor(length, dtype=torch.long), torch.tensor(target, dtype=torch.long)
