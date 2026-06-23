import torch.cuda
from src.utils.utils import HyperParamDict


EXP_HYPER_LIST = {
    'Data': {'dataset': None, 'item_id_pad': None, 'data_aug': None, 'seq_filter_len': None, 'if_filter_target': None, 'max_len': None, 'do_test_with_eval': None},
    'Training': {'epoch_num': None, 'train_batch': None, 'clip_grad_norm': None, 'learning_rate': None, 'l2': None, 'patience': None, 'device': None, 'num_worker': None, 'seed': None},
    'Evaluation': {'split_type': None, 'split_mode': None, 'eval_mode': None, 'metric': None, 'k': None, 'valid_metric': None, 'eval_batch': None, 'mask_history': None, 'test_device': None, 'group_by_freq': None},
    'Save': {'log_save': None, 'save': None, 'model_saved': None},
}


def experiment_hyper_load(exp_config):
    hyper_types = EXP_HYPER_LIST.keys()
    for hyper_dict in EXP_HYPER_LIST.values():
        for hyper in hyper_dict.keys():
            hyper_dict[hyper] = getattr(exp_config, hyper)
    return list(hyper_types), EXP_HYPER_LIST


def get_device():
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def get_default_config():
    parser = HyperParamDict()
    parser.add_argument('--model', default='MDoE4SR_V2_1')
    parser.add_argument('--dataset', default='Baby', type=str)
    parser.add_argument('--item_id_pad', default=0, type=int)
    parser.add_argument('--data_aug', action='store_false')
    parser.add_argument('--seq_filter_len', default=0, type=int)
    parser.add_argument('--if_filter_target', action='store_true')
    parser.add_argument('--separator', default=' ', type=str)
    parser.add_argument('--graph_type', default='None', type=str)
    parser.add_argument('--max_len', default=50, type=int)
    parser.add_argument('--do_pretraining', default=False, action='store_true')
    parser.add_argument('--pretraining_task', default=None, type=str)
    parser.add_argument('--pretraining_epoch', default=0, type=int)
    parser.add_argument('--pretraining_batch', default=0, type=int)
    parser.add_argument('--pretraining_lr', default=0.0, type=float)
    parser.add_argument('--pretraining_l2', default=0.0, type=float)
    parser.add_argument('--clip_grad_norm', default=True, type=bool)
    parser.add_argument('--epoch_num', default=100, type=int)
    parser.add_argument('--seed', default=2025, type=int)
    parser.add_argument('--train_batch', default=2048, type=int)
    parser.add_argument('--learning_rate', default=1e-3, type=float)
    parser.add_argument('--l2', default=0.0, type=float)
    parser.add_argument('--patience', default=10, type=int)
    parser.add_argument('--device', default=get_device(), type=str)
    parser.add_argument('--num_worker', default=0, type=int)
    parser.add_argument('--mark', default='', type=str)
    parser.add_argument('--split_type', default='valid_and_test')
    parser.add_argument('--split_mode', default='LS', type=str)
    parser.add_argument('--eval_mode', default='full')
    parser.add_argument('--metric', default=['hit', 'ndcg', 'mrr'])
    parser.add_argument('--k', default=[5, 10, 20, 50])
    parser.add_argument('--valid_metric', default='ndcg@10')
    parser.add_argument('--eval_batch', default=512, type=int)
    parser.add_argument('--mask_history', action='store_false')
    parser.add_argument('--test_device', default=get_device(), type=str)
    parser.add_argument('--do_test_with_eval', default=False, type=bool)
    parser.add_argument('--group_by_freq', default=False, type=bool)
    parser.add_argument('--log_save', default='log', type=str)
    parser.add_argument('--save', default='save', type=str)
    parser.add_argument('--model_saved', default=None, type=str)
    return parser


def config_override(model_config, cmd_config):
    default_config = get_default_config()
    for arg in vars(model_config):
        setattr(default_config, arg, getattr(model_config, arg))
    for arg in vars(cmd_config):
        setattr(default_config, arg, getattr(cmd_config, arg))
    return default_config
