import os
import torch
import numpy as np
from easydict import EasyDict as edict

from lib.core.logger import ColorLogger
from lib.utils.log_utils import init_dirs


cfg = edict()


""" Dataset """
cfg.DATASET = edict()
cfg.DATASET.test_name = 'MOW'
cfg.DATASET.workers = 2
cfg.DATASET.ho_bbox_expand_ratio = 1.3


""" Model - HMR """
cfg.MODEL = edict()
cfg.MODEL.input_img_shape = (256, 256)
cfg.MODEL.img_mean = (0.485, 0.456, 0.406)
cfg.MODEL.img_std = (0.229, 0.224, 0.225)
# MANO
cfg.MODEL.human_model_path = 'data/base_data/human_models'
# Prompt
cfg.MODEL.prompt_data_path = 'data/base_data/prompt_data'
# Contact
cfg.MODEL.c_thres_in_the_wild = 0.035 # Reasonable for MOW dataset
# Backbone
cfg.MODEL.backbone_type = 'hamer'


""" Test Detail """
cfg.TEST = edict()
cfg.TEST.batch = 1


""" OTHERS """
torch.backends.cudnn.benchmark = True
logger = None


def update_config(test_name='', exp_dir='', ckpt_path=''):
    if test_name == '':
        test_name = 'MOW'
    cfg.DATASET.test_name = test_name

    if not hasattr(cfg, 'TRAIN'):
        cfg.TRAIN = edict()
    cfg.TRAIN.seed = 314

    global logger
    log_dir = os.path.join(exp_dir, 'log')
    try:
        init_dirs([log_dir])
        logger = ColorLogger(log_dir)
        logger.info("Logger initialized successfully!")
    except Exception as e:
        print(f"Failed to initialize logger: {e}")
        logger = None