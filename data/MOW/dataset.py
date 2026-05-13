import os
import cv2
import json
import numpy as np

from torch.utils.data import Dataset

from lib.core.config import cfg
from lib.utils.func_utils import load_img
from lib.utils.preprocessing import augmentation_contact, mask2bbox


class MOW(Dataset):
    def __init__(self):
        super(MOW, self).__init__()

        self.root_path = root_path = 'data/MOW'

        self.data_dir = os.path.join(self.root_path, 'data')
        self.split_dir = os.path.join(self.root_path, 'splits')
        self.contact_data_path = os.path.join(root_path, 'preprocessed_data', 'test', 'contact_data')

        with open(os.path.join(self.data_dir, 'poses.json')) as f:
            self.db = {a['image_id']: a for a in json.load(f)}

        db_split_path = os.path.join(self.split_dir, 'test.json')
        with open(db_split_path, 'r') as f:
            self.split = json.load(f)
            self.length = len(self.split)


    def __len__(self):
        return self.length


    def __getitem__(self, index):
        sample_id = self.split[index]
        ann = self.db[sample_id]
        image_id = ann['image_id']

        img_path = os.path.join(self.data_dir, 'images', f'{image_id}.jpg')
        orig_img = load_img(img_path)

        mano_valid = np.ones((1), dtype=np.float32)

        ################################## LOAD ANNOTATION DATA #####################################
        mask_ho_path = os.path.join(self.data_dir, 'masks/both', f'{image_id}.jpg')
        mask_ho = (cv2.imread(mask_ho_path) > 128)[:, :, 0]
        bbox_ho = mask2bbox(mask_ho, expansion_factor=cfg.DATASET.ho_bbox_expand_ratio)

        contact_h = np.load(os.path.join(self.contact_data_path, f'{sample_id}.npy')).astype(np.float32)
        contact_data = dict(contact_h=contact_h)
        ################################## LOAD ANNOTATION DATA #####################################

        ####################################### PROCESS CROP ########################################
        # Crop image
        crop_img = augmentation_contact(orig_img.copy(), bbox_ho, enforce_flip=False)
        ####################################### PROCESS CROP ########################################

        targets_data = dict(contact_data=contact_data)
        meta_info = dict(sample_id=sample_id, mano_valid=mano_valid, orig_img=orig_img, crop_img=crop_img)

        return dict(targets_data=targets_data, meta_info=meta_info)