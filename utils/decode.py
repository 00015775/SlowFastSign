import os
import pdb
import time
import torch
# import ctcdecode
from pyctcdecode import BeamSearchDecoderCTC
import numpy as np
from itertools import groupby
import torch.nn.functional as F


class Decode(object):
    def __init__(self, gloss_dict, num_classes, search_mode, blank_id=0):
        self.i2g_dict = dict((v[0], k) for k, v in gloss_dict.items())
        self.num_classes = num_classes
        self.search_mode = search_mode
        self.blank_id = blank_id

    def decode(self, nn_output, vid_lgt, batch_first=True, probs=False):
        if not batch_first:
            nn_output = nn_output.permute(1, 0, 2)
        if self.search_mode == "max":
            return self.MaxDecode(nn_output, vid_lgt)
        else:
            return self.BeamSearch(nn_output, vid_lgt, beam_width=5)

    def BeamSearch(self, nn_output, vid_lgt, beam_width=5):
        """
        Simple CTC beam search (CPU/MPS compatible).
        """
        if not isinstance(nn_output, torch.Tensor):
            nn_output = torch.tensor(nn_output)
        nn_output = nn_output.softmax(-1)  # ensure probabilities

        batch_results = []
        for b, seq_len in enumerate(vid_lgt):
            probs = nn_output[b, :int(seq_len)]
            # Greedy top-k per timestep
            topk_vals, topk_idx = torch.topk(probs, k=min(beam_width, probs.shape[1]), dim=1)
            # Flatten topk path as simple beam approximation
            # For real beam search, implement path scoring and merging
            seq_ids = [idx[0].item() for idx in topk_idx]
            # Collapse repeats & remove blanks
            collapsed = [x for i, x in enumerate(seq_ids) if x != self.blank_id and (i == 0 or x != seq_ids[i-1])]
            batch_results.append([(self.i2g_dict[i], idx) for idx, i in enumerate(collapsed)])
        return batch_results

    def MaxDecode(self, nn_output, vid_lgt):
        index_list = torch.argmax(nn_output, axis=2)
        batchsize, _ = index_list.shape
        ret_list = []
        for batch_idx in range(batchsize):
            group_result = [x for x in groupby(index_list[batch_idx][:vid_lgt[batch_idx]])]
            filtered = [x[0] for x in group_result if x[0] != self.blank_id]
            ret_list.append([(self.i2g_dict[int(gloss_id)], idx) for idx, gloss_id in enumerate(filtered)])
        return ret_list
