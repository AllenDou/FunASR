import torch
import copy

ori_state = torch.load("/nasmnt/models/Fun-ASR-Nano-2512/model.pt", map_location="cpu")
src_state = copy.deepcopy(ori_state)
src_state = src_state["state_dict"] if "state_dict" in src_state else src_state

for k, v in src_state.items():
    print(f"{k:60s} {tuple(v.shape)}")

