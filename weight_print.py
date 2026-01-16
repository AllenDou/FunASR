import torch
import copy

ori_state = torch.load("/nasmnt/models/Fun-ASR-Nano-2512/model.pt", map_location="cpu")
src_state = copy.deepcopy(ori_state)
src_state = src_state["state_dict"] if "state_dict" in src_state else src_state
src_state = src_state["model_state_dict"] if "model_state_dict" in src_state else src_state
src_state = src_state["model"] if "model" in src_state else src_state

for k, v in src_state.items():
   print(k, v.shape, v.dtype)

