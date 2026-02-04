from safetensors.torch import load_file

#state_dict = load_file("/root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca/model.safetensors")
#state_dict = load_file("/nasmnt/models/Fun-ASR-Nano-2512-vllm/model.safetensors")
#state_dict = load_file("/nasmnt/models/whisper-tiny/model.safetensors")
sd1 = load_file("/nasmnt/models/cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit/model-00001-of-00006.safetensors")
sd2 = load_file("/nasmnt/models/cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit/model-00002-of-00006.safetensors")
sd3 = load_file("/nasmnt/models/cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit/model-00003-of-00006.safetensors")
sd4 = load_file("/nasmnt/models/cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit/model-00004-of-00006.safetensors")
sd5 = load_file("/nasmnt/models/cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit/model-00005-of-00006.safetensors")
sd6 = load_file("/nasmnt/models/cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit/model-00006-of-00006.safetensors")

state_dict = {}
state_dict.update(sd1)
state_dict.update(sd2)
state_dict.update(sd3)
state_dict.update(sd4)
state_dict.update(sd5)
state_dict.update(sd6)

sd1 = load_file("/nasmnt/models/Fun-ASR-Nano-2512-vllm/model.safetensors")

state_dict = {}
state_dict.update(sd1)

for k, v in state_dict.items():
    print(k, v.shape, v.dtype)

