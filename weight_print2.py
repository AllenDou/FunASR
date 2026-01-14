from safetensors.torch import load_file

state_dict = load_file("/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors")

for k, v in state_dict.items():
    print(k, v.shape, v.dtype)

