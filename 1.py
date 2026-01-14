from funasr import AutoModel

model_dir = "/nasmnt/models/Fun-ASR-Nano-2512/"

model = AutoModel(
    model=model_dir,
    vad_model="fsmn-vad",
    vad_kwargs={"max_single_segment_time": 30000},
    device="cuda:0",
)
wav_path = "/root/asr_example.wav"
res = model.generate(input=[wav_path], cache={}, batch_size_s=0)
text = res[0]["text"]
print(text)
