from funasr import AutoModel
import time
model_dir = "/nasmnt/models/Fun-ASR-Nano-2512/"

model = AutoModel(
    model=model_dir,
    #vad_model="fsmn-vad",
    #vad_kwargs={"max_single_segment_time": 30000},
    device="cuda:0",
)
wav_path = "/root/mary_had_lamb.ogg"
#wav_path = "/root/winning_call.ogg"
wav_path = "/root/winning_call.wav"
for i in range(1):
    time_start = time.time()
    res = model.generate(input=[wav_path], cache={}, batch_size_s=0, hotwords=['魔搭', 'hello'])
    time_end = time.time()
    print(f"{time_end - time_start:.2f} seconds")
text = res[0]["text"]
print(text)
