import os
import tqdm
import numpy
import torch
import config as cfg
import scipy.io.wavfile as wavfile
from main import Model, load_mel

model = Model()
state_dict = torch.load(r"lightning_logs\version_0\checkpoints\epoch=999-step=14000.ckpt")["state_dict"]
state_dict = {k.replace("model.", ""): v for k, v in state_dict.items() if k.startswith("model.")}
model.load_state_dict(state_dict)

with torch.no_grad():
  for file in tqdm.tqdm(os.listdir(cfg.INFER_FOLDER)):
    audio, mel = load_mel(f"{cfg.INFER_FOLDER}/{file}")
    mel = torch.FloatTensor(mel)[None]
    output = model(mel).sigmoid()[None, None]
    output = torch.nn.functional.interpolate(output, (1, audio.shape[0]), mode="bilinear")
    output = torch.flatten(output).numpy()
    output = audio * (1 - output * (1 - cfg.REDUCTION))
    output = (output * (2 ** 15)).astype(numpy.int16)
    wavfile.write(file, cfg.RATE, output)
