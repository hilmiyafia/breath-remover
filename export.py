import torch
import config as cfg
from main import Model

model = Model()
state_dict = torch.load(r"lightning_logs\version_0\checkpoints\epoch=199-step=2800.ckpt")["state_dict"]
state_dict = {k.replace("model.", ""): v for k, v in state_dict.items() if k.startswith("model.")}
model.load_state_dict(state_dict)

dummy = torch.randn(1, cfg.RATE, cfg.N_MELS)
torch.onnx.export(
  model, 
  dummy, 
  "model.onnx",
  input_names=["mel"],
  output_names=["mask"], 
  dynamic_shapes={
    "x": {1: "time"}},
  external_data=False)

torch.save(state_dict, "model.pt")
