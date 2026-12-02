import numpy
import torch
import librosa
import lightning
import config as cfg
from scipy.fft import dct, idct

def load_mel(path):
  audio, _ = librosa.load(path, sr=cfg.RATE, mono=True)
  mel = librosa.feature.melspectrogram(
    y=audio, 
    sr=cfg.RATE, 
    n_fft=cfg.N_FFT, 
    hop_length=cfg.HOP_LENGTH,
    n_mels=cfg.N_MELS)
  mel = numpy.log10(mel.T)
  mel = dct(mel, axis=1)
  mel[:, cfg.CUTOFF:] = 0
  mel = idct(mel, axis=1)
  mel -= numpy.mean(mel, 1, keepdims=True)
  return audio, mel

class Dataset(torch.utils.data.Dataset):

  def __init__(self):
    audio, mel = load_mel(cfg.TRAIN_WAV)
    self.mel = mel
    
    time = (
      (numpy.arange(mel.shape[0]) / mel.shape[0]) 
      * (audio.shape[0] / cfg.RATE))
    label = numpy.zeros(mel.shape[0])
    with open(cfg.TRAIN_LABEL) as file:
      for line in file:
        data = line.strip("\n").split("\t")
        start = float(data[0])
        stop = float(data[1])
        label[(start <= time) * (time <= stop)] = 1
    self.label = label
    
    self.duration = int(cfg.RATE * cfg.DURATION / cfg.HOP_LENGTH)
    self.step = self.duration // 2
    
  def __len__(self):
    return int((self.mel.shape[0] - self.duration) / self.step)
  
  def __getitem__(self, index):
    start = index * self.step
    stop = start + self.duration
    return self.mel[start:stop], self.label[start:stop]

class Block(torch.nn.Module):
  
  def __init__(self, dim):
    super().__init__()
    self.conv1 = torch.nn.Conv1d(dim, dim, 3, 1, 1, groups=dim)
    self.conv2 = torch.nn.Conv1d(dim, 2 * dim, 1)
    self.conv3 = torch.nn.Conv1d(dim, dim, 1)
  
  def forward(self, x):
    y = self.conv1(x)
    y = y * y.square().mean(1, True).rsqrt()
    y = self.conv2(y).chunk(2, 1)
    y = y[0] * torch.nn.functional.softsign(y[1])
    y = self.conv3(y)
    return y + x

class Model(torch.nn.Module):
  
  def __init__(self):
    super().__init__()
    def block(in_dim, out_dim):
      return [
        torch.nn.Conv1d(in_dim, out_dim, 1),
        Block(out_dim),
        Block(out_dim)]
    self.layers = torch.nn.Sequential(
      *block(cfg.N_MELS, 256),
      *block(256, 128),
      *block(128, 64),
      *block(64, 32),
      *block(32, 16),
      torch.nn.Conv1d(16, 1, 1),
      torch.nn.Flatten(1))
    
  def forward(self, x):
    return self.layers(x.mT)

class Trainer(lightning.LightningModule):
  
  def __init__(self):
    super().__init__()
    self.model = Model()
    self.bce = torch.nn.BCEWithLogitsLoss()
  
  def configure_optimizers(self):
    opt = torch.optim.AdamW(self.model.parameters(), cfg.LR)
    sch = torch.optim.lr_scheduler.StepLR(opt, cfg.STEP, cfg.GAMMA)
    return [opt], [sch]
  
  def training_step(self, batch, _):
    mel, label = batch
    output = self.model(mel)
    loss = self.bce(output, label)
    self.log("loss", loss, True)
    return loss
  
  def on_train_epoch_end(self):
    sch = self.lr_schedulers()
    if sch.optimizer.param_groups[0]["lr"] > cfg.MIN_LR:
      sch.step()

if __name__ == "__main__":
  dataset = Dataset()
  dataloader = torch.utils.data.DataLoader(
    dataset=dataset,
    batch_size=cfg.BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    drop_last=True,
    persistent_workers=True)
  trainer = lightning.Trainer(
    max_epochs=cfg.EPOCHS)
  trainer.fit(
    model=Trainer(),
    train_dataloaders=dataloader)
