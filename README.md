# MNIST Digit Generator
 
A conditional diffusion model, built with PyTorch, that generates 28x28 grayscale images of handwritten digits. Give it a label from 0 to 9 and it turns random noise into an image of that digit.
 
## Download
 
[**Download DigitGenerator.exe**](https://github.com/Tyler-Williams123/MNIST-Digit-Generator/releases/latest/download/Testing.zip) (64-bit Windows). No Python needed.
 
Run it and wait for it to finish. It picks a random digit and saves the picture as `generated_image.png` in the folder you ran it from.
 
## How It Works
 
1. **Forward diffusion:** Gaussian noise is added to an MNIST image over 1,000 timesteps, using a linear beta schedule from 0.0001 to 0.02.
2. **Training:** A network learns to predict the added noise, given the noisy image, the timestep and the digit label. The loss is mean squared error.
3. **Sampling:** Starting from pure noise, DDIM sampling removes the predicted noise in a small number of steps.
 
## Model
 
The noise predictor is a small U-Net:
 
- Two downsampling stages, a bottleneck and two upsampling stages
- Residual blocks with group normalization and SiLU activations
- Skip connections between the downsampling and upsampling stages
- Learned embeddings for the timestep and digit label, added to the feature maps throughout the network
 
## Running from Source
 
### Requirements
 
- Python 3
- PyTorch
- torchvision
- Matplotlib
 
```bash
git clone https://github.com/Tyler-Williams123/MNIST-Digit-Generator.git
cd MNIST-Digit-Generator
pip install torch torchvision matplotlib
```
 
### Generate a Digit
 
A trained model (`model.pth`) is included, so you can generate an image without training:
 
```bash
python Testing.py
```
 
This picks a random digit, runs 60 DDIM steps and saves the result as `generated_image.png`. To choose the digit, change the `labels` line in `Testing.py`:
 
```python
labels = torch.tensor([7])
```
 
### Train the Model
 
```bash
python training.py
```
 
This downloads MNIST into `data/` and trains for 50 epochs (batch size 128, Adam, learning rate 0.001). A CUDA GPU is used if one is available.
 
The weights are saved to `model.pth` when training finishes, or when you stop it with `Ctrl+C`. **This overwrites the included model**, so back it up first if you want to keep it.
 
## Project Structure
 
| File | Description |
| --- | --- |
| `model.py` | U-Net noise predictor |
| `diffusion.py` | Noise schedule and forward diffusion |
| `training.py` | Training loop |
| `DDIMSampler.py` | DDIM sampling |
| `Testing.py` | Generates one digit and saves it as an image |
| `model.pth` | Trained model weights |
 