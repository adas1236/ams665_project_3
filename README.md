# AMSC665 Project 3

Install the dependencies with `uv sync --locked`.

- Diffusion maps. Open `src/LJ7in2D_AMSC665.ipynb` with the course files `LJ7bins_confs.txt` and `MALAtrajectory.txt` in `provided_assignment_files/`.
- Diffusion models. Run `uv run python src/diffusion_models.py` to generate the plots in `latex/images/`.
- Character-level GPT. Put the GPT-4 train and validation text files from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main) in `data/raw/`.

To reproduce the 20,000-step GPU run:

```sh
PYTHONPATH=src uv run python -m cs336_basics.training.train_tinystories \
    --output data/problem3_gpu_long --train_chars 400000000 \
    --steps 20000 --batch_size 16 --val_every 500 --context_length 1024 \
    --num_layers 8 --d_model 384 --num_heads 12 --d_ff 768 \
    --peak_lr 0.0012 --min_lr 0.00012 --warmup_steps 400 --sample_chars 1000
```

[`weights/tinystories-long.pt`](weights/tinystories-long.pt) contains the CPU weights from step 20,000, the arguments for `TransformerLM`, and the character vocabulary. To load it, run Python with `PYTHONPATH=src`:

```python
import torch
from cs336_basics.nn_layers.transformer import TransformerLM
from cs336_basics.tokenization.character_tokenizer import CharacterTokenizer

checkpoint = torch.load("weights/tinystories-long.pt", map_location="cpu", weights_only=True)
model = TransformerLM(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
tokenizer = CharacterTokenizer(checkpoint["characters"])
```
