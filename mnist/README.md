# Basic MNIST Example

Run these commands from the `mnist` directory. The first run downloads MNIST to `../data` if needed.

```bash
pip install -r requirements.txt
python main.py
# CUDA_VISIBLE_DEVICES=2 python main.py  # to select GPU 2
```

For a smoke test, run:

```bash
python main.py --epochs 1 --dry-run
```

This trains on one batch and then evaluates on the full test set.
`--dry-run` stops the training loop for each epoch, so use `--epochs 1` to run it just once.

To train with the default settings and save the model's state dictionary to
`mnist_cnn.pt` in the current directory, run `python main.py --save-model`.
