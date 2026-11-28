# Model checkpoint storage

Training writes `best_model.pt`, `latest_checkpoint.pt`, validation metrics, and
history into the artifact directory. Point the directory at a **locally synced
Google Drive folder** to keep checkpoints out of this Git project while letting
Google Drive sync them. No Drive API credentials are needed by the code.

On macOS/Linux, set the path for the current shell and train:

```sh
export ASL_ARTIFACT_DIR="/path/to/your/Google Drive/ASL-Neural-Network/artifacts"
.venv/bin/python train.py
```

The directory is created if needed. `--output PATH` overrides the environment
variable. After an interruption, resume from the latest completed epoch in the
same synced folder:

```sh
.venv/bin/python train.py --resume
```

If moving to another computer, let Drive sync `latest_checkpoint.pt` before
resuming. To load the best validation checkpoint later, use `load_best_model`
from `model.py` and pass the synced file path:

```python
from model import load_best_model

model, metadata = load_best_model("/path/to/Google Drive/ASL-Neural-Network/artifacts/best_model.pt")
print(metadata["class_names"])
```

The model weights and training outputs are ignored by Git. Keep the checkpoint
and this project's matching `model.py`, class ordering, and preprocessing together.
