# Image2PlantArchitecture

[![Paper](https://img.shields.io/badge/Paper-Frontiers%20in%20AI-blue)](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1844338/full)
[![DOI](https://img.shields.io/badge/DOI-10.3389%2Ffrai.2026.1844338-green)](https://doi.org/10.3389/frai.2026.1844338)
[![arXiv](https://img.shields.io/badge/arXiv-2603.22622-b31b1b)](https://arxiv.org/abs/2603.22622)

Official code for the paper **"A vision language model for generating XML-based organ-level plant architecture representations of cowpea from simulated images"**, published in *Frontiers in Artificial Intelligence* (2026). [[Paper]](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1844338/full) [[arXiv]](https://arxiv.org/abs/2603.22622)

A Vision Language Model (VLM) for generating XML-based, organ-level 3D plant architecture representations from images. This project focuses on cowpea (Vigna unguiculata) and utilizes synthetic data generated via the Helios 3D plant simulator to train a model capable of reconstructing detailed structural parameters from 2D imagery.

## Overview

Image2PlantArchitecture treats the task of 3D plant reconstruction as a sequence generation problem. By converting procedural XML descriptions of plant morphology into a specialized token sequence, a vision encoder-decoder model (DINOv2 + GPT-2) can be trained to "translate" images into structural code.

Key contributions:
- A specialized **plant architecture tokenizer** that preserves hierarchical relationships between organs (shoots, internodes, petioles, leaves).
- An end-to-end pipeline for predicting organ-level geometric parameters (length, radius, angles) from single or multi-view images.
- Demonstration that VLMs can implicitly learn bulk plant traits (leaf area, leaf count) more accurately than traditional feature regression by understanding internal 3D structure.

## Paper Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{yun2026vision,
  title={A vision language model for generating XML-based organ-level plant architecture representations of cowpea from simulated images},
  author={Yun, Heesup and Uyehara, Isaac Kazuo and Droutsas, Ioannis and Ranario, Earl and Diepenbrock, Christine H. and Bailey, Brian N. and Earles, J. Mason},
  journal={Frontiers in Artificial Intelligence},
  volume={9},
  pages={1844338},
  year={2026},
  doi={10.3389/frai.2026.1844338},
  url={https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1844338/full}
}
```

Yun H, Uyehara IK, Droutsas I, Ranario E, Diepenbrock CH, Bailey BN and Earles JM (2026) A vision language model for generating XML-based organ-level plant architecture representations of cowpea from simulated images. *Front. Artif. Intell.* 9:1844338. doi: [10.3389/frai.2026.1844338](https://doi.org/10.3389/frai.2026.1844338)

## Repository Structure

```text
├── CowpeaSimulator/      # C++ plant simulation code and Helios integration
├── models/               # PyTorch model definitions (Dinov2 + GPT-2)
├── src/                  # Python source code for training and evaluation
│   ├── train.py          # Main training script
│   ├── plant_dataset.py  # Data loading and augmentation
│   ├── plant_tokenizer.py# XML to token conversion logic
│   └── test.ipynb        # Inference and visualization notebook
├── environment_cuda.yml  # Conda environment for GPU training
└── run_experiments.sh    # Shell script for batch experiments
```

## Installation

### 1. Python Environment
Create and activate the conda environment:
```bash
conda env create -f environment_cuda.yml -p .env
conda activate .env
```

### 2. Build the Helios Simulator
The simulator is required for re-rendering generated XML files into 3D models:
```bash
cd CowpeaSimulator
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
```

## Datasets

The dataset is available on Hugging Face at [heesup/Cowpea-Architecture-XML](https://huggingface.co/datasets/heesup/Cowpea-Architecture-XML), packaged in **WebDataset (WDS)** format (40 `.tar` shards, ~81 GB) to avoid file system overhead and rate-limiting issues during large-scale training. Each sample is a `.jpeg` image paired with its organ-level architecture `.xml`.

### Loading Data with WebDataset

```python
import webdataset as wds
from torch.utils.data import DataLoader

url = "https://huggingface.co/datasets/heesup/Cowpea-Architecture-XML/resolve/main/shard-{000000..000039}.tar"

dataset = (
    wds.WebDataset(url)
    .shuffle(1000)
    .decode("rgb")
    .to_tuple("jpeg", "xml")
)

loader = DataLoader(dataset, batch_size=32, num_workers=4)
```

## Usage

### Training
To train the model using default parameters:
```bash
python src/train.py \
    --dataset_path /path/to/dataset \
    --encoder_checkpoint facebook/dinov2-small \
    --decoder_checkpoint gpt2-medium \
    --image_size 448 \
    --batch_size 4 \
    --epoch 4
```

### Inference
You can perform inference using the `PlantArchitectureModel` class. The following example demonstrates how to generate plant tokens from an image and convert them into a structured XML representation.

```python
import torch
import cv2
import os
from models.model import PlantArchitectureModel
from transformers import AutoImageProcessor
from src.plant_tokenizer import token2vec, SOS_TOKEN, EOS_TOKEN, PAD_TOKEN
from src.string_to_xml_to_vec import vec2xml
from src.linked_xml_to_recursive_xml import recursive_to_linked, pretty_print_xml

# Load model and processor
checkpoint_path = "heesup/dinov2-small_448_Sideview_gpt2-medium"
model = PlantArchitectureModel.from_pretrained(checkpoint_path, torch_dtype=torch.float16).to("cuda")
model.eval()

# Prepare input image and metadata
# pixel_values = ... (preprocessed image tensor)
# plant_info = ... (metadata tensor)

############## Generate
with torch.no_grad():
    with torch.cuda.amp.autocast():
        result = model.generate(
            pixel_values,
            decoder_start_token_id=SOS_TOKEN,
            decoder_input_ids=plant_info,
            eos_token_id=EOS_TOKEN,
            pad_token_id=PAD_TOKEN,
            max_length=4096 * 2,
            repetition_penalty=1.1,
            use_cache=True
        )
        # Skip metadata tokens
        result_tokens = result.squeeze().cpu().numpy()[6:]

# Convert tokens back to XML
plant_vec = token2vec(result_tokens)
plant_xml = vec2xml(plant_vec)
plant_xml = recursive_to_linked(plant_xml)
plant_xml_str = pretty_print_xml(plant_xml)

# Save the generated architecture
with open("generated_plant.xml", "w") as f:
    f.write(plant_xml_str)
```

## Evaluation Results

Our best-performing model (ViT-B + GPT-2-Medium) achieved the following scores on synthetic test data:
- **BLEU-4**: 94.00%
- **ROUGE-L**: 0.5182
- **Leaf Area MAPE**: 3.2%
- **Leaf Count MAPE**: 4.1%

The model shows high robustness in predicting internal structures that are often occluded in 2D views.

## License

This project is supported by the Bill & Melinda Gates Foundation. Code is released under the MIT License.

## Contact

For questions or collaborations, please contact Heesup Yun at hspyun@ucdavis.edu.
