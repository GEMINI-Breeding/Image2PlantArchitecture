import argparse
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi, create_repo
from tqdm import tqdm

def upload_wds_dataset(dataset_path, repo_id, token, private=True):
    api = HfApi(token=token)
    
    print(f"Ensuring repository {repo_id} exists...")
    create_repo(repo_id, token=token, repo_type="dataset", private=private, exist_ok=True)

    print(f"Scanning for tar files in {dataset_path}...")
    tar_files = [f for f in os.listdir(dataset_path) if f.endswith(".tar")]
    tar_files.sort()
    
    print(f"Found {len(tar_files)} shards. Starting upload...")
    
    for tar_file in tqdm(tar_files, desc="Uploading shards"):
        file_path = os.path.join(dataset_path, tar_file)
        api.upload_file(
            path_or_fileobj=file_path,
            path_in_repo=tar_file,
            repo_id=repo_id,
            repo_type="dataset",
            token=token
        )

    print("Uploading README.md...")
    repo_name = repo_id.split("/")[-1]
    shard_range = f"000000..{len(tar_files) - 1:06d}" if tar_files else "000000..000039"
    readme_content = f"""---
license: mit
task_categories:
- image-to-text
tags:
- biology
- plant-phenotyping
- synthetic-data
- cowpea
- plant-architecture
- webdataset
---

# {repo_name}

This dataset contains simulated images of Cowpea plants paired with organ-level architecture representations in XML format, packaged in **WebDataset (.tar)** format for efficient high-performance training.

## Dataset Structure
The dataset is sharded into `.tar` files, each containing up to 10,000 samples.
Each sample consists of:
- `.jpeg`: The plant image
- `.xml`: The organ-level architecture representation
- `.json`: (Optional) Metadata

## Usage with WebDataset
You can load this dataset directly in PyTorch using the `webdataset` library:

```python
import webdataset as wds
from torch.utils.data import DataLoader

url = "https://huggingface.co/datasets/{repo_id}/resolve/main/shard-{{{shard_range}}}.tar"
dataset = (
    wds.WebDataset(url)
    .decode("rgb")
    .to_tuple("jpeg", "xml")
)

dataloader = DataLoader(dataset, batch_size=16)
for images, xmls in dataloader:
    # training loop
    pass
```

## Citation
If you use this dataset, please cite:

```bibtex
@article{{yun2026vision,
  title={{A vision language model for generating XML-based organ-level plant architecture representations of cowpea from simulated images}},
  author={{Yun, Heesup and Uyehara, Isaac Kazuo and Droutsas, Ioannis and Ranario, Earl and Diepenbrock, Christine H. and Bailey, Brian N. and Earles, J. Mason}},
  journal={{Frontiers in Artificial Intelligence}},
  volume={{9}},
  pages={{1844338}},
  year={{2026}},
  doi={{10.3389/frai.2026.1844338}},
  url={{https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1844338/full}}
}}
```
"""
    api.upload_file(
        path_or_fileobj=readme_content.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        token=token
    )

    print("Upload complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload WDS shards to Hugging Face Hub")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--repo_id", type=str, required=True)
    parser.add_argument("--token", type=str, default=None)
    parser.add_argument("--public", action="store_true")

    args = parser.parse_args()
    upload_wds_dataset(args.dataset_path, args.repo_id, args.token, private=not args.public)
