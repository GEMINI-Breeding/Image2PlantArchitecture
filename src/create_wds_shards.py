import os
import webdataset as wds
from tqdm import tqdm
import argparse

def create_shards(dataset_path, output_path, max_count=10000):
    os.makedirs(output_path, exist_ok=True)
    
    xml_dir = os.path.join(dataset_path, "xml")
    img_dir = os.path.join(dataset_path, "images")
    
    # We use a pattern for shard names
    pattern = os.path.join(output_path, "shard-%06d.tar")
    
    writer = wds.ShardWriter(pattern, maxcount=max_count)
    
    print(f"Starting sharding process...")
    print(f"XML Dir: {xml_dir}")
    print(f"Image Dir: {img_dir}")
    
    # Using scandir for efficiency with millions of files
    count = 0
    missing_images = 0
    
    with os.scandir(xml_dir) as entries:
        for entry in tqdm(entries, desc="Sharding"):
            if entry.is_file() and entry.name.endswith(".xml"):
                base_name = os.path.splitext(entry.name)[0]
                
                # Check for corresponding image (try .jpeg and .jpg)
                img_path = os.path.join(img_dir, base_name + ".jpeg")
                if not os.path.exists(img_path):
                    img_path = os.path.join(img_dir, base_name + ".jpg")
                
                if os.path.exists(img_path):
                    # Read files
                    with open(entry.path, "rb") as f:
                        xml_data = f.read()
                    with open(img_path, "rb") as f:
                        img_data = f.read()
                    
                    # Write to shard
                    sample = {
                        "__key__": base_name,
                        "xml": xml_data,
                        "jpeg": img_data
                    }
                    writer.write(sample)
                    count += 1
                else:
                    missing_images += 1
                    
    writer.close()
    print(f"Finished sharding.")
    print(f"Total samples: {count}")
    print(f"Missing images: {missing_images}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--max_count", type=int, default=10000)
    args = parser.parse_args()
    
    create_shards(args.dataset_path, args.output_path, args.max_count)
