"""Verify the official snapshots without retrieving any test scores."""
from pathlib import Path
import argparse, json
from rival_search.adapter339 import training_bank
from rival_search.io339 import sha
import rival_search

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    base=Path(rival_search.__file__).parent
    if len(training_bank(args.archive))!=5500:raise ValueError('Training bank mismatch')
    for folder,repo,rev,pins in [
        ('giga229','ai-sage/Giga-Embeddings-instruct','2cf0fdc97194aaedf10ac0e6bf798834acd31042','giga229.json'),
        ('qwen4','Qwen/Qwen3-Embedding-4B','5cf2132abc99cad020ac570b19d031efec650f2b','qwen_pins.json'),
        ('title32','Qwen/Qwen2.5-32B-Instruct','5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd','pins327.json')]:
        local=args.root/folder
        meta=json.loads((base/pins).read_bytes())
        spec=meta.get('hashes',meta)
        if args.download:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=repo,revision=rev,local_dir=local,allow_patterns=list(spec))
        for filename,digest in spec.items():
            if sha(local/filename)!=digest:raise ValueError(f'Unexpected file {folder}/{filename}')
        print(repo,rev,len(spec),'verified')

if __name__=='__main__':main()
