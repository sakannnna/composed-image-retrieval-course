import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetch_assets import hf_assets,ROOT
hf_assets('Qwen/Qwen3-VL-2B-Instruct',ROOT/'weights/Qwen3-VL-2B-Instruct',['config.json','generation_config.json','preprocessor_config.json','video_preprocessor_config.json','tokenizer_config.json','chat_template.json','merges.txt','vocab.json','tokenizer.json','model.safetensors'])
