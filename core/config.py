'''
说明：
    config.py里存放容易变动的、全局的设置
    如需改参数，直接修改此处即可
'''
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

DEEPSEEK_BASE_URL = "https://api.deepseek.com"


