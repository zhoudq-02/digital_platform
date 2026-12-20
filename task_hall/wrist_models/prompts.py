"""Model menu and prompt settings, independent of Torch and the GUI."""
from pathlib import Path

DEFAULT_TEXT_PROMPTS = 'bottle, carton of milk, cardboard shipping box, potato chip bag, crumpled tissue paper'

def model_mode(path):
    stem = Path(path).stem.lower()
    if stem == 'sam3' or stem.startswith(('sam3_', 'sam3-')):
        return 'sam3'
    if 'yoloe' not in stem:
        return 'closed'
    return 'prompt_free' if stem.endswith('-pf') else 'text'


def uses_text_prompts(path):
    return model_mode(path) in ('text', 'sam3')


def parse_prompts(value):
    if not isinstance(value, str):
        raise ValueError('文字提示应为逗号分隔的类别名称')
    names = [s.strip() for s in value.replace('，', ',').split(',') if s.strip()]
    if not names:
        raise ValueError('文字提示版需要输入类别，例如 bottle, cup, cardboard box')
    if len(names) > 80 or any(len(s) > 200 for s in names):
        raise ValueError('文字提示最多 80 类，每类最多 200 个字符')
    if len({s.casefold() for s in names}) != len(names):
        raise ValueError('文字提示类别不能重复')
    return names


