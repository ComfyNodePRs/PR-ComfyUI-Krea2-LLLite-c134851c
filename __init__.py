from comfy_api.latest import ComfyExtension
from .nodes import Krea2LLLiteLoader, Krea2LLLiteApply
from .color_guide import Krea2ColorGuideApply


class Krea2LLLiteExtension(ComfyExtension):
    async def get_node_list(self):
        return [Krea2LLLiteLoader, Krea2LLLiteApply, Krea2ColorGuideApply]


async def comfy_entrypoint():
    return Krea2LLLiteExtension()
