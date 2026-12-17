"""Independent unified-input frontend; delegates to installed stable H3 nodes."""
import json
import inspect
from .compiler import ScriptError, compile_script, allocate
from .visual_video import prepare_video_references
WEB_DIRECTORY = './web'
__version__ = '0.4.1'


def controls(width=None, height=None, seed=None, timeout_minutes=None, total_seconds=None):
    for key, value in (('width', width), ('height', height)):
        if value is not None and (type(value) is not int or value < 64 or value % 64):
            raise ScriptError(key+': final dimensions must be multiples of 64; no automatic resizing')
    if width is not None and height is not None:
        if not 1080 <= max(width, height) <= 1920 or min(width, height) > 1280 or width*height > 1920*1088:
            raise ScriptError('Final geometry exceeds the installed H3 size policy')
    if seed is not None and (type(seed) is not int or not 0 <= seed <= 2147483647):
        raise ScriptError('Invalid seed')
    if timeout_minutes is not None and (type(timeout_minutes) is not int or not 5 <= timeout_minutes <= 360):
        raise ScriptError('Timeout must be 5..360 minutes')
    if total_seconds is not None and (type(total_seconds) is not int or
            not (total_seconds == 0 or 5 <= total_seconds <= 15)):
        raise ScriptError('Total duration must be 5..15 whole seconds, or 0 to use the script')


def duration_input():
    # Optional preserves older saved graphs with no total-duration widget.
    return {'total_seconds': ('INT', {'default': 0, 'min': 0, 'max': 15, 'step': 1,
        'tooltip': '0=沿用腳本；選5～15整秒指定單段時長（1～4不支援）。指定時控件優先，鏡頭起點不會改寫。原生幀數可能略有出入。'})}


def backend_class():
    import importlib
    import nodes
    original_image = nodes.NODE_CLASS_MAPPINGS.get('H3OriginalImage')
    if original_image is None:
        raise RuntimeError('ComfyUI-H3-FeiHou-Native is not loaded. Install the native package and restart ComfyUI.')
    package = original_image.__module__
    return importlib.import_module(package).H3NativeComplete


def delegate(implementation, kwargs):
    validator = getattr(type(implementation), 'VALIDATE_INPUTS', None)
    if validator is not None:
        signature = inspect.signature(validator)
        accepts_all = any(p.kind==inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
        values = kwargs if accepts_all else {k:v for k,v in kwargs.items() if k in signature.parameters}
        valid = validator(**values)
        if valid is not True:
            raise ScriptError('Stable H3 backend rejected this plan: '+str(valid))
    return implementation.generate(**kwargs)


class H3UnifiedPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'script': ('STRING', {'multiline': True, 'default': '',
                    'tooltip': 'One JSON creation script. One segment, 5–15 seconds. Reference types are optional.'})},
                'optional': duration_input()}

    RETURN_TYPES = ('STRING', 'STRING')
    RETURN_NAMES = ('完整提示词', '素材分配与编号映射')
    FUNCTION = 'preview'
    CATEGORY = 'H3 / 统一创作 V3'
    OUTPUT_NODE = True

    @classmethod
    def VALIDATE_INPUTS(cls, script=None, total_seconds=None):
        try:
            controls(total_seconds=total_seconds)
        except ScriptError as exc:
            return str(exc)
        if script is None:
            return True
        try:
            compile_script(script, total_seconds)
            return True
        except ScriptError as exc:
            return str(exc)

    def preview(self, script, total_seconds=None):
        plan = compile_script(script, total_seconds)
        prompts = '\n\n'.join('=== '+s['id']+' ===\n'+s['prompt'] for s in plan['segments'])
        mapping = json.dumps(plan, ensure_ascii=False, indent=2)
        return {'ui': {'text': [prompts, mapping]}, 'result': (prompts, mapping)}


class H3UnifiedCreation:
    DESCRIPTION = '使用參考素材與一份創作腳本生成影片，支援 SP2、Pika 15＋4，單段 5–15 秒。'
    SEARCH_ALIASES = ['统一创作', '單段', '单段', 'SP2', 'Pika']

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'references': ('H3_REFERENCES', {'tooltip': 'One shared collector; only declared per-segment slots are selected.'}),
            'script': ('STRING', {'multiline': True, 'default': '', 'tooltip': '单段 JSON 脚本，支持多个镜头。'}),
            'width': ('INT', {'default': 768, 'min': 64, 'max': 1920, 'step': 64}),
            'height': ('INT', {'default': 1280, 'min': 64, 'max': 1920, 'step': 64}),
            'seed': ('INT', {'default': 2026102701, 'min': 0, 'max': 2147483647, 'control_after_generate': True}),
            'timeout_minutes': ('INT', {'default': 240, 'min': 5, 'max': 360})},
            'optional': duration_input()}

    RETURN_TYPES = ('VIDEO', 'STRING', 'STRING')
    RETURN_NAMES = ('编号成片', '服务器成片路径', '素材分配与编号映射')
    FUNCTION = 'generate'
    CATEGORY = 'H3 / 统一创作 V3'
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    @classmethod
    def VALIDATE_INPUTS(cls, script=None, width=None, height=None, seed=None, timeout_minutes=None, total_seconds=None):
        try:
            controls(width, height, seed, timeout_minutes, total_seconds)
            if script is not None:
                compile_script(script, total_seconds)
            return True
        except ScriptError as exc:
            return str(exc)

    def generate(self, references, script, width=768, height=1280, seed=2026102701, timeout_minutes=240, total_seconds=None):
        controls(width, height, seed, timeout_minutes, total_seconds)
        plan = compile_script(script, total_seconds)
        materials = allocate(plan, references)
        # All reference categories are optional. The current full-reference
        # backend nevertheless requires a visual input for each rendered segment.
        for segment, selected in zip(plan['segments'], materials):
            if not selected['images'] and not selected['videos']:
                raise ScriptError(segment['id']+': the current full-reference backend requires an image or video. Script-only preview remains available; no absent optional category needs to be filled.')
        materials = prepare_video_references(materials, plan)
        impl = backend_class()()
        result = delegate(impl,dict(references=materials[0], prompt=plan['segments'][0]['prompt'],
                                   width=width, height=height, duration_seconds=plan['segments'][0]['duration'],
                                   seed=seed, timeout_minutes=timeout_minutes))
        if not isinstance(result, dict) or len(result.get('result', ())) != 2:
            raise RuntimeError('Stable H3 backend returned an unsupported output contract')
        return dict(result, result=tuple(result['result'])+(json.dumps(plan, ensure_ascii=False, indent=2),))


NODE_CLASS_MAPPINGS = {'H3UnifiedCreationV3': H3UnifiedCreation, 'H3UnifiedPreviewV3': H3UnifiedPreview}
NODE_DISPLAY_NAME_MAPPINGS = {
    'H3UnifiedCreationV3': 'H3 V3 · 單段生成 5–15 秒 · SP2＋Pika 15＋4',
    'H3UnifiedPreviewV3': 'H3 V3 · 解析预览（不生成）'}

# Pure compiler tests can import without the ComfyUI SDK. A real ComfyUI
# process must provide this module and will register the native autogrow node.
try:
    from .materials import H3UnifiedMaterials
except ModuleNotFoundError as exc:
    if exc.name != 'comfy_api' and not str(exc.name).startswith('comfy_api.'):
        raise
else:
    NODE_CLASS_MAPPINGS['H3UnifiedMaterialsV3'] = H3UnifiedMaterials
    NODE_DISPLAY_NAME_MAPPINGS['H3UnifiedMaterialsV3'] = 'H3 V3 · 统一参考素材'
