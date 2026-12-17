"""Original-object collection with explicit slider-controlled socket visibility."""
from comfy_api.latest import io as IO
from .compiler import collect_materials, ScriptError


class H3UnifiedMaterials(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id='H3UnifiedMaterialsV3', display_name='H3 V3 · 统一参考素材', category='H3 / 统一创作 V3',
            inputs=[
                IO.Int.Input('image_count', display_name='图片输入数量', optional=True,
                    default=3, min=0, max=9, step=1, display_mode=IO.NumberDisplay.slider,
                    tooltip='显示0–9个图片接口。包含故事版；已连接的接口不会被隐藏或删除。'),
                IO.Int.Input('video_count', display_name='视频输入数量', optional=True,
                    default=1, min=0, max=3, step=1, display_mode=IO.NumberDisplay.slider,
                    tooltip='显示0–3个视频接口；每段最多选3段。默认仅参考画面；在该视频的脚本条目填写 audio_reference 可启用内嵌音轨。'),
                IO.Int.Input('audio_count', display_name='音频输入数量', optional=True,
                    default=1, min=0, max=3, step=1, display_mode=IO.NumberDisplay.slider,
                    tooltip='显示0–3个音频接口；每段最多选3段。图、视频、音频合计最多12份。'),
                IO.Autogrow.Input('images', display_name='参考图片（含故事版）', optional=True,
                    template=IO.Autogrow.TemplateNames(IO.Image.Input('image'), [f'图片{i}' for i in range(1,10)], min=0)),
                IO.Autogrow.Input('videos', display_name='参考视频', optional=True,
                    template=IO.Autogrow.TemplateNames(IO.Video.Input('video'), [f'视频{i}' for i in range(1,4)], min=0)),
                IO.Autogrow.Input('audios', display_name='参考音频', optional=True,
                    template=IO.Autogrow.TemplateNames(IO.Audio.Input('audio'), [f'音频{i}' for i in range(1,4)], min=0)),
            ], outputs=[IO.Custom('H3_REFERENCES').Output(display_name='统一参考素材')])

    @classmethod
    def execute(cls, images=None, videos=None, audios=None,
                image_count=3, video_count=1, audio_count=1, **flat_inputs):
        for name,value,maximum in [('image_count',image_count,9),
                                   ('video_count',video_count,3),('audio_count',audio_count,3)]:
            if type(value) is not int or not 0 <= value <= maximum:
                raise ScriptError(f'{name}: expected an integer from 0 to {maximum}')
        # Counts control the editor only. Never truncate or compact material objects:
        # old canvases and connected high-numbered sockets must keep their identities.
        groups = {"images": images, "videos": videos, "audios": audios}
        for name, value in flat_inputs.items():
            group, separator, slot = name.partition(".")
            if not separator or group not in groups:
                raise ScriptError(f"Unexpected material input: {name}")
            existing = groups[group]
            if existing is None:
                existing = {}
            if not isinstance(existing, dict):
                raise ScriptError(f"{group}: expected named autogrow inputs")
            if slot in existing and existing[slot] is not value:
                raise ScriptError(f"Duplicate material input: {name}")
            groups[group] = {**existing, slot: value}
        return IO.NodeOutput(collect_materials(**groups))
