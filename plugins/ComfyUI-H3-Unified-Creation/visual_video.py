"""Prepare video references with optional synchronous audio conditioning."""
from pathlib import Path
from .compiler import ScriptError
import os
import shutil
import subprocess
import tempfile


class VisualVideo:
    def __init__(self, original):
        self.original = original

    def save_to(self, destination):
        destination = Path(destination)
        ffmpeg = shutil.which('ffmpeg')
        if not ffmpeg:
            raise RuntimeError('ffmpeg is required for lossless removal of reference-video audio')
        with tempfile.TemporaryDirectory(prefix='.h3-v2-video-', dir=destination.parent) as directory:
            source, output = Path(directory)/'source.mp4', Path(directory)/'visual.mp4'
            self.original.save_to(str(source))
            subprocess.run([ffmpeg, '-nostdin', '-v', 'error', '-i', str(source),
                            '-map', '0:v:0', '-c:v', 'copy', '-an', '-y', str(output)],
                           check=True, timeout=180)
            os.replace(output, destination)


class VideoWithSoundtrack:
    def __init__(self, original, segment_id, slot):
        self.original = original
        self.segment_id = segment_id
        self.slot = slot

    def save_to(self, destination):
        import av

        self.original.save_to(str(destination))
        try:
            with av.open(str(destination)) as container:
                has_audio = bool(container.streams.audio) and next(container.decode(audio=0), None) is not None
        except av.FFmpegError as error:
            raise ScriptError(f'{self.segment_id}: 無法讀取影片插口 {self.slot} 的音軌') from error
        if not has_audio:
            raise ScriptError(f'{self.segment_id}: 影片插口 {self.slot} 已啟用音訊參考，但檔案沒有可讀的音軌')


def prepare_video_references(materials, plan):
    prepared = []
    for segment, selected in zip(plan['segments'], materials):
        videos = []
        for slot, video in zip(segment['slots']['videos'], selected['videos']):
            if slot in segment['video_audio_labels']:
                videos.append(VideoWithSoundtrack(video, segment['id'], slot))
            else:
                videos.append(VisualVideo(video))
        prepared.append(dict(selected, videos=videos))
    return prepared
