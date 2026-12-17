import importlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from test_compiler import PACKAGE
MODULE=importlib.import_module(PACKAGE.__name__ + '.visual_video')


class VisualVideoTests(unittest.TestCase):
    def test_fail_closed_without_ffmpeg(self):
        with patch.object(MODULE.shutil,'which',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'ffmpeg'):
                MODULE.VisualVideo(object()).save_to('/nonexistent/unused.mp4')

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'requires existing FFmpeg CLI')
    def test_real_video_packets_preserved_and_audio_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory);source=directory/'input.mp4';output=directory/'output.mp4'
            subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','color=c=blue:s=64x64:r=5:d=1',
                            '-f','lavfi','-i','sine=frequency=440:sample_rate=8000:duration=1',
                            '-c:v','libx264','-threads','1','-pix_fmt','yuv420p','-c:a','aac','-shortest','-y',str(source)],check=True)
            class Source:
                def save_to(self,path):shutil.copyfile(source,path)
            MODULE.VisualVideo(Source()).save_to(output)
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(output)]))
            self.assertEqual([s['codec_type'] for s in info['streams']],['video'])
            self.assertEqual(info['streams'][0]['width'],64)
            def hashes(path):
                value=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_packets',
                    '-show_data_hash','sha256','-show_entries','packet=data_hash','-of','json',str(path)]))
                return [p['data_hash'] for p in value['packets']]
            self.assertEqual(hashes(source),hashes(output))
            self.assertFalse(list(directory.glob('.h3-v2-video-*')))


    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'requires existing FFmpeg CLI')
    def test_ready_video_keeps_soundtrack_only_for_enabled_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder/'source.mp4'
            subprocess.run([
                'ffmpeg', '-nostdin', '-v', 'error',
                '-f', 'lavfi', '-i', 'color=c=red:s=64x64:r=5:d=1',
                '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=8000:duration=1',
                '-c:v', 'libx264', '-threads', '1', '-c:a', 'aac', '-shortest', str(source),
            ], check=True)

            class Source:
                def save_to(self,path):
                    shutil.copyfile(source,path)

            clip=Source()
            plan={'segments':[{'id':'s1','slots':{'videos':[1,3]},'video_audio_labels':{3:'<Audio 1>'}}]}
            materials=MODULE.prepare_video_references([{'videos':[clip,clip]}],plan)
            silent, enabled = materials[0]['videos']
            silent_path, enabled_path = folder/'silent.mp4', folder/'enabled.mp4'
            silent.save_to(silent_path)
            enabled.save_to(enabled_path)
            self.assertEqual(enabled_path.read_bytes(), source.read_bytes())

            class SilentSource:
                def save_to(self,path):
                    shutil.copyfile(silent_path,path)

            bad=MODULE.VideoWithSoundtrack(SilentSource(),'s1',3)
            with self.assertRaisesRegex(MODULE.ScriptError,'s1:.*3.*音軌'):
                bad.save_to(folder/'bad.mp4')


if __name__=='__main__':unittest.main()
