"""Yerel H.264 video yazımı. Ses kopyalanmaz; görüntü kareleri yeniden kodlanır."""
from pathlib import Path
import subprocess
import tempfile
import imageio_ffmpeg


class VideoWriter:
    def __init__(self, destination, width, height, fps):
        self.path = Path(destination)
        self.width, self.height = width, height
        self.error_file = tempfile.TemporaryFile()
        self.process = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-n',
            '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', f'{width}x{height}', '-r', str(fps), '-i', '-', '-an',
            '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '21',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(self.path)
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.error_file)
        self.closed = False

    def write(self, frame):
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError('Video kare boyutları değişemez.')
        self.process.stdin.write(frame.tobytes())

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        code = self.process.wait()
        self.error_file.seek(0)
        error = self.error_file.read().decode(errors='replace')
        self.error_file.close()
        if code:
            raise RuntimeError(f'Video kodlama başarısız ({code}): {error}')
