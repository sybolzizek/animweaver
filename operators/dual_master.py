"""Produce frame-identical edit coordinates for an RGB archive and a cuttable screener."""
from pathlib import Path
import subprocess as sp
import hashlib
import wave
import numpy as np


def write(frames, *, master, preview, mix, starts, size, fps, count, crf=12):
    """One pass over uint8 BGR frames. Lossless FFV1/PCM plus AVC/AAC with closed cuts."""
    w,h=size
    marks=list(starts)
    if (not marks or marks[0]!=0 or marks!=sorted(set(marks)) or marks[-1]>=count
            or min(w,h,fps)<=0 or w%2 or h%2 or not 0<=crf<=51):
        raise ValueError('Invalid gate, cadence, cut list or quality')
    with wave.open(str(mix),'rb') as audio:
        if (audio.getnchannels()!=2 or audio.getsampwidth()!=2 or
                audio.getnframes()*fps != audio.getframerate()*count):
            raise ValueError('Expected a sample-accurate stereo PCM16 mix')
    master,preview=map(Path,(master,preview))
    if master.exists() or preview.exists() or master==preview:
        raise FileExistsError("New destinations required")
    streams=['-map','0:v:0','-map','1:a:0']
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-n','-filter_threads','2',
         '-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-framerate',str(fps),
         '-i','pipe:0','-i',str(mix),*streams,'-c:v','ffv1','-level','3','-threads:v','3',
         '-pix_fmt','bgr0','-slicecrc','1','-c:a','copy',str(master),*streams,
         '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709',
         '-c:v','libx264','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709',
         '-color_trc','bt709','-threads:v','4','-preset','medium','-crf',str(crf),
         '-g',str(count+1),'-keyint_min','1','-bf','0','-sc_threshold','0',
         '-force_key_frames','expr:'+'+'.join(f'eq(n,{int(i)})' for i in marks),
         '-c:a','aac','-b:a','288k','-movflags','+faststart',str(preview)]
    digest=hashlib.sha256()
    with sp.Popen(cmd,stdin=sp.PIPE) as enc:
        sent=0
        try:
            for img in frames:
                if sent>=count or img.shape!=(h,w,3) or img.dtype!=np.uint8:
                    raise ValueError(f'Unexpected frame at {sent}')
                data=memoryview(np.ascontiguousarray(img)).cast('B')
                digest.update(data)
                enc.stdin.write(data)
                sent+=1
        finally:
            enc.stdin.close()
    if enc.returncode:raise sp.CalledProcessError(enc.returncode,cmd)
    if sent!=count:raise ValueError('Incomplete picture')
    return digest.hexdigest()


def verify(master,mix,digest):
    """Full decoded frame and PCM comparison before publication."""
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-threads','3','-i',str(master)]
    lines=sp.check_output([*cmd,'-map','0:v:0','-an','-filter_threads','2','-pix_fmt','bgr24',
                           '-fps_mode','passthrough','-threads:v','2','-f','hash','-hash','sha256','-'])
    if lines.decode().strip().split('=')[-1].lower()!=digest:
        raise ValueError('Lossless RGB decode mismatch')
    pcm=sp.check_output([*cmd,'-map','0:a:0','-vn','-f','s16le','-'])
    with wave.open(str(mix),'rb') as wav:
        if pcm!=wav.readframes(wav.getnframes()):
            raise ValueError('PCM decode mismatch')

