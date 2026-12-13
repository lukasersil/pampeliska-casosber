"""Render the film locally on an Apple Silicon Mac. Requires NumPy, clang++ and FFmpeg."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np
from scene import build

HERE = Path(__file__).resolve().parent
FPS, DURATION = 24, 20


def wind_sound(path):
    rate = 48_000
    n = rate * DURATION
    gen = np.random.default_rng(405)
    t = np.arange(n)/rate
    freq = np.fft.rfftfreq(n, 1/rate)

    def band(lo, hi, slope=1.):
        noise = np.fft.rfft(gen.normal(size=n))
        shape = (freq / np.maximum(lo, freq))**2 / (1+(freq/hi)**(2*slope))
        s = np.fft.irfft(noise * shape, n)
        return s / max(s.std(), 1e-12)

    def breeze(a,b):
        u=np.clip((t-a)/(b-a),0,1)
        return u*u*(3-2*u)
    gust = breeze(14.72,15.88)*(1-breeze(16.7,19.60))
    air = .64+.16*np.sin(t*1.45)+.09*np.sin(t*2.12+.4)
    near = np.exp(-((t-3.1)/.89)**2)*.29+np.exp(-((t-9.8)/1.9)**2)*.25+gust
    low,mid=band(44,226,1.5),band(245,960,1.5)
    bed = .016*low*(air+.75*gust)+.011*mid*(.43*air+near)
    fade=breeze(0,.45)*(1-breeze(19.35,20))
    channels=[]
    # Fine, intermittent high-frequency friction of grass accompanies the wind envelope.
    for channel in range(2):
        patter=np.interp(t,np.linspace(0,DURATION,235),gen.uniform(.15,1.0,235))
        rustle=band(1200,5200,2.)
        s=bed+.012*band(60,420,1.4)*(.45+.6*gust)+rustle*(.0028+.020*near)*patter
        channels.append(s*fade)
    stereo=np.column_stack(channels)
    with wave.open(str(path),'wb') as stream:
        stream.setnchannels(2);stream.setsampwidth(2);stream.setframerate(rate)
        stream.writeframes((np.clip(stereo,-1,1)*32767).astype('<i2').tobytes())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=Path('Pampeliska-v3.mp4'))
    ap.add_argument('--width',type=int,default=1920,help='16:9 width, divisible by 32')
    ap.add_argument('--samples',type=int,default=48,help='physical lens samples per frame')
    ap.add_argument('--cache',type=Path,help='optional directory for geometry and intermediate files')
    ap.add_argument('--reuse-geometry',action='store_true',help='keep existing mesh and animation data')
    args=ap.parse_args()
    width=args.width;height=width*9//16
    if width<320 or width%32 or not 1<=args.samples<=256:
        ap.error('Use a width divisible by 32 and 1–256 aperture samples.')
    for tool in ['clang++','ffmpeg']:
        if not shutil.which(tool): ap.error(tool+' is missing from PATH')
    args.output=args.output.expanduser().resolve()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix='pampeliska_') as temp:
        cache=(args.cache or Path(temp)).resolve()
        cache.mkdir(parents=True,exist_ok=True)
        if not args.reuse_geometry or not (cache/'scene.json').is_file():
            print('Building botanical geometry and animation…',file=sys.stderr,flush=True)
            build(cache,FPS,DURATION)
        exe=cache/'renderer'
        subprocess.run(['clang++','-std=c++17','-O2','-fobjc-arc','-framework','Metal',
                        '-framework','Foundation',str(HERE/'renderer.mm'),'-o',str(exe)],check=True)
        wav=cache/'meadow.wav'
        wind_sound(wav)
        with tempfile.TemporaryDirectory(prefix='.pampeliska-',dir=args.output.parent) as staging:
            target=Path(staging)/'film.mp4'
            cmd=[str(exe),str(cache),str(HERE/'optics.metal'),str(width),str(height),
                 str(args.samples),'0',str(FPS*DURATION-1),'1']
            encoder=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgba',
                     '-video_size',f'{width}x{height}','-framerate',str(FPS),'-i','pipe:0',
                     '-i',str(wav),'-map','0:v:0','-map','1:a:0',
                     '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
                     '-c:v','libx264','-crf','16','-preset','fast','-profile:v','high',
                     '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
                     '-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart',
                     '-metadata','title=Pampeliška – odkvétání a první poryv větru',str(target)]
            with subprocess.Popen(cmd,stdout=subprocess.PIPE) as render:
                try:
                    enc=subprocess.Popen(encoder,stdin=render.stdout)
                    render.stdout.close()
                    enc_rc=enc.wait()
                finally:
                    if render.stdout and not render.stdout.closed: render.stdout.close()
                if render.wait()!=0 or enc_rc!=0:
                    raise RuntimeError('Rendering or encoding failed. See the diagnostics above.')
            target.replace(args.output)
    print(args.output)


if __name__=='__main__':
    main()
