"""Render the film locally on an Apple Silicon Mac. Requires NumPy, clang++ and FFmpeg."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from scene import build, RELEASE
from soundtrack import wind_sound

HERE = Path(__file__).resolve().parent
FPS, DURATION = 24, 20


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=Path('Pampeliska-se-zvukem.mp4'))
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
        wind_sound(wav, DURATION, RELEASE)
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
