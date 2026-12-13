"""Synthesize a stereo meadow, dry corollas and passing wind from noise and oscillators."""
import argparse
import wave

import numpy as np


def add_field_sounds(stereo, rate, release):
    rng = np.random.default_rng(81583)

    def place(at, signal, pan):
        start = round(at * rate)
        if start >= len(stereo):
            return
        pan = np.clip(pan, -1, 1)
        angle = (pan + 1) * np.pi / 4
        end = min(len(stereo), start + len(signal))
        stereo[start:end] += signal[:end-start, None] * np.array([np.cos(angle), np.sin(angle)])

    def grains(start, span, count, level, pan, coarse=False):
        # Irregular contacts between dry surfaces, with a different resonance and
        # decay on each contact. The slower grass strokes overlap in the gust.
        for at in np.sort(rng.uniform(0, span, count)):
            duration = rng.uniform(.10, .33) if coarse else rng.uniform(.018, .095)
            n = round(duration * rate)
            t = np.arange(n) / rate
            freq = np.fft.rfftfreq(n, 1/rate)
            center = rng.uniform(850, 1950) if coarse else rng.uniform(1900, 4650)
            response = np.exp(-.5 * (np.log2(np.maximum(freq, 1)/center)/.73)**2)
            grain = np.fft.irfft(np.fft.rfft(rng.normal(size=n))*response, n)
            envelope = np.sin(np.pi*t/duration)**1.2 * np.exp(-2.7*t/duration)
            swell = .34 + .66*np.sin(np.pi*at/span)**1.4
            gain = level * rng.uniform(.55, 1.15) * swell
            place(start+at, gain * envelope * grain / max(grain.std(), .001),
                  pan + rng.uniform(-.13, .13))

    # A distant bird makes two short phrases from one side of the meadow.
    for onset, calls in [(1.08, [(0, .18, 2700, 3250), (.28, .23, 3070, 2410)]),
                         (12.06, [(0, .16, 2610, 3110), (.22, .13, 2910, 3320),
                                  (.48, .24, 3080, 2300)])]:
        for delay, duration, low, high in calls:
            t = np.arange(round(duration * rate)) / rate
            u = t/duration
            hz = low+(high-low)*u + 150*np.sin(np.pi*u) + 32*np.sin(2*np.pi*18*t)
            phase = np.cumsum(hz)*2*np.pi/rate
            note = (.013*np.sin(phase)+.0013*np.sin(2*phase))*np.sin(np.pi*u)**1.6
            place(onset+delay, note, .49)
            place(onset+delay+.039, .15*note, -.16)

    grains(3.12, .91, 13, .042, -.15)
    grains(6.96, 1.42, 27, .066, -.19)
    grains(8.52, .47, 19, .092, -.27)
    grains(9.12, .63, 9, .039, -.29)
    grains(release-.94, 1.29, 48, .078, -.47, coarse=True)
    grains(release-.11, 1.62, 52, .065, .39, coarse=True)


def wind_sound(path, duration=20, release=15.83):
    rate = 48_000
    n = int(rate * duration)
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
    gust = breeze(release-1.11,release+.05)*(1-breeze(release+.87,release+3.77))
    air = .64+.16*np.sin(t*1.45)+.09*np.sin(t*2.12+.4)
    near = np.exp(-((t-3.1)/.89)**2)*.29+np.exp(-((t-9.8)/1.9)**2)*.25+gust
    low,mid=band(44,226,1.5),band(245,960,1.5)
    bed = .016*low*(air+.75*gust)+.011*mid*(.43*air+near)
    fade=breeze(0,.45)*(1-breeze(duration-.65,duration))
    channels=[]
    # Fine, intermittent high-frequency friction of grass accompanies the wind envelope.
    for channel in range(2):
        patter=np.interp(t,np.linspace(0,duration,235),gen.uniform(.15,1.0,235))
        rustle=band(1200,5200,2.)
        s=bed+.012*band(60,420,1.4)*(.45+.6*gust)+rustle*(.0028+.020*near)*patter
        channels.append(s)
    stereo=np.column_stack(channels)
    add_field_sounds(stereo, rate, release)
    stereo *= (2.12 * fade)[:, None]
    with wave.open(str(path),'wb') as stream:
        stream.setnchannels(2);stream.setsampwidth(2);stream.setframerate(rate)
        stream.writeframes((np.clip(stereo,-1,1)*32767).astype('<i2').tobytes())


if __name__ == '__main__':
    from scene import RELEASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', help='Stereo WAV output path')
    wind_sound(parser.parse_args().output, release=RELEASE)


