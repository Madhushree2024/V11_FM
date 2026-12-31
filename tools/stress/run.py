import sys, itertools, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..')); sys.path.insert(0, os.path.dirname(__file__))
from gen import make
from counter import detect_edges, Settings
S = Settings()
cases = {
 'baseline flat thick8 pitch40':   dict(thick=8, pitch=40),
 'thin 2px':                       dict(thick=2, pitch=36),
 'thin 3px':                       dict(thick=3, pitch=36),
 'thin 4px tilt.12':               dict(thick=4, pitch=36, tilt=.12),
 'thick 16px':                     dict(thick=16, pitch=44),
 'tight pitch 22':                 dict(thick=8, pitch=22, seam=5),
 'tight pitch 18':                 dict(thick=8, pitch=18, seam=4),
 'touching seam2 flat':            dict(thick=10, pitch=14, seam=2),
 'touching seam2 tilt.12':         dict(thick=10, pitch=14, seam=2, tilt=.12),
 'tilt .05':                       dict(thick=8, pitch=36, tilt=.05),
 'tilt .12':                       dict(thick=8, pitch=36, tilt=.12),
 'tilt .20':                       dict(thick=8, pitch=36, tilt=.20),
 'tilt -.15':                      dict(thick=8, pitch=36, tilt=-.15),
 'tilt varies .12+-.06':           dict(thick=8, pitch=36, tilt=.12, tilt_var=.06),
 'tilt .12 tight pitch 20':        dict(thick=8, pitch=20, seam=4, tilt=.12),
 'dim 170':                        dict(thick=8, pitch=36, bright=170),
 'dim 140 thin':                   dict(thick=4, pitch=36, bright=140),
 'dim 120 tilt':                   dict(thick=6, pitch=36, bright=120, tilt=.1),
 'broken rims (holes)':            dict(thick=8, pitch=36, holes=3),
 'glare blob':                     dict(thick=8, pitch=40, glare=True),
 'plate faces visible':            dict(thick=8, pitch=40, faces=True),
 'faces + tilt .12':               dict(thick=8, pitch=40, faces=True, tilt=.12),
 'uneven pitch (jitter 10)':       dict(thick=8, pitch=34, jitter=10),
 'curved rims':                    dict(thick=8, pitch=36, curve=1.0),
 'noisy 20':                       dict(thick=8, pitch=36, noise=20),
 'thin tilt dim faces':            dict(thick=3, pitch=30, bright=150, tilt=.1, faces=True),

 'HARD wedge pairs (slope noise .08)': dict(thick=8, pitch=26, seam=3, tilt=.1, slope_noise=.08),
 'HARD wedge noise .12 pitch 22':   dict(thick=8, pitch=22, seam=3, tilt=.08, slope_noise=.12),
 'HARD porous speckled rims':       dict(thick=10, pitch=34, pores=.18, tilt=.1),
 'HARD porous thin tilt':           dict(thick=5, pitch=30, pores=.25, tilt=.12),
 'HARD wood-grain faces':           dict(thick=8, pitch=40, grain=True),
 'HARD grain + dim thin':           dict(thick=4, pitch=40, grain=True, bright=190),
 'HARD crack in thick rim':         dict(thick=22, pitch=48, crack=True),
 'HARD touching pitch16 tilt.12':   dict(thick=10, pitch=16, seam=3, tilt=.12),
 'HARD touching pitch18 flat':      dict(thick=12, pitch=18, seam=3),
 'HARD end-plate faces':            dict(thick=8, pitch=36, endface=True, tilt=.1),
 'HARD motion blur v7 pitch22':     dict(thick=8, pitch=22, seam=4, vblur=7),
 'HARD motion blur v9 thin':        dict(thick=3, pitch=30, vblur=9),
 'HARD light gradient dim':         dict(thick=6, pitch=34, gradient=True, bright=215, tilt=.1),
 'HARD everything (thin,dim,tilt,grain,pores)': dict(thick=4, pitch=30, bright=165, tilt=.12, slope_noise=.05, pores=.15, grain=True, noise=12),

 'EXT 1px rim':                     dict(thick=1, pitch=34, bright=240),
 'EXT 2px rim dim 110':             dict(thick=2, pitch=34, bright=110),
 'EXT 3px dim 90 tilt .12':         dict(thick=3, pitch=34, bright=90, tilt=.12),
 'EXT 3px noise 25':                dict(thick=3, pitch=34, bright=200, noise=25),
 'EXT pitch 17 thick 6':            dict(thick=6, pitch=17, seam=3),
 'EXT pitch 15 thick 5 tilt .12':   dict(thick=5, pitch=15, seam=3, tilt=.12),
 'EXT 30 thick rims pitch 40':      dict(thick=30, pitch=40, seam=6),
 'EXT 30 thick tilt .15':           dict(thick=30, pitch=42, seam=6, tilt=.15),
 'EXT tall end faces 150':          dict(thick=8, pitch=36, endface=True),
 'EXT mixed thin+thick alternate':  dict(thick=14, pitch=30, slope_noise=.02, pores=.1, jitter=6),
 'RAMP tilt .02->.22 pitch 36':     dict(thick=8, pitch=36, tilt=.12, tilt_ramp=.20),
 'RAMP tilt .02->.22 pitch 24':     dict(thick=8, pitch=24, seam=4, tilt=.12, tilt_ramp=.20),
 'RAMP -.1->.2 thin tight':         dict(thick=4, pitch=22, seam=3, tilt=.05, tilt_ramp=.30),
}
def run(verbose=True, seeds=range(6), ns=(8, 15, 24), only=None):
    tot = ok = 0; rows = []
    for name, kw in cases.items():
        if only and not any(name.startswith(o) for o in only): continue
        good = 0; res = []
        for seed in seeds:
            n = ns[seed % len(ns)]
            img, n = make(n, seed=seed, **kw)
            try:
                got = len(detect_edges(img, S, .5)[0])
            except Exception as e:
                got = -1
            res.append(got - n); good += got == n
        tot += len(res); ok += good
        rows.append((name, good, len(res), res))
        if verbose: print(f'{name:34s} {good}/{len(res)}  err={res}')
    print(f'TOTAL {ok}/{tot}')
    return ok, tot
if __name__ == '__main__': run(only=sys.argv[1:] or None)
