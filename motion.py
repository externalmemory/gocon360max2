"""Turn raw GoPro IMU/GPS telemetry into motorcycle-frame signals.

Outputs (sampled at arbitrary times):
  lat_g   lateral (centripetal) acceleration in g, + = toward the left (left turn)
  lon_g   longitudinal acceleration in g, + = speeding up, - = braking
  lean    lean angle in degrees, + = leaning left
  speed   GPS ground speed in m/s (NaN before the first GPS fix)

Why not just read the accelerometer: on a leaning motorcycle in a balanced turn
the net force points down through the bike, so a bike-fixed accelerometer reads
almost no lateral G and no lean. Instead:
  lateral G = speed x yaw-rate  (gyro yaw corrected for lean)
  lean      = GoPro's sensor-fused gravity vector (GRAV) roll, cross-checked
              against atan(lateral G); falls back to the latter without GRAV
  long. G   = GPS d(speed)/dt for the slow part + accelerometer for fast changes
              (the split removes hills / pitch from the reading)
The camera may be mounted in any orientation; axes are found from the data.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter

G0 = 9.80665
FS = 100.0  # internal processing rate, Hz


def _lp(x, fs, fc, order=2):
    sos = butter(order, fc / (fs / 2), output='sos')
    return sosfiltfilt(sos, x, axis=0)


def _resample(arr, t, fs_in, fc):
    """Low-pass (anti-alias, kills engine vibration) then interpolate onto t."""
    y = _lp(arr[:, 1:], fs_in, fc)
    return np.column_stack([np.interp(t, arr[:, 0], y[:, i]) for i in range(y.shape[1])])


def _rate(arr):
    return (len(arr) - 1) / (arr[-1, 0] - arr[0, 0])


class Motion:
    def __init__(self, tele, smooth_hz=2.0, lean_hz=3.0, verbose=True):
        log = print if verbose else (lambda *a, **k: None)
        acc, gyr, gps = tele['ACCL'], tele['GYRO'], tele['GPS9']
        t_end = min(acc[-1, 0], gyr[-1, 0])
        t = np.arange(0, t_end, 1 / FS)
        A = _resample(acc, t, _rate(acc), 5.0)    # m/s^2, camera axes
        # accelerometer clipping (hard bumps hit the +-8 g limit) biases the average:
        # flag samples within 0.4 s of a clipped reading as unreliable
        lim = np.abs(acc[:, 1:]).max()
        clipped = (np.abs(acc[:, 1:]) >= 0.98 * lim).any(1).astype(float)
        bad = np.interp(t, acc[:, 0], clipped) > 0
        bad = np.convolve(bad, np.ones(int(0.8 * FS)), 'same') > 0
        W = _resample(gyr, t, _rate(gyr), 5.0)    # rad/s, camera axes

        # --- GPS speed & heading -------------------------------------------
        fix = gps[:, 9] >= 2 if gps.shape[1] > 9 else np.ones(len(gps), bool)
        gp = gps[fix]
        if len(gp) < 20:
            raise SystemExit('No usable GPS fix: lateral G needs GPS speed.')
        v = np.interp(t, gp[:, 0], gp[:, 4])
        v = np.clip(_lp(v, FS, 1.0), 0, None)
        has_fix = (t >= gp[0, 0] - 0.5) & (t <= gp[-1, 0] + 0.5)
        v[~has_fix] = 0.0
        lat = np.interp(t, gp[:, 0], gp[:, 1]); lon = np.interp(t, gp[:, 0], gp[:, 2])
        R = 6371e3
        x = _lp(np.radians(lon) * R * np.cos(np.radians(np.median(gp[:, 1]))), FS, 0.5)
        y = _lp(np.radians(lat) * R, FS, 0.5)
        gps_yaw = np.gradient(np.unwrap(np.arctan2(np.gradient(y), np.gradient(x))), 1 / FS)  # +CCW
        dv = np.gradient(v, 1 / FS)
        moving = (v > 5) & has_fix

        # --- axis identification --------------------------------------------
        up = int(np.argmax(np.abs(A[moving].mean(0))))
        others = [i for i in range(3) if i != up]
        cw = [abs(np.corrcoef(A[moving, i], dv[moving])[0, 1]) for i in others]
        fwd = others[int(np.argmax(cw))]
        side = others[1 - int(np.argmax(cw))]
        fwd_sign = np.sign(np.corrcoef(A[moving, fwd], dv[moving])[0, 1])
        # gyro bias from stationary periods
        still = v < 0.2
        if still.sum() > FS * 3:
            W = W - np.median(W[still], axis=0)
        yaw_sign = np.sign(np.corrcoef(W[moving, up], gps_yaw[moving])[0, 1])
        wu = W[:, up] * yaw_sign                      # yaw-ish rate, + = left turn
        # physics lean (no GRAV needed): centripetal a = v*W, tan(lean) = a/g and the
        # bike-up gyro sees W*cos(lean)  =>  sin(lean) = v*w_up/g
        lean_phys = np.degrees(np.arcsin(np.clip(v * wu / G0, -0.87, 0.87)))
        log(f'axes: up={"ZXY"[up]} fwd={"+-"[int(fwd_sign < 0)]}{"ZXY"[fwd]} side={"ZXY"[side]} '
            f'(camera axes), gyro-vs-GPS yaw corr '
            f'{abs(np.corrcoef(W[moving, up], gps_yaw[moving])[0, 1]):.3f}')

        lean = lean_phys
        if 'GRAV' in tele and len(tele['GRAV']) > 100:
            gr = tele['GRAV']
            Gv = np.column_stack([np.interp(t, gr[:, 0], gr[:, i]) for i in (1, 2, 3)])
            gdom = int(np.argmax(np.abs(Gv[moving].mean(0))))
            best = (0, None)
            for i in range(3):
                if i == gdom:
                    continue
                r = np.degrees(np.arctan2(Gv[:, i], np.abs(Gv[:, gdom])))
                c = np.corrcoef(r[moving], lean_phys[moving])[0, 1]
                if abs(c) > abs(best[0]):
                    best = (c, r * np.sign(c))
            if abs(best[0]) > 0.8:
                lean_g = best[1]
                sel = moving & (np.abs(lean_phys) < 3)
                off = np.median(lean_g[sel] - lean_phys[sel])
                lean = _lp(lean_g - off, FS, lean_hz)
                log(f'lean: GoPro GRAV roll (corr {abs(best[0]):.3f} with speed*yaw physics, '
                    f'mount roll offset {off:+.2f} deg removed)')
            else:
                log(f'lean: GRAV roll poorly correlated ({best[0]:.2f}); using speed*yaw physics')
        else:
            log('lean: no GRAV stream; using speed*yaw physics')
        # true yaw rate = w_up / cos(lean); measured lean keeps pitch-rate spikes out
        lat_g = v * wu / np.cos(np.radians(np.clip(lean, -60, 60))) / G0

        # --- longitudinal: complementary filter GPS (slow) + accel (fast) ---
        fc = 0.4
        a_fwd = A[:, fwd] * fwd_sign
        # road bumps make short (<0.3 s) spikes; a 0.6 s running median removes them
        # while keeping real braking/acceleration onsets
        a_fwd = median_filter(a_fwd, size=int(0.6 * FS), mode='nearest')
        hp = a_fwd - _lp(a_fwd, FS, fc)
        trust = _lp((~bad).astype(float), FS, 2.0).clip(0, 1)  # smooth crossfade
        hp = hp * trust
        slow = np.where(has_fix, _lp(dv, FS, fc), 0.0)
        lon_g = (slow + hp) / G0

        self.t = t
        self.lat_g = _lp(lat_g, FS, smooth_hz)
        self.lon_g = _lp(lon_g, FS, smooth_hz)
        self.lean = lean
        self.speed = np.where(has_fix, v, np.nan)

    def at(self, times):
        f = lambda y: np.interp(times, self.t, y, left=np.nan, right=np.nan)
        return dict(lat_g=f(self.lat_g), lon_g=f(self.lon_g), lean=f(self.lean), speed=f(self.speed))
