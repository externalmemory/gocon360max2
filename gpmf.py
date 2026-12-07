"""Minimal GoPro GPMF parser: extracts ACCL, GYRO, GRAV, CORI, GPS9 with timestamps.

Timing: every GPMF payload is one packet of the 'GoPro MET' track; ffprobe gives
its pts/duration, and samples inside a payload are spread evenly over that span.
"""
import json, struct, subprocess
import numpy as np

_FMT = {'b': 'b', 'B': 'B', 's': 'h', 'S': 'H', 'l': 'i', 'L': 'I',
        'f': 'f', 'd': 'd', 'j': 'q', 'J': 'Q', 'q': 'i', 'Q': 'q'}
WANT = ('ACCL', 'GYRO', 'GRAV', 'CORI', 'GPS9', 'MAGN')


def _probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-print_format', 'json',
                          '-show_streams', path], capture_output=True, check=True).stdout
    for s in json.loads(out)['streams']:
        if s.get('codec_tag_string') == 'gpmd':
            return s['index']
    raise SystemExit(f'{path}: no GPMF (gpmd) track found')


def _packets(path, idx):
    """Yield (pts, duration, payload bytes) for each GPMF packet."""
    meta = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', str(idx),
                           '-show_entries', 'packet=pts_time,duration_time,size',
                           '-of', 'csv=p=0', path], capture_output=True, check=True).stdout.decode()
    rows = [l.split(',') for l in meta.split() if l]
    data = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-map', f'0:{idx}',
                           '-c', 'copy', '-f', 'data', '-'], capture_output=True, check=True).stdout
    o = 0
    for pts, dur, size in rows:
        size = int(size)
        yield float(pts), float(dur), data[o:o + size]
        o += size


def _decode(typ, ss, n, raw, complex_type):
    if typ == '?':
        fmt = ''.join(_FMT[c] for c in complex_type)
        rec = struct.calcsize('>' + fmt)
        return np.array([struct.unpack('>' + fmt, raw[i * rec:(i + 1) * rec]) for i in range(n)], float)
    if typ == 'c':
        return raw.rstrip(b'\0').decode('latin1')
    f = _FMT[typ]
    width = ss // struct.calcsize(f)
    a = np.frombuffer(raw[:ss * n], dtype='>' + {'b': 'i1', 'B': 'u1', 'h': 'i2', 'H': 'u2', 'i': 'i4',
                                                  'I': 'u4', 'f': 'f4', 'd': 'f8', 'q': 'i8', 'Q': 'u8'}[f])
    return a.reshape(n, width).astype(float)


def _walk(buf, o, end, out, t0, dur):
    state = {}
    while o + 8 <= end:
        key = buf[o:o + 4].decode('latin1')
        typ = chr(buf[o + 4]); ss = buf[o + 5]; n = struct.unpack('>H', buf[o + 6:o + 8])[0]
        p = o + 8; size = ss * n; nxt = p + ((size + 3) & ~3)
        if typ == '\0':
            _walk(buf, p, p + size, out, t0, dur)
        elif key == 'SCAL':
            state['SCAL'] = _decode(typ, ss, n, buf[p:p + size], None).ravel()
        elif key == 'TYPE':
            state['TYPE'] = buf[p:p + size].rstrip(b'\0').decode('latin1')
        elif key == 'ORIN':
            state['ORIN'] = buf[p:p + size].rstrip(b'\0').decode('latin1')
        elif key in WANT and n:
            v = _decode(typ, ss, n, buf[p:p + size], state.get('TYPE'))
            sc = state.get('SCAL', np.array([1.0]))
            v = v / (sc if sc.size in (1, v.shape[1]) else sc[0])
            t = t0 + (np.arange(n) + 0.5) * dur / n
            out.setdefault(key, []).append(np.column_stack([t, v]))
            if 'ORIN' in state:
                out.setdefault(key + '_ORIN', state['ORIN'])
        o = nxt


def read_gpmf(path):
    """Return dict: key -> array [time_s, values...]."""
    idx = _probe(path)
    out = {}
    for pts, dur, payload in _packets(path, idx):
        _walk(payload, 0, len(payload), out, pts, dur)
    return {k: (np.vstack(v) if isinstance(v, list) else v) for k, v in out.items()}


if __name__ == '__main__':
    import sys
    d = read_gpmf(sys.argv[1])
    for k, v in d.items():
        if isinstance(v, str):
            print(k, v); continue
        rate = (len(v) - 1) / (v[-1, 0] - v[0, 0])
        print(f'{k}: {v.shape}, {rate:.1f} Hz, first {np.round(v[0], 4)}')
        print('   mean', np.round(v[:, 1:].mean(0), 4), 'std', np.round(v[:, 1:].std(0), 4))
    np.savez_compressed(sys.argv[2], **{k: v for k, v in d.items() if not isinstance(v, str)})
